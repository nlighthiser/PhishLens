import json
from pathlib import Path

import pandas as pd

from ai.preprocessing.clean_datasets import (
    clean_text,
    content_hash,
    registered_domain,
    remove_duplicates,
)

from ai.preprocessing.split_datasets import (
    best_group_split,
    validate_splits,
)

from ai.preprocessing.merge_url_datasets import (
    check_overlap,
)

from ai.features.url_features import (
    MAX_URL_LENGTH,
    extract_feature_table,
)


ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "datasets/raw/urls/phreshphish"
PROCESSED = ROOT / "datasets/processed"

OUTPUT = PROCESSED / "splits/urls_v3"

RANDOM_STATE = 42


def clean_partition(filename):
    df = pd.read_csv(
        RAW / filename,
        keep_default_na=False,
        low_memory=False,
    )

    print("\nCleaning:", filename)
    print("Original records:", len(df))

    df = df.rename(
        columns={"url": "text"}
    )

    df["text"] = df["text"].map(clean_text)

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "benign": 0,
            "phish": 1,
        })
    )

    df = df.dropna(
        subset=["label"]
    ).copy()

    df["label"] = df["label"].astype(int)

    df = df.loc[
        df["text"].ne("")
        & df["text"].str.len().le(
            MAX_URL_LENGTH
        )
    ].copy()

    df["group"] = df["text"].map(
        registered_domain
    )

    df = df.loc[
        df["group"].ne("")
    ].copy()

    df["split_group"] = df["group"]

    df["content_id"] = df["text"].map(
        content_hash
    )

    df["source"] = "phreshphish"

    df = remove_duplicates(df)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "A source partition is missing a class."
        )

    print("Cleaned records:", len(df))

    return df


def load_metadata(path):
    return pd.read_csv(
        path,
        usecols=[
            "group",
            "content_id",
        ],
        keep_default_na=False,
    )


def collect_metadata(paths):
    groups = set()
    ids = set()

    for path in paths:
        df = load_metadata(path)

        groups.update(df["group"])
        ids.update(df["content_id"])

    return groups, ids


def exclude_overlap(df, groups, ids):
    return df.loc[
        ~df["group"].isin(groups)
        & ~df["content_id"].isin(ids)
    ].copy()


def summarize(df):
    return {
        "records": int(len(df)),

        "legitimate": int(
            (df["label"] == 0).sum()
        ),

        "phishing": int(
            (df["label"] == 1).sum()
        ),

        "unique_domains": int(
            df["group"].nunique()
        ),
    }


def audit_features(df):
    features = extract_feature_table(
        df["text"]
    )

    features["label"] = df["label"].to_numpy()

    results = {}

    for label, name in [
        (0, "legitimate"),
        (1, "phishing"),
    ]:

        part = features.loc[
            features["label"] == label
        ]

        nonroot = (
            (part["path_depth"] > 0)
            | (part["query_length"] > 0)
        )

        results[name] = {
            "records": len(part),

            "https_percentage": float(
                part["uses_https"].mean() * 100
            ),

            "with_path_or_query_percentage":
                float(nonroot.mean() * 100),

            "average_url_length": float(
                part["url_length"].mean()
            ),

            "average_path_length": float(
                part["path_length"].mean()
            ),
        }

    return results


def main():
    print("PHISHLENS VERSION 3 DATA PREPARATION")
    print("=" * 60)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    development = clean_partition(
        "train.csv"
    )

    external_test = clean_partition(
        "test.csv"
    )

    historical_datasets = [
        PROCESSED / "urls/urls_clean.csv",

        PROCESSED
        / "urls/legitphish/legitphish_clean.csv",
    ]

    historical_groups, historical_ids = (
        collect_metadata(historical_datasets)
    )

    # Preserve independence from existing models.

    before = len(external_test)

    external_test = exclude_overlap(
        external_test,
        historical_groups,
        historical_ids,
    )

    historical_overlap_removed = (
        before - len(external_test)
    )

    # Protect the earlier reserved partitions.

    protected_partitions = [
        PROCESSED / "splits/urls/validation.csv",
        PROCESSED / "splits/urls/test.csv",

        PROCESSED
        / "splits/urls_v2/validation.csv",

        PROCESSED
        / "splits/urls_v2/test.csv",
    ]

    protected_groups, protected_ids = (
        collect_metadata(protected_partitions)
    )

    protected_groups.update(
        external_test["group"]
    )

    protected_ids.update(
        external_test["content_id"]
    )

    before = len(development)

    development = exclude_overlap(
        development,
        protected_groups,
        protected_ids,
    )

    development_overlap_removed = (
        before - len(development)
    )

    for name, df in [
        ("development", development),
        ("external_test", external_test),
    ]:
        counts = df["label"].value_counts()

        if (
            len(counts) != 2
            or counts.min() < 100
        ):
            raise ValueError(
                f"Insufficient records in {name}."
            )

    # Split only the official development data.

    remaining, calibration = best_group_split(
        development,
        test_size=0.15,
        seed=RANDOM_STATE,
    )

    train, validation = best_group_split(
        remaining,
        test_size=0.15 / 0.85,
        seed=RANDOM_STATE + 1,
    )

    validate_splits(
        train,
        validation,
        calibration,
        development,
    )

    partitions = {
        "train": train,
        "validation": validation,
        "calibration": calibration,
        "test": external_test,
    }

    for index, first in enumerate(
        partitions.values()
    ):
        for second in list(
            partitions.values()
        )[index + 1:]:

            check_overlap(first, second)

    for name, df in partitions.items():
        counts = df["label"].value_counts()

        if (
            len(counts) != 2
            or counts.min() < 100
        ):
            raise ValueError(
                f"Insufficient class support in {name}."
            )

    report = {
        "historical_test_overlap_removed":
            historical_overlap_removed,

        "development_overlap_removed":
            development_overlap_removed,

        "group_leakage_detected": False,

        "duplicate_content_leakage_detected":
            False,

        "random_seed": RANDOM_STATE,

        "partitions": {},
    }

    for name, df in partitions.items():

        destination = (
            OUTPUT / f"{name}.csv"
        )

        df.to_csv(
            destination,
            index=False,
        )

        summary = summarize(df)

        report["partitions"][name] = summary

        print("\n", name.upper())
        print(json.dumps(summary, indent=4))

    # Only development data is audited here.

    report["training_audit"] = (
        audit_features(train)
    )

    report["validation_audit"] = (
        audit_features(validation)
    )

    destination = (
        OUTPUT / "split_summary.json"
    )

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nVERSION 3 DATA PREPARATION COMPLETE")
    print("Group overlap: NONE")
    print("Content overlap: NONE")
    print("Testing predictions: NOT GENERATED")


if __name__ == "__main__":
    main()
