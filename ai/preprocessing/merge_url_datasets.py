import json
from pathlib import Path

import pandas as pd

from ai.preprocessing.clean_datasets import (
    remove_duplicates,
)

from ai.preprocessing.split_datasets import (
    prepare_groups,
    best_group_split,
    validate_splits,
)


ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "datasets/processed"

ORIGINAL = PROCESSED / "splits/urls"

ADDITIONAL = (
    PROCESSED
    / "urls/legitphish/legitphish_clean.csv"
)

OUTPUT = PROCESSED / "splits/urls_v2"

RANDOM_STATE = 42


def load_dataset(path):
    df = pd.read_csv(
        path,
        keep_default_na=False,
        low_memory=False,
    )

    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Dataset must contain both classes."
        )

    return prepare_groups(df, "urls")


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
            df["split_group"].nunique()
        ),

        "phishing_percentage": round(
            float(df["label"].mean() * 100),
            2,
        ),

        "sources": {
            str(key): int(value)
            for key, value in
            df["source"].value_counts().items()
        },
    }


def save_partition(df, name):
    path = OUTPUT / f"{name}.csv"

    df.to_csv(path, index=False)

    summary = summarize(df)

    print("\n" + name.upper())
    print("=" * 60)

    for key, value in summary.items():
        print(f"{key}: {value}")

    return summary


def check_overlap(first, second):
    groups = (
        set(first["split_group"])
        & set(second["split_group"])
    )

    content = (
        set(first["content_id"])
        & set(second["content_id"])
    )

    if groups or content:
        raise ValueError(
            "Partition overlap detected."
        )


def main():
    print("PHISHLENS URL DATASET VERSION 2")
    print("=" * 60)

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_train = load_dataset(
        ORIGINAL / "train.csv"
    )

    additional = load_dataset(ADDITIONAL)

    # Read only grouping metadata from the original
    # reserved validation and testing partitions.

    protected_validation = pd.read_csv(
        ORIGINAL / "validation.csv",
        usecols=["split_group", "content_id"],
        keep_default_na=False,
    )

    protected_test = pd.read_csv(
        ORIGINAL / "test.csv",
        usecols=["split_group", "content_id"],
        keep_default_na=False,
    )

    protected_groups = (
        set(protected_validation["split_group"])
        | set(protected_test["split_group"])
    )

    protected_ids = (
        set(protected_validation["content_id"])
        | set(protected_test["content_id"])
    )

    before = len(additional)

    additional = additional.loc[
        ~additional["split_group"].isin(
            protected_groups
        )
        & ~additional["content_id"].isin(
            protected_ids
        )
    ].copy()

    removed_protected = before - len(additional)

    print(
        "New records removed to protect "
        "original holdouts:",
        removed_protected,
    )

    if set(additional["label"].unique()) != {0, 1}:
        raise ValueError(
            "Insufficient additional data "
            "after protecting original holdouts."
        )

    # Create new grouped partitions.

    remaining, new_test = best_group_split(
        additional,
        test_size=0.15,
        seed=RANDOM_STATE,
    )

    new_train, new_validation = best_group_split(
        remaining,
        test_size=0.15 / 0.85,
        seed=RANDOM_STATE + 1,
    )

    validate_splits(
        new_train,
        new_validation,
        new_test,
        additional,
    )

    # Keep evaluation domains out of the
    # combined training dataset.

    evaluation_groups = (
        set(new_validation["split_group"])
        | set(new_test["split_group"])
    )

    evaluation_ids = (
        set(new_validation["content_id"])
        | set(new_test["content_id"])
    )

    before = len(original_train)

    original_train = original_train.loc[
        ~original_train["split_group"].isin(
            evaluation_groups
        )
        & ~original_train["content_id"].isin(
            evaluation_ids
        )
    ].copy()

    removed_original = before - len(original_train)

    print(
        "Original training records removed "
        "to protect new holdouts:",
        removed_original,
    )

    combined_train = pd.concat(
        [new_train, original_train],
        ignore_index=True,
    )

    combined_train = remove_duplicates(
        combined_train
    )

    # Verify all new partitions.

    partitions = [
        combined_train,
        new_validation,
        new_test,
    ]

    for index, first in enumerate(partitions):
        for second in partitions[index + 1:]:
            check_overlap(first, second)

        check_overlap(
            first,
            protected_validation,
        )

        check_overlap(
            first,
            protected_test,
        )

        if set(first["label"].unique()) != {0, 1}:
            raise ValueError(
                "A partition is missing a class."
            )

    # Verify that the new evaluation datasets
    # contain a reasonable number of each class.

    for name, partition in [
        ("validation", new_validation),
        ("test", new_test),
    ]:
        counts = partition["label"].value_counts()

        if counts.min() < 100:
            raise ValueError(
                f"{name} contains fewer than "
                "100 samples in a class. "
                "Review the dataset before training."
            )

    report = {
        "original_records_removed": (
            removed_original
        ),

        "additional_records_removed": (
            removed_protected
        ),

        "training": save_partition(
            combined_train, "train"
        ),

        "validation": save_partition(
            new_validation, "validation"
        ),

        "testing": save_partition(
            new_test, "test"
        ),

        "group_leakage_detected": False,

        "duplicate_content_leakage_detected": (
            False
        ),

        "original_holdouts_protected": True,

        "random_seed": RANDOM_STATE,
    }

    destination = OUTPUT / "split_summary.json"

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("IMPROVED URL DATASET COMPLETE")
    print("=" * 60)
    print("Domain overlap: NONE")
    print("Content overlap: NONE")
    print("Original holdouts: PROTECTED")
    print("Report saved:", destination)


if __name__ == "__main__":
    main()
