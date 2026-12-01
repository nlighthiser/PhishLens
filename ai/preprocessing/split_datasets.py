import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "datasets" / "processed"
OUTPUT = PROCESSED / "splits"

RANDOM_STATE = 42

DATASETS = {
    "urls": PROCESSED / "urls/urls_clean.csv",
    "email": PROCESSED / "email/email_clean.csv",
    "sms": PROCESSED / "sms/sms_clean.csv",
}


def message_template(text):
    """Normalize variable information for grouping."""

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " URLTOKEN ",
        text,
    )

    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.\w+\b",
        " EMAILTOKEN ",
        text,
    )

    text = re.sub(
        r"\+?\d[\d\s().-]{6,}\d",
        " PHONETOKEN ",
        text,
    )

    text = re.sub(
        r"\d+",
        " NUMTOKEN ",
        text,
    )

    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
    )

    text = re.sub(r"\s+", " ", text).strip()

    return text


def template_hash(text):
    template = message_template(text)

    return hashlib.sha256(
        template.encode("utf-8")
    ).hexdigest()


def prepare_groups(df, name):
    df = df.copy()

    if name == "urls":
        if "group" not in df.columns:
            raise ValueError(
                "URL domain groups are missing."
            )

        if df["group"].isna().any():
            raise ValueError(
                "Missing URL domain groups."
            )

        df["split_group"] = df["group"].astype(str)

    else:
        df["split_group"] = df["text"].map(
            template_hash
        )

    return df


def best_group_split(df, test_size, seed):
    """Choose a grouped split close to the target balance."""

    splitter = GroupShuffleSplit(
        n_splits=20,
        test_size=test_size,
        random_state=seed,
    )

    overall_rate = df["label"].mean()

    best_score = float("inf")
    best_split = None

    for train_idx, test_idx in splitter.split(
        df,
        df["label"],
        groups=df["split_group"],
    ):
        train = df.iloc[train_idx]
        test = df.iloc[test_idx]

        if train["label"].nunique() != 2:
            continue

        if test["label"].nunique() != 2:
            continue

        size_error = abs(
            len(test) / len(df) - test_size
        )

        balance_error = (
            abs(train["label"].mean() - overall_rate)
            + abs(test["label"].mean() - overall_rate)
        )

        score = size_error + balance_error

        if score < best_score:
            best_score = score
            best_split = (train_idx, test_idx)

    if best_split is None:
        raise RuntimeError(
            "Unable to create a valid grouped split."
        )

    train_idx, test_idx = best_split

    return (
        df.iloc[train_idx].copy(),
        df.iloc[test_idx].copy(),
    )


def validate_splits(train, validation, test, original):
    partitions = [train, validation, test]

    for index, first in enumerate(partitions):
        for second in partitions[index + 1:]:

            shared_groups = (
                set(first["split_group"])
                & set(second["split_group"])
            )

            if shared_groups:
                raise ValueError(
                    "Group leakage detected."
                )

            shared_content = (
                set(first["content_id"])
                & set(second["content_id"])
            )

            if shared_content:
                raise ValueError(
                    "Duplicate content leakage detected."
                )

    total = sum(len(part) for part in partitions)

    if total != len(original):
        raise ValueError(
            "Dataset record count does not match."
        )

    for part in partitions:
        if set(part["label"].unique()) != {0, 1}:
            raise ValueError(
                "A partition is missing a class."
            )

    return True


def save_partition(df, name, partition):
    directory = OUTPUT / name

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = directory / f"{partition}.csv"

    df = df.reset_index(drop=True)

    df.to_csv(destination, index=False)

    legitimate = int((df["label"] == 0).sum())
    phishing = int((df["label"] == 1).sum())

    summary = {
        "records": len(df),
        "legitimate": legitimate,
        "phishing": phishing,
        "groups": int(df["split_group"].nunique()),
        "phishing_percentage": round(
            phishing / len(df) * 100, 2
        ),
    }

    print(f"\n{partition.upper()}")
    print(f"Records: {len(df):,}")
    print(f"Legitimate: {legitimate:,}")
    print(f"Phishing: {phishing:,}")
    print(f"Groups: {summary['groups']:,}")
    print(
        "Phishing percentage:",
        summary["phishing_percentage"],
    )

    return summary


def split_dataset(name, path):
    print("\n" + "=" * 60)
    print(f"SPLITTING {name.upper()} DATASET")
    print("=" * 60)

    df = pd.read_csv(
        path,
        keep_default_na=False,
        low_memory=False,
    )

    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Dataset contains invalid labels."
        )

    df = prepare_groups(df, name)

    print(f"Original records: {len(df):,}")
    print(
        "Unique groups:",
        df["split_group"].nunique(),
    )

    # Reserve approximately 15% for final testing.
    remaining, test = best_group_split(
        df,
        test_size=0.15,
        seed=RANDOM_STATE,
    )

    # 15 / 85 of the remaining data for validation.
    train, validation = best_group_split(
        remaining,
        test_size=0.15 / 0.85,
        seed=RANDOM_STATE + 1,
    )

    validate_splits(
        train,
        validation,
        test,
        df,
    )

    report = {
        "original_records": len(df),
        "training": save_partition(
            train, name, "train"
        ),
        "validation": save_partition(
            validation, name, "validation"
        ),
        "testing": save_partition(
            test, name, "test"
        ),
        "group_leakage": False,
        "duplicate_content_leakage": False,
        "random_seed": RANDOM_STATE,
    }

    print("\nGroup overlap: NONE")
    print("Duplicate content overlap: NONE")
    print("Dataset validation: PASSED")

    return report


def main():
    print("PHISHLENS TRAINING DATA PREPARATION")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    report = {}

    for name, path in DATASETS.items():
        report[name] = split_dataset(name, path)

    report_path = OUTPUT / "split_summary.json"

    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("ALL DATASET SPLITS COMPLETED")
    print("=" * 60)
    print(f"Summary saved: {report_path}")


if __name__ == "__main__":
    main()
