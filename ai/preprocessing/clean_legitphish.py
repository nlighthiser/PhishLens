import re
from pathlib import Path

import pandas as pd

from ai.preprocessing.clean_datasets import (
    clean_text,
    content_hash,
    registered_domain,
    remove_duplicates,
    read_csv,
)


ROOT = Path(__file__).resolve().parents[2]

RAW = (
    ROOT
    / "datasets/raw/urls/legitphish/legitphish.csv"
)

OUTPUT = (
    ROOT
    / "datasets/processed/urls/legitphish"
    / "legitphish_clean.csv"
)


def normalize_column(name):
    return re.sub(
        r"[^a-z0-9]",
        "",
        str(name).lower(),
    )


def convert_labels(values):
    return pd.to_numeric(
        values,
        errors="coerce",
    ).map({0: 1, 1: 0})


def main():
    print("PHISHLENS LEGITPHISH PREPROCESSING")
    print("=" * 60)

    df = read_csv(
        RAW,
        keep_default_na=False,
    )

    print("Original records:", len(df))

    df.columns = [
        normalize_column(column)
        for column in df.columns
    ]

    label_column = next(
        (
            column
            for column in [
                "classlabel",
                "label",
                "target",
                "class",
            ]
            if column in df.columns
        ),
        None,
    )

    if "url" not in df.columns:
        raise ValueError(
            "URL column was not found."
        )

    if label_column is None:
        raise ValueError(
            "Classification column was not found."
        )

    df = df[["url", label_column]].copy()

    df.columns = ["text", "label"]

    df["text"] = df["text"].map(clean_text)

    df["label"] = convert_labels(
        df["label"]
    )

    before = len(df)

    df = df.dropna(
        subset=["label"]
    ).copy()

    print(
        "Invalid labels removed:",
        before - len(df),
    )

    df["label"] = df["label"].astype(int)

    before = len(df)

    df = df.loc[
        df["text"].ne("")
    ].copy()

    print(
        "Empty inputs removed:",
        before - len(df),
    )

    df["group"] = df["text"].map(
        registered_domain
    )

    before = len(df)

    df = df.loc[
        df["group"].ne("")
    ].copy()

    print(
        "Unparseable URLs removed:",
        before - len(df),
    )

    df["content_id"] = df["text"].map(
        content_hash
    )

    df["source"] = "legitphish"

    df = remove_duplicates(df)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Dataset must contain both classes."
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(OUTPUT, index=False)

    print("\nFINAL DATASET")
    print("=" * 60)
    print("Total records:", len(df))
    print("Unique domains:", df["group"].nunique())

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nUnique domains by label:")
    print(df.groupby("label")["group"].nunique())

    print("\nSaved:", OUTPUT)
    print("PREPROCESSING COMPLETE")


if __name__ == "__main__":
    main()
