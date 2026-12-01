from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"

DATASETS = {
    "Website URL Dataset": (
        RAW / "urls/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv"
    ),
    "Email Dataset": (
        RAW / "email/meajor/meajor_cleaned_preprocessed.csv"
    ),
    "Smishing Dataset": (
        RAW / "sms/smishing/smishing.csv"
    ),
    "SMS Spam Dataset": (
        RAW / "sms/uci/SMSSpamCollection"
    ),
}


def inspect_dataset(name, path):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    if not path.exists():
        print("ERROR: Dataset not found.")
        return

    try:
        if path.name == "SMSSpamCollection":
            df = pd.read_csv(
                path,
                sep="\t",
                header=None,
                names=["label", "text"],
            )
        else:
            try:
                df = pd.read_csv(path, low_memory=False)
            except UnicodeDecodeError:
                df = pd.read_csv(
                    path,
                    encoding="latin-1",
                    low_memory=False,
                )

        print(f"Rows: {len(df):,}")
        print(f"Columns: {len(df.columns)}")
        print(f"Duplicate rows: {df.duplicated().sum():,}")
        print(f"Missing values: {df.isna().sum().sum():,}")

        print("\nColumn names:")
        for column in df.columns:
            print(f"  - {column}")

        for column in df.columns:
            if column.lower().strip() in {
                "label",
                "class",
                "target",
                "category",
            }:
                print(f"\nLabel distribution: {column}")
                print(df[column].value_counts(dropna=False))

    except Exception as error:
        print(f"ERROR: {error}")


def main():
    print("PHISHLENS DATASET INSPECTION")

    for name, path in DATASETS.items():
        inspect_dataset(name, path)

    print("\nInspection complete.")


if __name__ == "__main__":
    main()
