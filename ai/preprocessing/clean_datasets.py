import hashlib
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import tldextract


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "datasets" / "raw"
PROCESSED = ROOT / "datasets" / "processed"

# Use the bundled public suffix list without network requests.
extract_domain = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
)


def clean_text(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_text(value):
    value = unicodedata.normalize(
        "NFKC", clean_text(value)
    )
    value = re.sub(r"\s+", " ", value)

    return value.casefold().strip()


def content_hash(value):
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def registered_domain(url):
    try:
        candidate = url

        if "://" not in candidate:
            candidate = "https://" + candidate

        parsed = urlsplit(candidate)

        if parsed.scheme.lower() not in {
            "http", "https"
        }:
            return ""

        host = parsed.hostname

        if not host:
            return ""

        host = host.lower().rstrip(".")
        extracted = extract_domain(host)

        if extracted.domain and extracted.suffix:
            return (
                extracted.domain
                + "."
                + extracted.suffix
            )

        return host

    except (ValueError, UnicodeError):
        return ""


def read_csv(path, **kwargs):
    try:
        return pd.read_csv(
            path,
            encoding="utf-8",
            low_memory=False,
            **kwargs,
        )

    except UnicodeDecodeError:
        return pd.read_csv(
            path,
            encoding="latin-1",
            low_memory=False,
            **kwargs,
        )


def remove_duplicates(df):
    df = df.copy()

    # Remove records with conflicting labels for
    # the same normalized input.
    label_counts = df.groupby("content_id")[
        "label"
    ].nunique()

    conflicts = label_counts[
        label_counts > 1
    ].index

    conflict_mask = df["content_id"].isin(
        conflicts
    )

    print(
        "Conflicting records removed:",
        int(conflict_mask.sum()),
    )

    df = df.loc[~conflict_mask].copy()

    before = len(df)

    df = df.drop_duplicates(
        subset=["content_id"]
    ).copy()

    print(
        "Duplicate inputs removed:",
        before - len(df),
    )

    return df.reset_index(drop=True)


def save_dataset(df, filename):
    destination = PROCESSED / filename

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(destination, index=False)

    print(f"Saved: {destination.name}")
    print(f"Final records: {len(df):,}")

    if "label" in df.columns:
        print("Final label distribution:")
        print(df["label"].value_counts())


def preprocess_urls():
    print("\n" + "=" * 60)
    print("PREPROCESSING WEBSITE URL DATASET")
    print("=" * 60)

    path = (
        RAW
        / "urls/phiusiil"
        / "PhiUSIIL_Phishing_URL_Dataset.csv"
    )

    df = read_csv(
        path,
        usecols=["URL", "label"],
    )

    print(f"Original records: {len(df):,}")

    df = df.rename(
        columns={"URL": "text"}
    )

    df["text"] = df["text"].map(clean_text)

    df["label"] = pd.to_numeric(
        df["label"], errors="coerce"
    ).map({0: 1, 1: 0})

    df = df.dropna(
        subset=["label"]
    ).copy()

    df = df.loc[
        df["text"].ne("")
    ].copy()

    df["label"] = df["label"].astype(int)

    # Keep URL case intact because URL paths
    # can be case-sensitive.
    df["content_id"] = df["text"].map(
        content_hash
    )

    # Group related URLs to help prevent
    # domain leakage during dataset splitting.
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

    df["source"] = "phiusiil"

    df = remove_duplicates(df)

    save_dataset(
        df,
        "urls/urls_clean.csv",
    )


def preprocess_emails():
    print("\n" + "=" * 60)
    print("PREPROCESSING EMAIL DATASET")
    print("=" * 60)

    path = (
        RAW
        / "email/meajor"
        / "meajor_cleaned_preprocessed.csv"
    )

    df = read_csv(
        path,
        usecols=[
            "subject",
            "body",
            "source",
            "label",
        ],
    )

    print(f"Original records: {len(df):,}")

    df["label"] = pd.to_numeric(
        df["label"],
        errors="coerce",
    )

    before = len(df)

    df = df.loc[
        df["label"].isin([0, 1])
    ].copy()

    print(
        "Invalid or missing labels removed:",
        before - len(df),
    )

    df["label"] = df["label"].astype(int)

    df["subject"] = df["subject"].map(
        clean_text
    )

    df["body"] = df["body"].map(
        clean_text
    )

    # Use information available to a user
    # who copies an email into PhishLens.
    df["text"] = (
        df["subject"]
        + "\n"
        + df["body"]
    ).str.strip()

    before = len(df)

    df = df.loc[
        df["text"].ne("")
    ].copy()

    print(
        "Empty emails removed:",
        before - len(df),
    )

    df["content_id"] = (
        df["text"]
        .map(normalize_text)
        .map(content_hash)
    )

    df["source"] = (
        df["source"]
        .map(clean_text)
        .replace("", "unknown")
    )

    df = remove_duplicates(df)

    df = df[
        [
            "text",
            "label",
            "source",
            "content_id",
        ]
    ]

    save_dataset(
        df,
        "email/email_clean.csv",
    )


def preprocess_sms():
    print("\n" + "=" * 60)
    print("PREPROCESSING SMS DATASETS")
    print("=" * 60)

    path = (
        RAW
        / "sms/smishing"
        / "smishing.csv"
    )

    df = read_csv(
        path,
        usecols=["LABEL", "TEXT"],
        keep_default_na=False,
    )

    print(f"Original records: {len(df):,}")

    df = df.rename(
        columns={
            "LABEL": "label",
            "TEXT": "text",
        }
    )

    df["label"] = df["label"].map(
        normalize_text
    )

    df["text"] = df["text"].map(
        clean_text
    )

    df = df.loc[
        df["text"].ne("")
        & df["label"].isin(
            ["ham", "smishing", "spam"]
        )
    ].copy()

    df["content_id"] = (
        df["text"]
        .map(normalize_text)
        .map(content_hash)
    )

    # Track all primary inputs so overlapping
    # supplementary records can be excluded.
    primary_ids = set(df["content_id"])

    df["source"] = "mendeley_smishing"

    df = remove_duplicates(df)

    # Preserve generic spam separately.
    spam = df.loc[
        df["label"].eq("spam")
    ].copy()

    save_dataset(
        spam,
        "sms/generic_spam.csv",
    )

    binary = df.loc[
        df["label"].isin(
            ["ham", "smishing"]
        )
    ].copy()

    binary["label"] = binary["label"].map(
        {"ham": 0, "smishing": 1}
    ).astype(int)

    save_dataset(
        binary,
        "sms/sms_clean.csv",
    )

    print("\nSUPPLEMENTARY SMS DATASET")

    supplementary = read_csv(
        RAW / "sms/uci/SMSSpamCollection",
        sep="\t",
        header=None,
        names=["label", "text"],
        keep_default_na=False,
    )

    supplementary["label"] = (
        supplementary["label"]
        .map(normalize_text)
    )

    supplementary["text"] = (
        supplementary["text"]
        .map(clean_text)
    )

    supplementary = supplementary.loc[
        supplementary["text"].ne("")
        & supplementary["label"].isin(
            ["ham", "spam"]
        )
    ].copy()

    supplementary["content_id"] = (
        supplementary["text"]
        .map(normalize_text)
        .map(content_hash)
    )

    supplementary["source"] = "uci_sms"

    supplementary = remove_duplicates(
        supplementary
    )

    before = len(supplementary)

    supplementary = supplementary.loc[
        ~supplementary["content_id"].isin(
            primary_ids
        )
    ].copy()

    print(
        "Overlapping SMS records removed:",
        before - len(supplementary),
    )

    save_dataset(
        supplementary,
        "sms/supplementary_sms.csv",
    )


def main():
    print("PHISHLENS DATASET PREPROCESSING")

    preprocess_urls()
    preprocess_emails()
    preprocess_sms()

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
