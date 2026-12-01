import pandas as pd
import hashlib
import re
import unicodedata
from pathlib import Path

ROOT = Path("datasets")
OLD = ROOT / "processed/splits/sms"
OUT = ROOT / "v4/processed"

OUT.mkdir(parents=True, exist_ok=True)

def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    return " ".join(text.casefold().split())

def fingerprint(text):
    return hashlib.sha256(
        normalize(text).encode("utf-8")
    ).hexdigest()

def template(text):
    text = normalize(text)
    text = re.sub(r"https?://[^\s]+", " URL ", text)
    text = re.sub(r"www\.[^\s]+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b",
                  " EMAIL ", text)
    text = re.sub(r"\d+", " NUMBER ", text)
    return " ".join(text.split())

def template_id(text):
    return hashlib.sha256(
        template(text).encode("utf-8")
    ).hexdigest()

existing_hashes = set()
existing_templates = set()

for split in ["train", "validation", "test"]:
    df = pd.read_csv(
        OLD / f"{split}.csv",
        keep_default_na=False
    )

    existing_hashes.update(
        df["text"].map(fingerprint)
    )

    existing_templates.update(
        df["text"].map(template_id)
    )

raw = pd.read_csv(
    ROOT / "v4/raw/Smishing-Dataset-IMC25/dataset/final_dataset_output.csv",
    keep_default_na=False
)

print("Original reports:", len(raw))

language = raw["language"].str.strip().str.lower()

print("\nLanguage distribution:")
print(language.value_counts().head(20))

raw = raw[
    language.isin(["en", "eng", "english"])
].copy()

print("\nEnglish reports:", len(raw))

allowed = [
    "banking",
    "delivery",
    "government",
    "telecom"
]

raw["scam_type"] = (
    raw["scam_type"].str.strip().str.lower()
)

raw = raw[raw["scam_type"].isin(allowed)].copy()

print("Selected scam categories:", len(raw))

raw["text"] = raw["text"].astype(str).str.strip()
raw = raw[raw["text"].str.len() >= 10].copy()

raw["content_id"] = raw["text"].map(fingerprint)
raw["split_group"] = raw["text"].map(template_id)

raw = raw[
    ~raw["content_id"].isin(existing_hashes)
].copy()

raw = raw[
    ~raw["split_group"].isin(existing_templates)
].copy()

raw = raw.drop_duplicates("content_id")
raw = raw.drop_duplicates("split_group")

raw["label"] = 1
raw["source"] = "IMC2025_smishing_reports"

print("\nNew candidate records:", len(raw))

print("\nCandidate categories:")
print(raw["scam_type"].value_counts())

if raw.empty:
    raise RuntimeError(
        "No eligible SMS records were found."
    )

raw[
    [
        "text",
        "label",
        "source",
        "content_id",
        "split_group",
        "scam_type"
    ]
].to_csv(
    OUT / "sms_additional_candidates.csv",
    index=False
)

print("\nSMS candidate dataset saved successfully.")
