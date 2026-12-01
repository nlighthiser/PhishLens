import pandas as pd
import hashlib
import unicodedata
from pathlib import Path

def fingerprint(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = " ".join(text.casefold().split())
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

root = Path("datasets/processed/splits/email")

old = pd.concat([
    pd.read_csv(
        root / f"{split}.csv",
        keep_default_na=False
    )
    for split in ["train", "validation", "test"]
], ignore_index=True)

print("Original email records:", len(old))

print("\nOriginal sources:")
print(old["source"].value_counts())

existing = set(old["text"].map(fingerprint))

new = pd.read_parquet(
    "datasets/v4/raw/email/meajor.parquet"
)

print("\nNew email records:", len(new))

print("\nNew sources:")
print(new["source"].value_counts())

new["body"] = new["body"].fillna("").astype(str)
new["subject"] = new["subject"].fillna("").astype(str)

new["text"] = (
    new["subject"] + "\n" + new["body"]
).str.strip()

new = new[new["body"].str.len() >= 10].copy()
new = new[new["label"].isin([0, 1])].copy()

new["content_id"] = new["text"].map(fingerprint)
new["body_id"] = new["body"].map(fingerprint)

overlap = (
    new["content_id"].isin(existing) |
    new["body_id"].isin(existing)
)

print("\nRecognized exact overlaps:", overlap.sum())

new = new[~overlap].copy()

conflicts = new.groupby(
    "body_id"
)["label"].transform("nunique")

print("Conflicting label records:",
      (conflicts > 1).sum())

new = new[conflicts == 1].copy()
new = new.drop_duplicates("body_id")

print("\nRemaining candidate records:", len(new))

print("\nCandidate labels:")
print(new["label"].value_counts())

print("\nCandidate sources and labels:")
print(pd.crosstab(new["source"], new["label"]))

new["label"] = new["label"].astype(int)

new[
    ["text", "label", "source", "content_id", "body_id"]
].to_csv(
    "datasets/v4/processed/email_additional_candidates.csv",
    index=False
)

print("\nEmail candidate dataset saved.")
