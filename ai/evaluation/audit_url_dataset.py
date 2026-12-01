import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from ai.features.url_features import (
    extract_feature_table,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "datasets/processed/splits/urls"
REPORTS = ROOT / "ai/evaluation/reports"

FEATURES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_length",
    "subdomain_count",
    "digit_ratio",
    "uses_https",
    "hostname_is_ip",
    "path_depth",
    "character_entropy",
    "suspicious_word_count",
]


def audit_partition(filename):
    df = pd.read_csv(
        DATA / filename,
        usecols=["text", "label"],
        keep_default_na=False,
    )

    features = extract_feature_table(df["text"])
    features["label"] = df["label"].to_numpy()

    report = {}

    print("\n" + "=" * 60)
    print(filename.upper())
    print("=" * 60)

    for name in FEATURES:
        legitimate = features.loc[
            features["label"] == 0, name
        ]

        phishing = features.loc[
            features["label"] == 1, name
        ]

        auc = roc_auc_score(
            features["label"],
            features[name],
        )

        separation = max(auc, 1 - auc)

        report[name] = {
            "legitimate_mean": float(
                legitimate.mean()
            ),
            "phishing_mean": float(
                phishing.mean()
            ),
            "legitimate_median": float(
                legitimate.median()
            ),
            "phishing_median": float(
                phishing.median()
            ),
            "single_feature_auc": float(
                separation
            ),
        }

        print(f"\nFeature: {name}")

        for key, value in report[name].items():
            print(f"  {key}: {value:.4f}")

        if separation >= 0.95:
            print(
                "  WARNING: Investigate possible "
                "dataset shortcut."
            )

    root_only = (
        (features["path_depth"] == 0)
        & (features["query_length"] == 0)
    )

    report["root_only_percentage"] = {
        "legitimate": float(
            root_only[
                features["label"] == 0
            ].mean() * 100
        ),
        "phishing": float(
            root_only[
                features["label"] == 1
            ].mean() * 100
        ),
    }

    print("\nRoot-only URL percentages:")
    print(report["root_only_percentage"])

    return report


def main():
    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    report = {
        "training": audit_partition("train.csv"),
        "validation": audit_partition(
            "validation.csv"
        ),
        "testing_dataset_used": False,
    }

    output = REPORTS / "url_dataset_audit.json"

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nDATASET AUDIT COMPLETE")
    print("Report saved:", output.name)


if __name__ == "__main__":
    main()
