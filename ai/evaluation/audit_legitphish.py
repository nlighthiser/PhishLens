import json
from pathlib import Path

import pandas as pd

from ai.features.url_features import (
    extract_feature_table,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = (
    ROOT
    / "datasets/processed/urls/legitphish"
    / "legitphish_clean.csv"
)

REPORTS = ROOT / "ai/evaluation/reports"


def main():
    print("PHISHLENS LEGITPHISH DATASET AUDIT")
    print("=" * 60)

    df = pd.read_csv(
        DATA,
        keep_default_na=False,
    )

    features = extract_feature_table(
        df["text"]
    )

    features["label"] = df["label"].to_numpy()

    report = {}

    for label, name in [
        (0, "legitimate"),
        (1, "phishing"),
    ]:
        subset = features.loc[
            features["label"] == label
        ]

        domains = df.loc[
            df["label"] == label,
            "group",
        ]

        root_only = (
            (subset["path_depth"] == 0)
            & (subset["query_length"] == 0)
        )

        report[name] = {
            "records": int(len(subset)),

            "unique_domains": int(
                domains.nunique()
            ),

            "largest_domain_percentage": float(
                domains.value_counts(
                    normalize=True
                ).iloc[0] * 100
            ),

            "average_url_length": float(
                subset["url_length"].mean()
            ),

            "average_hostname_length": float(
                subset["hostname_length"].mean()
            ),

            "average_path_length": float(
                subset["path_length"].mean()
            ),

            "average_query_length": float(
                subset["query_length"].mean()
            ),

            "https_percentage": float(
                subset["uses_https"].mean() * 100
            ),

            "root_only_percentage": float(
                root_only.mean() * 100
            ),

            "with_path_or_query_percentage": float(
                (~root_only).mean() * 100
            ),
        }

        print("\n" + name.upper())
        print("=" * 60)

        for key, value in report[name].items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        REPORTS / "legitphish_audit.json"
    )

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nAUDIT COMPLETE")
    print("Report saved:", destination.name)


if __name__ == "__main__":
    main()
