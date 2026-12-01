import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

REPORTS = (
    ROOT / "ai/evaluation/reports/v3"
)


def main():
    report = json.loads(
        (
            REPORTS / "url_v3_results.json"
        ).read_text(encoding="utf-8")
    )

    rows = []
    subgroup_rows = []

    for name, metrics in report["models"].items():

        rows.append({
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],

            "average_precision":
                metrics["average_precision"],

            "brier_score":
                metrics["brier_score"],

            "false_positives":
                metrics["false_positives"],

            "false_negatives":
                metrics["false_negatives"],
        })

        for subgroup, values in (
            metrics["subgroups"].items()
        ):
            subgroup_rows.append({
                "model": name,
                "subgroup": subgroup,
                **values,
            })

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        by=["average_precision", "f1"],
        ascending=False,
    )

    comparison.to_csv(
        REPORTS / "url_v3_comparison.csv",
        index=False,
    )

    print("VERSION 3 MODEL COMPARISON")
    print("=" * 100)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    subgroups = pd.DataFrame(subgroup_rows)

    subgroups.to_csv(
        REPORTS / "url_v3_subgroups.csv",
        index=False,
    )

    for subgroup in [
        "legitimate_path_or_query",
        "legitimate_non_https",
        "phishing_https",
        "phishing_root",
    ]:

        print("\n", subgroup.upper())

        print(
            subgroups.loc[
                subgroups["subgroup"] == subgroup
            ].to_string(index=False)
        )

    print("\nTop validation candidate:")

    print(
        comparison.iloc[0]["model"]
    )


if __name__ == "__main__":
    main()
