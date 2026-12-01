import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

REPORTS = (
    ROOT / "ai/evaluation/reports/v2"
)


def main():
    report = json.loads(
        (
            REPORTS / "url_v2_results.json"
        ).read_text(encoding="utf-8")
    )

    rows = []
    subgroup_rows = []

    for name, model in report["models"].items():

        rows.append({
            "model": name,
            "accuracy": model["accuracy"],
            "precision": model["precision"],
            "recall": model["recall"],
            "f1": model["f1"],
            "roc_auc": model["roc_auc"],

            "average_precision":
                model["average_precision"],

            "brier_score":
                model["brier_score"],

            "false_positives":
                model["false_positives"],

            "false_negatives":
                model["false_negatives"],
        })

        for subgroup, metrics in (
            model["subgroups"].items()
        ):
            subgroup_rows.append({
                "model": name,
                "subgroup": subgroup,

                "records":
                    metrics["records"],

                "errors":
                    metrics["errors"],

                "error_rate":
                    metrics["error_rate"],

                "small_sample_warning":
                    metrics["small_sample_warning"],
            })

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        by=["average_precision", "f1"],
        ascending=False,
    )

    print("PHISHLENS VERSION 2 MODEL COMPARISON")
    print("=" * 100)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    comparison.to_csv(
        REPORTS / "url_v2_comparison.csv",
        index=False,
    )

    subgroups = pd.DataFrame(subgroup_rows)

    subgroups.to_csv(
        REPORTS / "url_v2_subgroups.csv",
        index=False,
    )

    print("\nLEGITIMATE URLS WITH PATHS OR QUERIES")
    print("=" * 100)

    print(
        subgroups.loc[
            subgroups["subgroup"]
            == "legitimate_path_or_query"
        ].to_string(index=False)
    )

    print("\nPHISHING URLS USING HTTPS")
    print("=" * 100)

    print(
        subgroups.loc[
            subgroups["subgroup"]
            == "phishing_https"
        ].to_string(index=False)
    )

    print("\nLEGITIMATE NON-HTTPS URLS")
    print("=" * 100)

    print(
        subgroups.loc[
            subgroups["subgroup"]
            == "legitimate_non_https"
        ].to_string(index=False)
    )

    print("\nTop validation candidate:")

    print(
        comparison.iloc[0]["model"]
    )

    print(
        "\nIndependent evaluation and "
        "calibration remain pending."
    )


if __name__ == "__main__":
    main()
