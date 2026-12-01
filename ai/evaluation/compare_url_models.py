import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "ai/evaluation/reports"


def main():
    baseline = json.loads(
        (
            REPORTS / "url_baseline_results.json"
        ).read_text(encoding="utf-8")
    )

    advanced = json.loads(
        (
            REPORTS / "url_advanced_results.json"
        ).read_text(encoding="utf-8")
    )

    models = {
        **baseline["models"],
        **advanced["models"],
    }

    rows = []

    for name, metrics in models.items():
        rows.append({
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "average_precision": metrics[
                "average_precision"
            ],
            "false_positives": metrics[
                "false_positives"
            ],
            "false_negatives": metrics[
                "false_negatives"
            ],
            "training_seconds": metrics[
                "training_seconds"
            ],
            "prediction_seconds": metrics[
                "prediction_seconds"
            ],
        })

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(
        by=[
            "average_precision",
            "f1",
            "recall",
        ],
        ascending=False,
    ).reset_index(drop=True)

    print("PHISHLENS URL MODEL COMPARISON")
    print("=" * 100)

    print(
        comparison.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    comparison.to_csv(
        REPORTS / "url_model_comparison.csv",
        index=False,
    )

    print("\nTop-ranked model:")

    print(
        comparison.iloc[0]["model"]
    )

    print(
        "\nTesting dataset remains reserved."
    )

    print(
        "Final production selection pending "
        "calibration and independent evaluation."
    )


if __name__ == "__main__":
    main()
