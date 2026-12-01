import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import ConfusionMatrixDisplay


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "ai/evaluation/reports/v3"
GRAPHS = REPORTS / "final_graphs"


def main():
    GRAPHS.mkdir(parents=True, exist_ok=True)

    report = json.loads(
        (
            REPORTS / "url_final_test_results.json"
        ).read_text()
    )

    metrics = report["metrics"]

    matrix = np.array([
        [
            metrics["true_negatives"],
            metrics["false_positives"],
        ],
        [
            metrics["false_negatives"],
            metrics["true_positives"],
        ],
    ])

    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Legitimate", "Phishing"],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format=",d",
    )

    ax.set_title(
        "PhishLens Final URL Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        GRAPHS / "confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)

    targets = report["performance_targets"]

    names = list(targets)

    actual = [
        targets[name]["actual"] * 100
        for name in names
    ]

    goals = [
        targets[name]["target"] * 100
        for name in names
    ]

    positions = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.bar(
        positions - 0.2,
        actual,
        width=0.4,
        label="Actual performance",
    )

    ax.bar(
        positions + 0.2,
        goals,
        width=0.4,
        label="Development target",
    )

    ax.set_xticks(
        positions,
        labels=names,
        rotation=30,
        ha="right",
    )

    ax.set_ylabel("Percentage")
    ax.set_title("PhishLens Final Model Performance")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        GRAPHS / "performance_targets.png",
        dpi=200,
    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))

    bars = ax.bar(
        ["Raw", "Calibrated"],
        [
            report["raw_reference_metrics"][
                "brier_score"
            ],
            metrics["brier_score"],
        ],
    )

    ax.bar_label(
        bars,
        fmt="%.6f",
        padding=3,
    )

    ax.set_title("Probability Prediction Quality")
    ax.set_ylabel("Brier Score - Lower Is Better")

    fig.tight_layout()

    fig.savefig(
        GRAPHS / "calibration_comparison.png",
        dpi=200,
    )

    plt.close(fig)

    print("Final evaluation graphs created.")


if __name__ == "__main__":
    main()
