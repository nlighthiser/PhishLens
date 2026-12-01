from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

REPORTS = (
    ROOT / "ai/evaluation/reports/v2"
)

GRAPHS = REPORTS / "graphs"


def main():
    GRAPHS.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        REPORTS / "url_v2_comparison.csv"
    )

    metrics = {
        "accuracy": "Validation Accuracy",
        "precision": "Phishing Precision",
        "recall": "Phishing Recall",
        "f1": "F1 Score",
        "average_precision": "Average Precision",
        "brier_score": "Brier Score",
        "false_positives": "False Positives",
        "false_negatives": "False Negatives",
    }

    for column, title in metrics.items():

        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        values = df[column]

        if column in {
            "accuracy",
            "precision",
            "recall",
            "f1",
            "average_precision",
        }:
            values = values * 100
            ax.set_ylim(0, 105)
            ax.set_ylabel("Percentage")

        elif column == "brier_score":
            ax.set_ylabel(
                "Score — Lower Is Better"
            )

        else:
            ax.set_ylabel("Count")

        bars = ax.bar(
            df["model"],
            values,
            color="#2563eb",
        )

        ax.set_title(
            f"PhishLens V2 — {title}"
        )

        ax.bar_label(
            bars,
            fmt=(
                "%.4f"
                if column == "brier_score"
                else "%.2f"
            ),
            padding=3,
        )

        ax.tick_params(
            axis="x",
            rotation=30,
        )

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        fig.tight_layout()

        destination = (
            GRAPHS / f"{column}.png"
        )

        fig.savefig(
            destination,
            dpi=200,
            bbox_inches="tight",
        )

        plt.close(fig)

        print("Saved:", destination.name)

    print("\nALL V2 GRAPHS GENERATED")


if __name__ == "__main__":
    main()
