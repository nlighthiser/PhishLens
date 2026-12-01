from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

REPORTS = ROOT / "ai/evaluation/reports"

GRAPHS = REPORTS / "graphs"


def main():
    GRAPHS.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        REPORTS / "url_model_comparison.csv"
    )

    metrics = {
        "accuracy": "Validation Accuracy",
        "precision": "Validation Precision",
        "recall": "Phishing Recall",
        "f1": "F1 Score",
        "average_precision": "Average Precision",
        "false_positives": "False Positives",
        "false_negatives": "False Negatives",
        "training_seconds": "Model Fitting Time",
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
            ax.set_ylabel("Percentage")
            ax.set_ylim(0, 100)

        elif column == "training_seconds":
            ax.set_ylabel("Seconds")

        else:
            ax.set_ylabel("Count")

        bars = ax.bar(
            df["model"],
            values,
            color="#2563eb",
        )

        ax.set_title(title)

        ax.bar_label(
            bars,
            fmt="%.2f",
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

    print("\nAll performance graphs created.")


if __name__ == "__main__":
    main()
