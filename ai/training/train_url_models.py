import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import skops.io as sio

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from ai.features.url_features import (
    prepare_url,
    extract_feature_table,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "datasets/processed/splits/urls"
MODELS = ROOT / "ai/models"
REPORTS = ROOT / "ai/evaluation/reports"

RANDOM_STATE = 42


def load_partition(filename):
    df = pd.read_csv(
        DATA / filename,
        usecols=["text", "label"],
        keep_default_na=False,
    )

    df["text"] = df["text"].map(prepare_url)
    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Invalid dataset labels."
        )

    return df


def evaluate_model(model, features, labels):
    started = time.perf_counter()

    probabilities = model.predict_proba(
        features
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    elapsed = time.perf_counter() - started

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(labels, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                labels,
                probabilities,
            )
        ),

        "false_positive_rate": float(
            fp / max(fp + tn, 1)
        ),

        "false_negative_rate": float(
            fn / max(fn + tp, 1)
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),

        "prediction_seconds": round(
            elapsed, 4
        ),

        "threshold": 0.5,
    }


def print_metrics(name, metrics):
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


def train_numeric_model(train, validation):
    print("\nTRAINING NUMERICAL URL MODEL")
    print("Extracting numerical features...")

    x_train = extract_feature_table(
        train["text"]
    )

    x_validation = extract_feature_table(
        validation["text"]
    )

    y_train = train["label"]
    y_validation = validation["label"]

    print("Training shape:", x_train.shape)
    print("Validation shape:", x_validation.shape)

    model = Pipeline([
        (
            "scaler",
            StandardScaler(),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    started = time.perf_counter()

    model.fit(x_train, y_train)

    elapsed = time.perf_counter() - started

    metrics = evaluate_model(
        model,
        x_validation,
        y_validation,
    )

    metrics["training_seconds"] = round(
        elapsed, 4
    )

    metrics["feature_count"] = len(
        x_train.columns
    )

    filename = MODELS / "url_numeric.skops"

    sio.dump(model, filename)

    print("Model saved:", filename.name)

    print_metrics(
        "Numerical URL classifier",
        metrics,
    )

    return metrics


def train_character_model(train, validation):
    print("\nTRAINING CHARACTER URL MODEL")
    print("Learning character-level URL patterns...")

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(3, 4),
                min_df=3,
                max_features=60000,
                lowercase=False,
                sublinear_tf=True,
                dtype=np.float32,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    started = time.perf_counter()

    model.fit(
        train["text"],
        train["label"],
    )

    elapsed = time.perf_counter() - started

    metrics = evaluate_model(
        model,
        validation["text"],
        validation["label"],
    )

    metrics["training_seconds"] = round(
        elapsed, 4
    )

    metrics["feature_count"] = len(
        model.named_steps["tfidf"].vocabulary_
    )

    filename = MODELS / "url_character.skops"

    sio.dump(model, filename)

    print("Model saved:", filename.name)

    print_metrics(
        "Character URL classifier",
        metrics,
    )

    return metrics


def main():
    print("PHISHLENS URL MODEL TRAINING")
    print("=" * 60)

    MODELS.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    train = load_partition("train.csv")

    validation = load_partition(
        "validation.csv"
    )

    print("Training records:", len(train))
    print("Validation records:", len(validation))

    print("Testing dataset: NOT LOADED")

    results = {}

    results["numeric"] = train_numeric_model(
        train,
        validation,
    )

    gc.collect()

    results["character"] = train_character_model(
        train,
        validation,
    )

    gc.collect()

    best_model = max(
        results,
        key=lambda name: (
            results[name]["average_precision"]
        ),
    )

    report = {
        "dataset": "phiusiil",
        "training_records": len(train),
        "validation_records": len(validation),
        "random_seed": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "selection_metric": "average_precision",
        "best_baseline": best_model,
        "models": results,
        "testing_dataset_used": False,
        "probabilities_calibrated": False,
    }

    destination = (
        REPORTS
        / "url_baseline_results.json"
    )

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("URL BASELINE TRAINING COMPLETE")
    print("=" * 60)

    print("Best baseline:", best_model)

    print(
        "Validation average precision:",
        results[best_model]["average_precision"],
    )

    print("Results saved:", destination)


if __name__ == "__main__":
    main()
