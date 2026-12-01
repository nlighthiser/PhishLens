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
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
)

from ai.features.url_features import (
    prepare_url,
    extract_feature_table,
)

from ai.training.train_advanced_url_models import (
    create_candidates,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "datasets/processed/splits/urls_v2"
MODELS = ROOT / "ai/models/v2"
REPORTS = ROOT / "ai/evaluation/reports/v2"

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
            "Invalid classification labels."
        )

    return df


def evaluate_probabilities(
    labels,
    probabilities,
    threshold=0.5,
):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(
                labels, predictions
            )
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
            roc_auc_score(
                labels, probabilities
            )
        ),

        "average_precision": float(
            average_precision_score(
                labels, probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                labels, probabilities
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
        "threshold": float(threshold),
    }


def subgroup_metrics(
    labels,
    probabilities,
    features,
    threshold=0.5,
):
    labels = np.asarray(labels)

    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    nonroot = (
        (features["path_depth"] > 0)
        | (features["query_length"] > 0)
    ).to_numpy()

    https = (
        features["uses_https"] == 1
    ).to_numpy()

    groups = {
        "legitimate_root":
            (labels == 0) & ~nonroot,

        "legitimate_path_or_query":
            (labels == 0) & nonroot,

        "legitimate_non_https":
            (labels == 0) & ~https,

        "legitimate_https":
            (labels == 0) & https,

        "phishing_https":
            (labels == 1) & https,

        "phishing_root":
            (labels == 1) & ~nonroot,

        "phishing_path_or_query":
            (labels == 1) & nonroot,
    }

    report = {}

    for name, mask in groups.items():
        count = int(mask.sum())

        errors = int(
            (
                predictions[mask]
                != labels[mask]
            ).sum()
        )

        report[name] = {
            "records": count,
            "errors": errors,

            "error_rate": (
                errors / count
                if count
                else None
            ),

            "small_sample_warning": count < 100,
        }

    return report


def numeric_baseline():
    return Pipeline([
        ("scaler", StandardScaler()),

        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                max_iter=500,
                random_state=RANDOM_STATE,
            ),
        ),
    ])


def character_baseline():
    return Pipeline([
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


def save_model(name, model):
    if name == "lightgbm":
        destination = (
            MODELS / "url_lightgbm_v2.txt"
        )

        model.booster_.save_model(
            str(destination)
        )

    elif name == "xgboost":
        destination = (
            MODELS / "url_xgboost_v2.ubj"
        )

        model.save_model(str(destination))

    else:
        destination = (
            MODELS / f"url_{name}_v2.skops"
        )

        sio.dump(model, destination)

    return destination


def print_metrics(name, metrics):
    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "average_precision",
        "brier_score",
        "false_positive_rate",
        "false_negative_rate",
    ]:
        print(f"{key}: {metrics[key]:.6f}")

    print(
        "False positives:",
        metrics["false_positives"],
    )

    print(
        "False negatives:",
        metrics["false_negatives"],
    )


def main():
    print("PHISHLENS URL MODEL TRAINING V2")
    print("=" * 60)

    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = load_partition("train.csv")

    validation = load_partition(
        "validation.csv"
    )

    print("Training records:", len(train))

    print(
        "Validation records:",
        len(validation),
    )

    print("Testing dataset: NOT LOADED")

    print("\nExtracting numerical features...")

    x_train = extract_feature_table(
        train["text"]
    )

    x_validation = extract_feature_table(
        validation["text"]
    )

    y_train = train["label"]
    y_validation = validation["label"]

    schema = list(x_train.columns)

    (MODELS / "url_feature_schema.json").write_text(
        json.dumps(schema, indent=4),
        encoding="utf-8",
    )

    candidates = {
        "numeric": numeric_baseline(),
        "character": character_baseline(),
        **create_candidates(),
    }

    results = {}
    saved_probabilities = {}

    for name in list(candidates):
        model = candidates.pop(name)

        print("\nTraining:", name)

        if name == "character":
            training_input = train["text"]
            validation_input = validation["text"]

        else:
            training_input = x_train
            validation_input = x_validation

        start = time.perf_counter()

        model.fit(
            training_input,
            y_train,
        )

        training_seconds = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        probabilities = model.predict_proba(
            validation_input
        )[:, 1]

        prediction_seconds = (
            time.perf_counter() - start
        )

        metrics = evaluate_probabilities(
            y_validation,
            probabilities,
        )

        metrics["subgroups"] = subgroup_metrics(
            y_validation,
            probabilities,
            x_validation,
        )

        metrics["training_seconds"] = round(
            training_seconds, 4
        )

        metrics["prediction_seconds"] = round(
            prediction_seconds, 4
        )

        path = save_model(name, model)

        metrics["model_file"] = path.name

        metrics["model_size_bytes"] = (
            path.stat().st_size
        )

        results[name] = metrics

        if name in {"character", "extra_trees"}:
            saved_probabilities[name] = (
                probabilities.copy()
            )

        print_metrics(name, metrics)
        print("Saved:", path.name)

        del model
        gc.collect()

    # Experimental equal-weight ensemble.

    ensemble_probabilities = (
        0.5 * saved_probabilities["character"]
        + 0.5 * saved_probabilities["extra_trees"]
    )

    ensemble_metrics = evaluate_probabilities(
        y_validation,
        ensemble_probabilities,
    )

    ensemble_metrics["subgroups"] = subgroup_metrics(
        y_validation,
        ensemble_probabilities,
        x_validation,
    )

    results["ensemble"] = ensemble_metrics

    ensemble_configuration = {
        "models": [
            "url_character_v2.skops",
            "url_extra_trees_v2.skops",
        ],

        "weights": [0.5, 0.5],
        "threshold": 0.5,
        "calibrated": False,
    }

    (MODELS / "url_ensemble_v2.json").write_text(
        json.dumps(
            ensemble_configuration,
            indent=4,
        ),
        encoding="utf-8",
    )

    print_metrics(
        "Ensemble",
        ensemble_metrics,
    )

    best = max(
        results,
        key=lambda name: (
            results[name]["average_precision"]
        ),
    )

    report = {
        "dataset_version": 2,
        "training_records": len(train),
        "validation_records": len(validation),
        "random_seed": RANDOM_STATE,
        "sklearn_version": sklearn.__version__,
        "selection_metric": "average_precision",
        "best_validation_candidate": best,
        "probabilities_calibrated": False,
        "testing_dataset_used": False,
        "models": results,
    }

    destination = (
        REPORTS / "url_v2_results.json"
    )

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("VERSION 2 TRAINING COMPLETE")
    print("=" * 60)

    print("Best validation candidate:", best)
    print("Report saved:", destination)
    print("Production selection: PENDING")


if __name__ == "__main__":
    main()
