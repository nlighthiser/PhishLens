import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import skops.io as sio

from ai.features.url_features import (
    prepare_url,
    extract_feature_table,
)

from ai.training.train_url_models_v2 import (
    numeric_baseline,
    character_baseline,
    evaluate_probabilities,
    subgroup_metrics,
)

from ai.training.train_advanced_url_models import (
    create_candidates,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = (
    ROOT / "datasets/processed/splits/urls_v3"
)

MODELS = ROOT / "ai/models/v3"

REPORTS = (
    ROOT / "ai/evaluation/reports/v3"
)


def load_partition(filename):
    df = pd.read_csv(
        DATA / filename,
        usecols=["text", "label"],
        keep_default_na=False,
    )

    df["text"] = df["text"].map(
        prepare_url
    )

    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(
            "Invalid dataset labels."
        )

    return df


def save_model(name, model):
    if name == "lightgbm":
        path = MODELS / "url_lightgbm_v3.txt"

        model.booster_.save_model(str(path))

    else:
        path = (
            MODELS / f"url_{name}_v3.skops"
        )

        sio.dump(model, path)

    return path


def main():
    print("PHISHLENS URL MODEL TRAINING V3")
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

    print(
        "Validation records:",
        len(validation),
    )

    print("Calibration data: NOT LOADED")
    print("Testing data: NOT LOADED")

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

    advanced = create_candidates()

    candidates = {
        "numeric": numeric_baseline(),
        "character": character_baseline(),
        "extra_trees": advanced["extra_trees"],
        "lightgbm": advanced["lightgbm"],
    }

    del advanced

    results = {}
    probabilities_saved = {}

    for name in list(candidates):

        model = candidates.pop(name)

        print("\nTRAINING:", name.upper())

        if name == "character":

            training_input = train["text"]
            validation_input = validation["text"]

        else:

            training_input = x_train
            validation_input = x_validation

        started = time.perf_counter()

        model.fit(
            training_input,
            y_train,
        )

        training_seconds = (
            time.perf_counter() - started
        )

        started = time.perf_counter()

        probabilities = model.predict_proba(
            validation_input
        )[:, 1]

        prediction_seconds = (
            time.perf_counter() - started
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

        metrics["training_seconds"] = (
            training_seconds
        )

        metrics["prediction_seconds"] = (
            prediction_seconds
        )

        path = save_model(name, model)

        metrics["model_file"] = path.name

        metrics["model_size_bytes"] = (
            path.stat().st_size
        )

        results[name] = metrics

        if name in {
            "character",
            "extra_trees",
        }:

            probabilities_saved[name] = (
                probabilities.copy()
            )

        print(
            "Accuracy:",
            metrics["accuracy"],
        )

        print(
            "Recall:",
            metrics["recall"],
        )

        print(
            "F1:",
            metrics["f1"],
        )

        print(
            "False positives:",
            metrics["false_positives"],
        )

        print(
            "False negatives:",
            metrics["false_negatives"],
        )

        print("Saved:", path.name)

        del model
        gc.collect()

    ensemble = (
        0.5 * probabilities_saved["character"]
        + 0.5 * probabilities_saved["extra_trees"]
    )

    results["ensemble"] = evaluate_probabilities(
        y_validation,
        ensemble,
    )

    results["ensemble"]["subgroups"] = (
        subgroup_metrics(
            y_validation,
            ensemble,
            x_validation,
        )
    )

    configuration = {
        "models": [
            "url_character_v3.skops",
            "url_extra_trees_v3.skops",
        ],

        "weights": [0.5, 0.5],
        "threshold": 0.5,
        "calibrated": False,
    }

    (
        MODELS / "url_ensemble_v3.json"
    ).write_text(
        json.dumps(configuration, indent=4),
        encoding="utf-8",
    )

    best = max(
        results,
        key=lambda name: (
            results[name]["average_precision"]
        ),
    )

    report = {
        "dataset": "phreshphish",
        "dataset_version": 3,
        "training_records": len(train),
        "validation_records": len(validation),
        "sklearn_version": sklearn.__version__,
        "best_validation_candidate": best,
        "selection_metric": "average_precision",
        "calibration_data_used": False,
        "testing_data_used": False,
        "models": results,
    }

    destination = (
        REPORTS / "url_v3_results.json"
    )

    destination.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nVERSION 3 TRAINING COMPLETE")
    print("Best validation candidate:", best)
    print("Report saved:", destination.name)


if __name__ == "__main__":
    main()
