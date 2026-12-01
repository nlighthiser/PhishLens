import gc
import json
import time
from pathlib import Path

import lightgbm as lgb
import pandas as pd
import skops.io as sio

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
)
from xgboost import XGBClassifier

from ai.features.url_features import (
    extract_feature_table,
)
from ai.training.train_url_models import (
    load_partition,
    evaluate_model,
    print_metrics,
)


ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "ai/models"
REPORTS = ROOT / "ai/evaluation/reports"

RANDOM_STATE = 42
THREADS = 4


def create_candidates():
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=THREADS,
        ),

        "extra_trees": ExtraTreesClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=THREADS,
        ),

        "lightgbm": lgb.LGBMClassifier(
            objective="binary",
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=10,
            min_child_samples=20,
            random_state=RANDOM_STATE,
            n_jobs=THREADS,
            verbosity=-1,
        ),

        "xgboost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=THREADS,
        ),
    }


def save_model(name, model):
    if name == "lightgbm":
        path = MODELS / "url_lightgbm.txt"
        model.booster_.save_model(str(path))

    elif name == "xgboost":
        path = MODELS / "url_xgboost.ubj"
        model.save_model(str(path))

    else:
        path = MODELS / f"url_{name}.skops"
        sio.dump(model, path)

    return path


def main():
    print("PHISHLENS ADVANCED URL MODEL TRAINING")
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
    validation = load_partition("validation.csv")

    print("Training records:", len(train))
    print("Validation records:", len(validation))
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

    feature_names = list(x_train.columns)

    feature_path = MODELS / "url_feature_schema.json"

    feature_path.write_text(
        json.dumps(feature_names, indent=4),
        encoding="utf-8",
    )

    results = {}
    candidates = create_candidates()

    for name in list(candidates):
        model = candidates.pop(name)

        print("\n" + "=" * 60)
        print("TRAINING:", name.upper())
        print("=" * 60)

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
            feature_names
        )

        path = save_model(name, model)

        metrics["model_file"] = path.name
        metrics["model_size_bytes"] = (
            path.stat().st_size
        )

        results[name] = metrics

        print_metrics(name, metrics)

        print("Model saved:", path.name)

        del model
        gc.collect()

    best_model = max(
        results,
        key=lambda name: (
            results[name]["average_precision"]
        ),
    )

    report = {
        "training_records": len(train),
        "validation_records": len(validation),
        "random_seed": RANDOM_STATE,
        "selection_metric": "average_precision",
        "best_advanced_model": best_model,
        "models": results,
        "testing_dataset_used": False,
        "probabilities_calibrated": False,
    }

    output = (
        REPORTS
        / "url_advanced_results.json"
    )

    output.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("ADVANCED URL TRAINING COMPLETE")
    print("=" * 60)

    print("Best advanced model:", best_model)

    print(
        "Validation average precision:",
        results[best_model]["average_precision"],
    )

    print("Report saved:", output.name)


if __name__ == "__main__":
    main()
