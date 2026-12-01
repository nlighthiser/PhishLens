import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

from ai.inference.url_runtime import (
    CalibratedURLRuntime,
    apply_calibration,
    file_hash,
)

from ai.features.url_features import (
    MAX_URL_LENGTH,
    extract_feature_table,
)

from ai.training.train_url_models_v2 import (
    subgroup_metrics,
)


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets/processed/splits/urls_v3"
MODELS = ROOT / "ai/models/v3"
REPORTS = ROOT / "ai/evaluation/reports/v3"

BATCH_SIZE = 2048

TARGETS = {
    "accuracy": 0.95,
    "precision": 0.95,
    "recall": 0.90,
    "f1": 0.90,
    "roc_auc": 0.95,
    "false_positive_rate": 0.01,
    "false_negative_rate": 0.10,
}


def calculate_metrics(labels, probabilities, threshold):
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
        "threshold": float(threshold),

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
                labels, probabilities
            )
        ),

        "brier_score": float(
            brier_score_loss(
                labels, probabilities
            )
        ),

        "false_positive_rate": float(
            fp / (fp + tn)
        ),

        "false_negative_rate": float(
            fn / (fn + tp)
        ),

        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def check_targets(metrics):
    results = {}

    for name, target in TARGETS.items():
        actual = metrics[name]

        if name in {
            "false_positive_rate",
            "false_negative_rate",
        }:
            passed = actual <= target
        else:
            passed = actual >= target

        results[name] = {
            "target": target,
            "actual": actual,
            "passed": bool(passed),
        }

    return results


def main():
    print("PHISHLENS FINAL URL MODEL EVALUATION")
    print("=" * 60)

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination = (
        REPORTS / "url_final_test_results.json"
    )

    if destination.exists():
        raise RuntimeError(
            "Final evaluation already exists. "
            "Preserve the original report."
        )

    config_path = (
        MODELS / "url_production_candidate.json"
    )

    config_hash = file_hash(config_path)

    runtime = CalibratedURLRuntime()
    config = runtime.config

    threshold = float(config["threshold"])

    if not 0 < threshold < 1:
        raise ValueError(
            "Invalid decision threshold."
        )

    test_path = DATA / "test.csv"

    test_hash = file_hash(test_path)

    df = pd.read_csv(
        test_path,
        usecols=["text", "label"],
        keep_default_na=False,
    )

    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError("Invalid test labels.")

    print("Model:", config["model"])
    print("Threshold:", threshold)
    print("Model integrity: PASSED")
    print("Testing records:", len(df))

    labels = []
    raw_predictions = []
    calibrated_predictions = []
    feature_batches = []

    rejected = {
        "legitimate": 0,
        "phishing": 0,
    }

    prediction_seconds = 0.0
    started = time.perf_counter()

    for start in range(0, len(df), BATCH_SIZE):
        batch = df.iloc[
            start:start + BATCH_SIZE
        ].reset_index(drop=True)

        batch["text"] = batch["text"].str.strip()

        features = extract_feature_table(
            batch["text"].tolist()
        ).reset_index(drop=True)

        valid = (
            batch["text"].str.len().between(
                1, MAX_URL_LENGTH
            ).to_numpy()
            & features["parse_error"].eq(
                0
            ).to_numpy()
        )

        rejected_labels = batch.loc[
            ~valid, "label"
        ]

        rejected["legitimate"] += int(
            (rejected_labels == 0).sum()
        )

        rejected["phishing"] += int(
            (rejected_labels == 1).sum()
        )

        valid_batch = batch.loc[valid]

        if not valid_batch.empty:
            prediction_start = time.perf_counter()

            raw = runtime.runtime.raw_probabilities(
                valid_batch["text"].tolist()
            )

            calibrated = apply_calibration(
                raw,
                config["coefficient"],
                config["intercept"],
            )

            prediction_seconds += (
                time.perf_counter()
                - prediction_start
            )

            labels.extend(
                valid_batch["label"].tolist()
            )

            raw_predictions.extend(raw.tolist())

            calibrated_predictions.extend(
                calibrated.tolist()
            )

            feature_batches.append(
                features.loc[valid].copy()
            )

        completed = min(
            start + BATCH_SIZE,
            len(df),
        )

        print(
            f"Processed {completed:,} "
            f"of {len(df):,}"
        )

    labels = np.asarray(labels)

    if set(labels) != {0, 1}:
        raise ValueError(
            "Insufficient valid test records."
        )

    raw_predictions = np.asarray(
        raw_predictions
    )

    calibrated_predictions = np.asarray(
        calibrated_predictions
    )

    features = pd.concat(
        feature_batches,
        ignore_index=True,
    )

    metrics = calculate_metrics(
        labels,
        calibrated_predictions,
        threshold,
    )

    raw_metrics = calculate_metrics(
        labels,
        raw_predictions,
        0.5,
    )

    subgroups = subgroup_metrics(
        labels,
        calibrated_predictions,
        features,
        threshold=threshold,
    )

    targets = check_targets(metrics)

    all_passed = all(
        result["passed"]
        for result in targets.values()
    )

    if file_hash(config_path) != config_hash:
        raise RuntimeError(
            "Configuration changed during evaluation."
        )

    if file_hash(test_path) != test_hash:
        raise RuntimeError(
            "Test dataset changed during evaluation."
        )

    report = {
        "model": config["model"],
        "model_version": config["model_version"],
        "dataset": "Filtered PhreshPhish test",

        "test_records": len(df),
        "evaluated_records": len(labels),

        "rejected_records": rejected,

        "evaluation_coverage": (
            len(labels) / len(df)
        ),

        "threshold": threshold,

        "configuration_sha256": config_hash,
        "test_dataset_sha256": test_hash,

        "metrics": metrics,
        "raw_reference_metrics": raw_metrics,

        "subgroups": subgroups,
        "performance_targets": targets,

        "all_metric_targets_passed": all_passed,

        "prediction_seconds": prediction_seconds,

        "average_prediction_ms_per_url": (
            prediction_seconds
            / len(labels)
            * 1000
        ),

        "evaluation_seconds": (
            time.perf_counter() - started
        ),

        "model_integrity_passed": True,

        "test_data_used_for_tuning_in_this_run": False,

        "deployment_approved": False,
    }

    serialized = json.dumps(
        report,
        indent=4,
        allow_nan=False,
    )

    with destination.open(
        "x", encoding="utf-8"
    ) as file:
        file.write(serialized)

    print("\nFINAL EVALUATION RESULTS")
    print("=" * 60)

    for name, result in targets.items():
        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"{name}: "
            f"{result['actual']:.4%} "
            f"[{status}]"
        )

    print("\nConfusion matrix:")
    print("True negatives:", metrics["true_negatives"])
    print("False positives:", metrics["false_positives"])
    print("False negatives:", metrics["false_negatives"])
    print("True positives:", metrics["true_positives"])

    print("\nEvaluated records:", len(labels))
    print("Rejected records:", rejected)
    print("Brier score:", metrics["brier_score"])

    print("All metric targets passed:", all_passed)
    print("Deployment approval: PENDING")

    print("Report saved:", destination)


if __name__ == "__main__":
    main()
