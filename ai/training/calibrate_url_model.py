import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

from ai.inference.url_runtime import (
    URLRuntime,
    probability_logits,
    apply_calibration,
    model_hashes,
    read_json,
)

from ai.preprocessing.split_datasets import (
    best_group_split,
)

from ai.training.train_url_models_v2 import (
    evaluate_probabilities,
)


ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "datasets/processed/splits/urls_v3"
MODELS = ROOT / "ai/models/v3"
REPORTS = ROOT / "ai/evaluation/reports/v3"

TARGET_FPR = 0.01
RANDOM_STATE = 42


def select_threshold(
    labels,
    probabilities,
    target_fpr=TARGET_FPR,
):
    fpr, tpr, thresholds = roc_curve(
        labels,
        probabilities,
        drop_intermediate=False,
    )

    candidates = [
        index
        for index in range(len(thresholds))
        if fpr[index] <= target_fpr
        and np.isfinite(thresholds[index])
        and 0 <= thresholds[index] <= 1
    ]

    if not candidates:
        return 1.0

    best = max(
        candidates,
        key=lambda index: (
            tpr[index],
            -fpr[index],
            thresholds[index],
        ),
    )

    if tpr[best] == 0:
        return 1.0

    return float(thresholds[best])


def main():
    print("PHISHLENS URL MODEL CALIBRATION")
    print("=" * 60)

    if (
        REPORTS / "url_final_test_results.json"
    ).exists():
        raise RuntimeError(
            "Final testing already completed. "
            "Do not recalibrate using test feedback."
        )

    validation_report = read_json(
        REPORTS / "url_v3_results.json"
    )

    name = validation_report[
        "best_validation_candidate"
    ]

    print("Selected candidate:", name)

    calibration = pd.read_csv(
        DATA / "calibration.csv",
        keep_default_na=False,
    )

    calibration["label"] = (
        calibration["label"].astype(int)
    )

    calibration_fit, threshold_set = (
        best_group_split(
            calibration,
            test_size=0.5,
            seed=RANDOM_STATE,
        )
    )

    overlap = (
        set(calibration_fit["split_group"])
        & set(threshold_set["split_group"])
    )

    if overlap:
        raise ValueError(
            "Calibration domain overlap detected."
        )

    for partition in [
        calibration_fit,
        threshold_set,
    ]:
        counts = partition["label"].value_counts()

        if len(counts) != 2 or counts.min() < 100:
            raise ValueError(
                "Insufficient calibration examples."
            )

    print(
        "Calibration fitting records:",
        len(calibration_fit),
    )

    print(
        "Threshold selection records:",
        len(threshold_set),
    )

    runtime = URLRuntime(name)

    fit_raw = runtime.raw_probabilities(
        calibration_fit["text"]
    )

    selection_raw = runtime.raw_probabilities(
        threshold_set["text"]
    )

    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    calibrator.fit(
        probability_logits(
            fit_raw
        ).reshape(-1, 1),
        calibration_fit["label"],
    )

    coefficient = float(
        calibrator.coef_[0, 0]
    )

    intercept = float(
        calibrator.intercept_[0]
    )

    if (
        not np.isfinite(coefficient)
        or not np.isfinite(intercept)
        or coefficient <= 0
    ):
        raise ValueError(
            "Invalid calibration coefficients."
        )

    calibrated = apply_calibration(
        selection_raw,
        coefficient,
        intercept,
    )

    threshold = select_threshold(
        threshold_set["label"],
        calibrated,
    )

    before = evaluate_probabilities(
        threshold_set["label"],
        selection_raw,
        threshold=0.5,
    )

    after = evaluate_probabilities(
        threshold_set["label"],
        calibrated,
        threshold=threshold,
    )

    configuration = {
        "model": name,
        "model_version": 3,
        "calibration_method": "logistic_on_logit",
        "coefficient": coefficient,
        "intercept": intercept,
        "threshold": threshold,
        "target_false_positive_rate": TARGET_FPR,
        "artifact_sha256": model_hashes(name),
        "deployment_approved": False,
    }

    report = {
        "model": name,

        "calibration_fit_records":
            len(calibration_fit),

        "threshold_selection_records":
            len(threshold_set),

        "calibration_domain_overlap": False,

        "before_calibration": before,

        "after_calibration_and_threshold":
            after,

        "configuration": configuration,

        "test_dataset_used": False,
    }

    (
        MODELS / "url_production_candidate.json"
    ).write_text(
        json.dumps(configuration, indent=4),
        encoding="utf-8",
    )

    (
        REPORTS / "url_calibration_results.json"
    ).write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )

    print("\nCALIBRATION COMPLETE")
    print("Selected model:", name)
    print("Decision threshold:", threshold)
    print("Brier score before:", before["brier_score"])
    print("Brier score after:", after["brier_score"])
    print("Recall:", after["recall"])

    print(
        "False positive rate:",
        after["false_positive_rate"],
    )

    print("Final testing: PENDING")

    if threshold == 1.0:
        print(
            "WARNING: No useful warning threshold "
            "met the false positive target."
        )


if __name__ == "__main__":
    main()
