import numpy as np
import pytest

from ai.inference.url_runtime import (
    probability_logits,
    apply_calibration,
    URLRuntime,
)

from ai.training.calibrate_url_model import (
    select_threshold,
)

from ai.evaluation.evaluate_final_url_model import (
    calculate_metrics,
    check_targets,
)


def test_probability_logit_midpoint():
    result = probability_logits([0.5])
    assert np.allclose(result, [0.0])


def test_probability_logit_boundaries():
    result = probability_logits([0.0, 1.0])
    assert np.isfinite(result).all()


@pytest.mark.parametrize(
    "value",
    [-0.1, 1.1, np.nan],
)
def test_invalid_probability(value):
    with pytest.raises(ValueError):
        probability_logits([value])


def test_identity_calibration():
    original = np.array([0.1, 0.5, 0.9])

    result = apply_calibration(
        original, 1.0, 0.0
    )

    assert np.allclose(result, original)


def test_calibration_range():
    result = apply_calibration(
        [0.0, 0.5, 1.0],
        3.0,
        1.0,
    )

    assert np.all(result >= 0)
    assert np.all(result <= 1)


def test_calibration_order():
    result = apply_calibration(
        [0.1, 0.5, 0.9],
        2.0,
        0.5,
    )

    assert np.all(np.diff(result) > 0)


def test_invalid_model_name():
    with pytest.raises(ValueError):
        URLRuntime("invalid")


def test_threshold_perfect_separation():
    threshold = select_threshold(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert 0.2 < threshold <= 0.8


def test_threshold_false_positive_constraint():
    labels = np.array([0, 0, 0, 1, 1])

    scores = np.array([
        0.1, 0.2, 0.7, 0.8, 0.9
    ])

    threshold = select_threshold(
        labels,
        scores,
        target_fpr=0.0,
    )

    predictions = scores >= threshold

    assert not predictions[labels == 0].any()


def test_perfect_evaluation_metrics():
    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        threshold=0.5,
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["false_negative_rate"] == 0.0
    assert metrics["true_negatives"] == 2
    assert metrics["true_positives"] == 2


def test_all_targets_pass():
    metrics = {
        "accuracy": 0.99,
        "precision": 0.99,
        "recall": 0.99,
        "f1": 0.99,
        "roc_auc": 0.99,
        "false_positive_rate": 0.005,
        "false_negative_rate": 0.01,
    }

    results = check_targets(metrics)

    assert all(
        item["passed"]
        for item in results.values()
    )


def test_performance_target_failure():
    metrics = {
        "accuracy": 0.90,
        "precision": 0.95,
        "recall": 0.80,
        "f1": 0.87,
        "roc_auc": 0.95,
        "false_positive_rate": 0.05,
        "false_negative_rate": 0.20,
    }

    results = check_targets(metrics)

    assert not results["accuracy"]["passed"]
    assert not results["recall"]["passed"]
    assert not results["false_positive_rate"]["passed"]
    assert not results["false_negative_rate"]["passed"]
