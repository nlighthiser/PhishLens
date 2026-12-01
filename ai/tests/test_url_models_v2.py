import numpy as np
import pandas as pd

from ai.training.train_url_models_v2 import (
    evaluate_probabilities,
    subgroup_metrics,
    numeric_baseline,
    character_baseline,
)


def test_perfect_predictions():
    metrics = evaluate_probabilities(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert metrics["accuracy"] == 1
    assert metrics["precision"] == 1
    assert metrics["recall"] == 1


def test_false_positive():
    metrics = evaluate_probabilities(
        [0, 0, 1, 1],
        [0.9, 0.1, 0.8, 0.9],
    )

    assert metrics["false_positives"] == 1


def test_false_negative():
    metrics = evaluate_probabilities(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.1, 0.9],
    )

    assert metrics["false_negatives"] == 1


def test_custom_threshold():
    metrics = evaluate_probabilities(
        [0, 1],
        [0.1, 0.4],
        threshold=0.3,
    )

    assert metrics["accuracy"] == 1


def test_brier_score():
    metrics = evaluate_probabilities(
        [0, 1],
        [0.0, 1.0],
    )

    assert metrics["brier_score"] == 0


def test_numeric_pipeline():
    model = numeric_baseline()

    assert "scaler" in model.named_steps
    assert "classifier" in model.named_steps


def test_character_pipeline():
    model = character_baseline()

    assert "tfidf" in model.named_steps
    assert "classifier" in model.named_steps


def test_character_features():
    model = character_baseline()

    vectorizer = model.named_steps["tfidf"]

    assert vectorizer.analyzer == "char"
    assert vectorizer.ngram_range == (3, 4)
    assert vectorizer.max_features == 60000


def example_features():
    return pd.DataFrame({
        "path_depth": [0, 2, 0, 3],
        "query_length": [0, 0, 0, 10],
        "uses_https": [1, 1, 1, 0],
    })


def test_subgroup_counts():
    report = subgroup_metrics(
        [0, 0, 1, 1],
        [0.1, 0.9, 0.8, 0.9],
        example_features(),
    )

    assert report[
        "legitimate_path_or_query"
    ]["records"] == 1


def test_subgroup_errors():
    report = subgroup_metrics(
        [0, 0, 1, 1],
        [0.1, 0.9, 0.8, 0.9],
        example_features(),
    )

    assert report[
        "legitimate_path_or_query"
    ]["errors"] == 1


def test_empty_subgroup():
    report = subgroup_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        example_features(),
    )

    assert report[
        "legitimate_non_https"
    ]["error_rate"] is None


def test_small_sample_warning():
    report = subgroup_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
        example_features(),
    )

    assert report[
        "phishing_https"
    ]["small_sample_warning"]


def test_ensemble_probability_range():
    first = np.array([0.1, 0.9])
    second = np.array([0.3, 0.7])

    combined = (
        0.5 * first + 0.5 * second
    )

    assert np.all(combined >= 0)
    assert np.all(combined <= 1)
    assert np.allclose(
        combined, [0.2, 0.8]
    )
