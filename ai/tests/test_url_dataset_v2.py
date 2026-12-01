import pandas as pd
import pytest

from ai.preprocessing.clean_legitphish import (
    normalize_column,
    convert_labels,
)

from ai.preprocessing.merge_url_datasets import (
    check_overlap,
    summarize,
)


def make_dataset(groups, ids, labels):
    return pd.DataFrame({
        "split_group": groups,
        "content_id": ids,
        "label": labels,
        "source": ["example"] * len(labels),
    })


def test_column_normalization():
    assert normalize_column(
        "Class Label"
    ) == "classlabel"


def test_column_case():
    assert normalize_column("URL") == "url"


def test_legitimate_label_conversion():
    labels = pd.Series([1])

    assert convert_labels(labels).iloc[0] == 0


def test_phishing_label_conversion():
    labels = pd.Series([0])

    assert convert_labels(labels).iloc[0] == 1


def test_invalid_label_conversion():
    labels = pd.Series([2, "invalid", None])

    assert convert_labels(labels).isna().all()


def test_string_label_conversion():
    labels = pd.Series(["0", "1"])

    assert convert_labels(labels).tolist() == [1, 0]


def test_separate_partitions():
    first = make_dataset(
        ["a.example"], ["a"], [0]
    )

    second = make_dataset(
        ["b.example"], ["b"], [1]
    )

    check_overlap(first, second)


def test_domain_overlap_detection():
    first = make_dataset(
        ["a.example"], ["a"], [0]
    )

    second = make_dataset(
        ["a.example"], ["b"], [1]
    )

    with pytest.raises(ValueError):
        check_overlap(first, second)


def test_content_overlap_detection():
    first = make_dataset(
        ["a.example"], ["same"], [0]
    )

    second = make_dataset(
        ["b.example"], ["same"], [1]
    )

    with pytest.raises(ValueError):
        check_overlap(first, second)


def test_summary_record_count():
    df = make_dataset(
        ["a", "b", "c"],
        ["a", "b", "c"],
        [0, 0, 1],
    )

    assert summarize(df)["records"] == 3


def test_summary_class_counts():
    df = make_dataset(
        ["a", "b", "c"],
        ["a", "b", "c"],
        [0, 0, 1],
    )

    summary = summarize(df)

    assert summary["legitimate"] == 2
    assert summary["phishing"] == 1


def test_summary_domain_count():
    df = make_dataset(
        ["a", "a", "b"],
        ["a", "b", "c"],
        [0, 0, 1],
    )

    assert summarize(df)["unique_domains"] == 2


def test_summary_source_count():
    df = make_dataset(
        ["a", "b"],
        ["a", "b"],
        [0, 1],
    )

    assert summarize(df)["sources"] == {
        "example": 2
    }
