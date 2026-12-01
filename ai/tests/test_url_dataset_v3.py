import pandas as pd

from ai.preprocessing.prepare_phreshphish import (
    exclude_overlap,
    summarize,
    audit_features,
)


def sample_data():
    return pd.DataFrame({
        "text": [
            "https://example.com",
            "https://example.org/account",
            "http://example.net",
        ],

        "group": [
            "example.com",
            "example.org",
            "example.net",
        ],

        "content_id": [
            "a",
            "b",
            "c",
        ],

        "label": [0, 1, 0],
    })


def test_exclude_domain_overlap():
    result = exclude_overlap(
        sample_data(),
        {"example.com"},
        set(),
    )

    assert len(result) == 2


def test_exclude_content_overlap():
    result = exclude_overlap(
        sample_data(),
        set(),
        {"b"},
    )

    assert len(result) == 2


def test_exclude_both_overlap_types():
    result = exclude_overlap(
        sample_data(),
        {"example.com"},
        {"b"},
    )

    assert len(result) == 1


def test_preserve_nonoverlapping_records():
    result = exclude_overlap(
        sample_data(),
        set(),
        set(),
    )

    assert len(result) == 3


def test_summary_total():
    assert summarize(
        sample_data()
    )["records"] == 3


def test_summary_legitimate():
    assert summarize(
        sample_data()
    )["legitimate"] == 2


def test_summary_phishing():
    assert summarize(
        sample_data()
    )["phishing"] == 1


def test_summary_domains():
    assert summarize(
        sample_data()
    )["unique_domains"] == 3


def test_audit_https():
    report = audit_features(
        sample_data()
    )

    assert report[
        "legitimate"
    ]["https_percentage"] == 50


def test_audit_path_detection():
    report = audit_features(
        sample_data()
    )

    assert report[
        "phishing"
    ]["with_path_or_query_percentage"] == 100
