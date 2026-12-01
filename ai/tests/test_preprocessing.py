import pandas as pd

from ai.preprocessing.clean_datasets import (
    clean_text,
    normalize_text,
    content_hash,
    registered_domain,
    remove_duplicates,
)


def test_clean_text():
    assert clean_text("  hello  ") == "hello"


def test_missing_text():
    assert clean_text(None) == ""


def test_normalize_case():
    assert normalize_text("HELLO") == "hello"


def test_normalize_whitespace():
    assert normalize_text(
        "hello   world"
    ) == "hello world"


def test_normalize_unicode():
    assert normalize_text(
        "ＨＥＬＬＯ"
    ) == "hello"


def test_hash_consistency():
    assert content_hash(
        "hello"
    ) == content_hash("hello")


def test_hash_difference():
    assert content_hash(
        "hello"
    ) != content_hash("world")


def test_registered_domain():
    assert registered_domain(
        "https://login.example.com/account"
    ) == "example.com"


def test_registered_domain_subdomains():
    assert registered_domain(
        "https://a.b.example.com"
    ) == "example.com"


def test_registered_domain_uk():
    assert registered_domain(
        "https://login.example.co.uk"
    ) == "example.co.uk"


def test_invalid_url():
    assert registered_domain("") == ""


def test_duplicate_removal():
    df = pd.DataFrame({
        "content_id": ["a", "a", "b"],
        "label": [0, 0, 1],
    })

    result = remove_duplicates(df)

    assert len(result) == 2


def test_conflicting_labels():
    df = pd.DataFrame({
        "content_id": ["a", "a", "b"],
        "label": [0, 1, 1],
    })

    result = remove_duplicates(df)

    assert len(result) == 1
    assert result.iloc[0]["content_id"] == "b"
