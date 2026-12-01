import pandas as pd
import pytest

from ai.preprocessing.split_datasets import (
    message_template,
    template_hash,
    prepare_groups,
    best_group_split,
    validate_splits,
)


def sample_dataset():
    return pd.DataFrame({
        "text": [f"Message {i}" for i in range(60)],
        "label": [i % 2 for i in range(60)],
        "content_id": [
            f"content_{i}" for i in range(60)
        ],
        "split_group": [
            f"group_{i // 2}" for i in range(60)
        ],
    })


def test_template_case():
    assert message_template(
        "HELLO WORLD"
    ) == message_template("hello world")


def test_template_urls():
    assert message_template(
        "Visit https://example.com"
    ) == message_template(
        "Visit https://example.org"
    )


def test_template_email_addresses():
    assert message_template(
        "Contact user@example.com"
    ) == message_template(
        "Contact person@example.org"
    )


def test_template_numbers():
    assert message_template(
        "Your code is 1234"
    ) == message_template(
        "Your code is 5678"
    )


def test_template_hash_consistency():
    assert template_hash(
        "Hello"
    ) == template_hash("HELLO")


def test_template_hash_difference():
    assert template_hash(
        "Hello"
    ) != template_hash("Goodbye")


def test_url_grouping():
    df = pd.DataFrame({
        "text": [
            "https://a.example.com",
            "https://b.example.com",
        ],
        "group": [
            "example.com",
            "example.com",
        ],
    })

    result = prepare_groups(df, "urls")

    assert result["split_group"].nunique() == 1


def test_message_grouping():
    df = pd.DataFrame({
        "text": [
            "Your code is 1234",
            "Your code is 5678",
        ],
    })

    result = prepare_groups(df, "sms")

    assert result["split_group"].nunique() == 1


def test_group_split():
    df = sample_dataset()

    train, test = best_group_split(
        df,
        test_size=0.2,
        seed=42,
    )

    assert not (
        set(train["split_group"])
        & set(test["split_group"])
    )


def test_record_preservation():
    df = sample_dataset()

    train, test = best_group_split(
        df,
        test_size=0.2,
        seed=42,
    )

    assert len(train) + len(test) == len(df)


def test_both_classes_present():
    df = sample_dataset()

    train, test = best_group_split(
        df,
        test_size=0.2,
        seed=42,
    )

    assert set(train["label"]) == {0, 1}
    assert set(test["label"]) == {0, 1}


def test_reproducible_split():
    df = sample_dataset()

    first, _ = best_group_split(df, 0.2, 42)
    second, _ = best_group_split(df, 0.2, 42)

    assert first.index.equals(second.index)


def test_valid_partitions():
    df = sample_dataset()

    train = df.iloc[:40]
    validation = df.iloc[40:50]
    test = df.iloc[50:]

    assert validate_splits(
        train,
        validation,
        test,
        df,
    )


def test_group_leakage_detection():
    df = sample_dataset()

    train = df.iloc[:41]
    validation = df.iloc[41:50]
    test = df.iloc[50:]

    with pytest.raises(ValueError):
        validate_splits(
            train,
            validation,
            test,
            df,
        )


def test_content_leakage_detection():
    df = sample_dataset()

    train = df.iloc[:40].copy()
    validation = df.iloc[40:50].copy()
    test = df.iloc[50:].copy()

    validation.loc[
        validation.index[0],
        "content_id",
    ] = train.iloc[0]["content_id"]

    with pytest.raises(
        ValueError,
        match="Duplicate content leakage",
    ):
        validate_splits(
            train,
            validation,
            test,
            df,
        )
