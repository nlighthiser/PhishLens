import math

from ai.features.url_features import (
    prepare_url,
    character_entropy,
    extract_url_features,
    extract_feature_table,
)


def test_feature_count():
    features = extract_url_features(
        "https://example.com"
    )

    assert len(features) == 34


def test_url_length():
    url = "https://example.com"

    assert extract_url_features(
        url
    )["url_length"] == len(url)


def test_https_detection():
    assert extract_url_features(
        "https://example.com"
    )["uses_https"] == 1


def test_http_detection():
    assert extract_url_features(
        "http://example.com"
    )["uses_http"] == 1


def test_ip_address_detection():
    assert extract_url_features(
        "http://192.0.2.10"
    )["hostname_is_ip"] == 1


def test_subdomain_count():
    assert extract_url_features(
        "https://a.b.example.com"
    )["subdomain_count"] == 2


def test_suspicious_words():
    features = extract_url_features(
        "https://example.com/login/verify"
    )

    assert features["suspicious_word_count"] == 2


def test_percent_encoding():
    assert extract_url_features(
        "https://example.com/%20"
    )["encoded_character_count"] == 1


def test_embedded_credentials():
    assert extract_url_features(
        "https://user@example.com"
    )["has_embedded_credentials"] == 1


def test_unusual_port():
    assert extract_url_features(
        "https://example.com:8080"
    )["has_unusual_port"] == 1


def test_punycode():
    assert extract_url_features(
        "https://xn--bcher-kva.example"
    )["has_punycode"] == 1


def test_unicode():
    assert extract_url_features(
        "https://example.com/café"
    )["has_unicode"] == 1


def test_path_depth():
    assert extract_url_features(
        "https://example.com/a/b/c"
    )["path_depth"] == 3


def test_query_parameters():
    assert extract_url_features(
        "https://example.com?a=1&b=2"
    )["query_parameter_count"] == 2


def test_empty_input():
    assert extract_url_features(
        ""
    )["parse_error"] == 1


def test_invalid_port():
    assert extract_url_features(
        "https://example.com:99999"
    )["parse_error"] == 1


def test_entropy():
    assert character_entropy("aaaa") == 0
    assert character_entropy("abcd") == 2


def test_maximum_input_length():
    assert len(prepare_url("a" * 5000)) == 4096


def test_features_are_finite():
    features = extract_url_features(
        "https://example.com"
    )

    assert all(
        math.isfinite(value)
        for value in features.values()
    )


def test_feature_table():
    table = extract_feature_table([
        "https://example.com",
        "http://example.org/login",
    ])

    assert table.shape == (2, 34)
