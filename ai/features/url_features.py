import ipaddress
import math
import re
from collections import Counter
from urllib.parse import urlsplit

import pandas as pd
import tldextract


MAX_URL_LENGTH = 4096

DOMAIN_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    fallback_to_snapshot=True,
    include_psl_private_domains=True,
)

SUSPICIOUS_WORDS = (
    "login",
    "verify",
    "secure",
    "account",
    "update",
    "password",
    "confirm",
    "signin",
    "wallet",
    "payment",
    "recover",
    "urgent",
    "support",
    "authenticate",
    "billing",
    "suspended",
)


def prepare_url(value):
    """Prepare URL text without making network requests."""

    if value is None:
        return ""

    return str(value).strip()[:MAX_URL_LENGTH]


def character_entropy(text):
    """Calculate Shannon character entropy."""

    if not text:
        return 0.0

    counts = Counter(text)
    length = len(text)

    return -sum(
        (count / length)
        * math.log2(count / length)
        for count in counts.values()
    )


def is_ip_address(host):
    try:
        ipaddress.ip_address(host)
        return 1
    except ValueError:
        return 0


def parse_url(text):
    candidate = text

    if not re.match(
        r"^[a-zA-Z][a-zA-Z0-9+.-]*://",
        candidate,
    ):
        candidate = "https://" + candidate

    return urlsplit(candidate)


def extract_url_features(value):
    text = prepare_url(value)
    lower = text.lower()

    length = max(len(text), 1)

    host = ""
    path = ""
    query = ""
    scheme = ""
    subdomain_count = 0
    embedded_credentials = 0
    unusual_port = 0
    parse_error = 0

    try:
        parsed = parse_url(text)

        host = parsed.hostname or ""
        path = parsed.path
        query = parsed.query
        scheme = parsed.scheme.lower()

        if not host or scheme not in {
            "http", "https"
        }:
            parse_error = 1

        embedded_credentials = int(
            parsed.username is not None
            or parsed.password is not None
        )

        port = parsed.port

        unusual_port = int(
            port is not None
            and port not in {80, 443}
        )

        if host and not is_ip_address(host):
            extracted = DOMAIN_EXTRACTOR(host)

            if extracted.subdomain:
                subdomain_count = len(
                    extracted.subdomain.split(".")
                )

    except (ValueError, UnicodeError):
        parse_error = 1

    digits = sum(
        char.isdigit() for char in text
    )

    letters = sum(
        char.isalpha() for char in text
    )

    special = sum(
        not char.isalnum() for char in text
    )

    query_fields = [
        field for field in query.split("&")
        if field
    ]

    features = {
        "url_length": len(text),
        "hostname_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "subdomain_count": subdomain_count,

        "dot_count": text.count("."),
        "hyphen_count": text.count("-"),
        "underscore_count": text.count("_"),
        "slash_count": text.count("/"),
        "question_mark_count": text.count("?"),
        "equals_count": text.count("="),
        "ampersand_count": text.count("&"),
        "at_count": text.count("@"),

        "digit_count": digits,
        "letter_count": letters,
        "special_count": special,

        "digit_ratio": digits / length,
        "letter_ratio": letters / length,
        "special_ratio": special / length,

        "uses_https": int(
            lower.startswith("https://")
        ),

        "uses_http": int(
            lower.startswith("http://")
        ),

        "hostname_is_ip": is_ip_address(host),

        "has_punycode": int(
            "xn--" in host.lower()
        ),

        "has_unicode": int(
            any(ord(char) > 127 for char in text)
        ),

        "has_embedded_credentials": (
            embedded_credentials
        ),

        "has_unusual_port": unusual_port,

        "encoded_character_count": len(
            re.findall(
                r"%[0-9a-fA-F]{2}", text
            )
        ),

        "path_depth": len([
            part for part in path.split("/")
            if part
        ]),

        "query_parameter_count": len(query_fields),

        "has_fragment": int("#" in text),

        "character_entropy": character_entropy(
            text
        ),

        "hostname_entropy": character_entropy(
            host
        ),

        "suspicious_word_count": sum(
            word in lower
            for word in SUSPICIOUS_WORDS
        ),

        "parse_error": parse_error,
    }

    return features


def extract_feature_table(urls):
    """Convert a collection of URLs into numeric features."""

    return pd.DataFrame.from_records(
        extract_url_features(url)
        for url in urls
    )
