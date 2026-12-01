import ipaddress
from urllib.parse import urlsplit

import dns.resolver
import idna
import tldextract


extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    cache_dir=None,
    include_psl_private_domains=True,
)


def normalize_domain(value):
    value = value.strip()

    if not value or len(value) > 4096:
        raise ValueError("Invalid domain input.")

    if "://" not in value:
        value = "https://" + value

    parsed = urlsplit(value)

    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Unsupported URL scheme.")

    if not parsed.hostname:
        raise ValueError("Missing hostname.")

    host = parsed.hostname.rstrip(".").lower()

    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError(
            "Domain verification requires a hostname."
        )

    try:
        host = idna.encode(
            host,
            uts46=True,
            std3_rules=True,
        ).decode("ascii")
    except idna.IDNAError:
        raise ValueError("Invalid internationalized domain.")

    result = extractor(host)

    if not result.domain or not result.suffix:
        raise ValueError(
            "Recognized public domain suffix required."
        )

    registered = f"{result.domain}.{result.suffix}"

    return host, registered


def dns_status(domain, record_type):
    try:
        answer = dns.resolver.resolve(
            domain,
            record_type,
            lifetime=2.0,
            search=False,
        )

        if record_type == "MX":
            if not any(
                str(record.exchange) != "."
                for record in answer
            ):
                return "null_mx"

        return "present" if len(answer) else "absent"

    except dns.resolver.NXDOMAIN:
        return "nonexistent"

    except dns.resolver.NoAnswer:
        return "absent"

    except dns.exception.DNSException:
        return "unavailable"


def verify_domain(
    value,
    expected_domain=None,
    lookup_dns=False,
):
    host, registered = normalize_domain(value)

    matches = None
    expected = None

    if expected_domain:
        expected, expected_registered = normalize_domain(
            expected_domain
        )

        matches = (
            registered == expected_registered
            and (
                host == expected
                or host.endswith("." + expected)
            )
        )

    records = {}

    if lookup_dns:
        records = {
            "A": dns_status(host, "A"),
            "AAAA": dns_status(host, "AAAA"),
            "MX": dns_status(registered, "MX"),
        }

    return {
        "hostname": host,
        "registered_domain": registered,
        "expected_domain": expected,
        "matches_expected_domain": matches,
        "internationalized_domain": any(
            label.startswith("xn--")
            for label in host.split(".")
        ),
        "dns_records": records,
        "notice": (
            "Domain matching and DNS records do not "
            "prove company ownership or website safety."
        ),
    }
