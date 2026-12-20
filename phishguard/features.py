"""Offline URL lexical features. Never fetch, resolve, or visit a supplied URL."""
from urllib.parse import urlsplit
import ipaddress
import re
from collections import Counter
from math import log2
import numpy as np

# Fixed before fitting. These flags describe the suffix, never the full site.
SUFFIXES = ("com", "org", "net", "edu", "gov", "io", "co", "de", "uk", "ru", "br", "fr", "jp", "in", "it", "info", "xyz", "online", "top", "site")
FEATURE_DESCRIPTIONS = {
    "host_length": "Normalized hostname length",
    "host_dots": "Number of hostname separators",
    "host_hyphens": "Hyphen count",
    "host_digit_ratio": "Proportion of digits",
    "ip_host": "One for an IP address literal",
    "longest_label": "Length of the longest dot-separated component",
    "shortest_label": "Length of the shortest component",
    "suffix_length": "Length of the final component",
    "max_digit_run": "Longest contiguous run of digits",
    "unique_ratio": "Distinct characters divided by hostname length",
    "entropy": "Character entropy in bits",
    "vowel_ratio": "Fraction of ASCII vowels",
    "repeat_run": "Longest run of the same character",
    "transitions": "Number of adjacent letter-to-digit or digit-to-letter changes",
    "subdomain_length": "Characters preceding the last two components, including separators",
    "max_alpha_run": "Longest contiguous run of ASCII letters",
}
FEATURE_DESCRIPTIONS.update({
    "stem_length": "Length of the component immediately before the last dot",
    "stem_digits": "Digits in that component",
    "stem_hyphens": "Hyphens in that component",
    "consonant_run": "Longest ASCII consonant run",
    "has_account_term": "Contains an account or authentication term",
    "has_service_term": "Contains a payment or support term",
    "has_punycode": "At least one component starts with xn--",
    "multi_part_suffix": "Short organizational label before a two-letter suffix",
})
FEATURE_DESCRIPTIONS.update({f"suffix_{suffix}": f"Final component equals {suffix}" for suffix in SUFFIXES})
FEATURES = list(FEATURE_DESCRIPTIONS)


def parse_url(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Enter a nonempty HTTP or HTTPS URL.")
    value = value.strip()
    if len(value) > 100000 or any(ord(c) < 32 for c in value):
        raise ValueError("URL contains unsupported control characters or is too long.")
    p = urlsplit(value)
    host = (p.hostname or "").lower().rstrip(".")
    if p.scheme.lower() not in ("http", "https") or not host:
        raise ValueError("Include http:// or https:// and a hostname.")
    if any(c.isspace() for c in host):
        raise ValueError("The hostname cannot contain spaces.")
    # Accessing port also checks malformed ports.
    _ = p.port
    return value, p, host

def group_host(value):
    _, _, host = parse_url(value)
    return host.removeprefix("www.") or host

def extract_features(value, *, allow_missing=False):
    try:
        host = group_host(value)
    except (ValueError, TypeError, UnicodeError):
        if allow_missing:
            return {name: np.nan for name in FEATURES}
        raise

    # The source contains no legitimate training URLs with paths.
    # Use hostname measurements consistently for both fitting and serving.
    try:
        ipaddress.ip_address(host)
        ip = 1
    except ValueError:
        ip = 0
    labels = host.split(".")
    stem = labels[-2] if len(labels) > 1 else host
    length = len(host)
    frequencies = [count / length for count in Counter(host).values()]
    transitions = sum(
        (a.isalpha() and b.isdigit()) or (a.isdigit() and b.isalpha())
        for a, b in zip(host, host[1:])
    )
    features = dict(
        host_length=length,
        host_dots=host.count("."),
        host_hyphens=host.count("-"),
        host_digit_ratio=sum(c.isdigit() for c in host) / length,
        ip_host=ip,
        longest_label=max(map(len, labels)),
        shortest_label=min(map(len, labels)),
        suffix_length=len(labels[-1]),
        max_digit_run=max(map(len, re.findall(r"[0-9]+", host)), default=0),
        unique_ratio=len(frequencies) / length,
        entropy=-sum(p * log2(p) for p in frequencies),
        vowel_ratio=sum(c in "aeiou" for c in host) / length,
        repeat_run=max(len(m.group()) for m in re.finditer(r"(.)\1*", host)),
        transitions=transitions,
        subdomain_length=sum(len(label) + 1 for label in labels[:-2]),
        max_alpha_run=max(map(len, re.findall(r"[a-z]+", host)), default=0),
        stem_length=len(stem),
        stem_digits=sum(c.isdigit() for c in stem),
        stem_hyphens=stem.count("-"),
        consonant_run=max(map(len, re.findall(r"[b-df-hj-np-tv-z]+", host)), default=0),
        has_account_term=int(any(t in host for t in ("login", "signin", "verify", "account", "password", "secure", "auth"))),
        has_service_term=int(any(t in host for t in ("payment", "billing", "support", "wallet", "update", "confirm"))),
        has_punycode=int(any(label.startswith("xn--") for label in labels)),
        multi_part_suffix=int(len(labels) >= 3 and len(labels[-1]) == 2 and stem in {"co", "com", "org", "net", "gov", "ac", "edu"}),
    )
    features.update({f"suffix_{suffix}": int(labels[-1] == suffix) for suffix in SUFFIXES})
    return features
