import re
from urllib.parse import urlparse

SUSPICIOUS_WORDS = [
    "login", "signin", "verify", "secure", "account", "update",
    "confirm", "bank", "password", "credential", "billing",
    "invoice", "bonus", "free", "webscr"
]

BRAND_WORDS = [
    "paypal", "google", "amazon", "facebook", "netflix",
    "microsoft", "apple", "instagram", "whatsapp"
]


def extract_features(url: str) -> dict:
    url = str(url).strip()
    parsed = urlparse(url if "://" in url else "http://" + url)
    domain = parsed.netloc.lower()
    path = parsed.path.lower()
    full_url = (domain + path).lower()

    digits = sum(char.isdigit() for char in url)
    letters = sum(char.isalpha() for char in url)
    special_chars = sum(not char.isalnum() for char in url)

    features = {
        "url_length": len(url),
        "domain_length": len(domain),
        "num_dots": url.count("."),
        "num_hyphens": url.count("-"),
        "num_slashes": url.count("/"),
        "num_digits": digits,
        "num_letters": letters,
        "num_special_chars": special_chars,
        "has_at_symbol": int("@" in url),
        "has_ip_address": int(bool(re.match(r"^(?:\d{1,3}\.){3}\d{1,3}$", domain))),
        "has_https": int(url.lower().startswith("https://")),
        "num_subdomains": max(domain.count(".") - 1, 0),
        "has_suspicious_word": int(any(word in full_url for word in SUSPICIOUS_WORDS)),
        "has_brand_word": int(any(word in full_url for word in BRAND_WORDS)),
        "has_suspicious_tld": int(domain.endswith((
            ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".buzz"
        ))),
        "digit_ratio": digits / len(url) if len(url) else 0,
        "special_char_ratio": special_chars / len(url) if len(url) else 0
    }

    return features


def get_feature_names():
    return list(extract_features("https://example.com").keys())