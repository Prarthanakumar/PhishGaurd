from dataclasses import asdict, dataclass
from ipaddress import ip_address
from urllib.parse import parse_qsl, urlsplit


SHORTENER_DOMAINS = {
    "bit.ly",
    "buff.ly",
    "cutt.ly",
    "goo.gl",
    "is.gd",
    "ow.ly",
    "t.co",
    "tinyurl.com",
}
RISKY_TLDS = {"click", "country", "gq", "loan", "men", "review", "tk", "top", "work", "xyz"}
SENSITIVE_TERMS = {
    "account", "bank", "confirm", "login", "password", "payment", "signin", "verify", "wallet"
}
REDIRECT_KEYS = {"continue", "next", "redirect", "return", "url"}


@dataclass
class URLAssessment:
    normalized_url: str
    score: int
    verdict: str
    risk_level: str
    signals: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


def analyze_url(value: str) -> URLAssessment:
    """Estimate URL risk from its text without opening it or querying external services."""
    raw_url = value.strip()
    if not raw_url:
        raise ValueError("Enter a URL to check.")

    candidate = raw_url if "://" in raw_url else f"https://{raw_url}"
    try:
        parsed = urlsplit(candidate)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ValueError("That URL is not formatted correctly.") from error

    if parsed.scheme.lower() not in {"http", "https"} or not hostname:
        raise ValueError("Enter a complete web address, such as example.com or https://example.com.")
    if any(character.isspace() for character in hostname):
        raise ValueError("The website address cannot contain spaces.")

    hostname = hostname.lower().rstrip(".")
    host_labels = hostname.split(".")
    score = 0
    signals: list[str] = []

    def flag(points: int, message: str) -> None:
        nonlocal score
        score += points
        signals.append(message)

    try:
        ip_address(hostname)
    except ValueError:
        is_ip_address = False
    else:
        is_ip_address = True
        flag(30, "The website address uses a raw IP address instead of a domain name.")

    if parsed.username is not None or parsed.password is not None:
        flag(30, "The address contains user information before the website name.")

    if any(label.startswith("xn--") for label in host_labels):
        flag(20, "The domain uses encoded international characters that can resemble other letters.")

    if not is_ip_address and len(host_labels) >= 5:
        flag(10, "The domain has several subdomain levels.")

    if len(hostname) > 50:
        flag(12, "The domain name is unusually long.")
    elif len(hostname) > 30:
        flag(6, "The domain name is longer than usual.")

    hyphen_count = hostname.count("-")
    if hyphen_count >= 4:
        flag(10, "The domain contains many hyphens.")
    elif hyphen_count >= 2:
        flag(5, "The domain contains multiple hyphens.")

    if not is_ip_address and host_labels[-1] in RISKY_TLDS:
        flag(10, f"The domain uses the .{host_labels[-1]} top-level domain, which is often abused.")

    if any(hostname == domain or hostname.endswith(f".{domain}") for domain in SHORTENER_DOMAINS):
        flag(15, "This is a URL-shortening service, so the destination is hidden.")

    full_text = f"{hostname}{parsed.path} {parsed.query}".lower()
    matching_terms = sorted(term for term in SENSITIVE_TERMS if term in full_text)
    if len(matching_terms) >= 2:
        flag(12, "The address combines several sign-in or account-related terms.")
    elif matching_terms:
        flag(5, "The address contains an account or payment-related term.")

    query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
    if len(query_pairs) > 6:
        flag(5, "The address has an unusually large number of query parameters.")
    if any(key.lower() in REDIRECT_KEYS for key, _ in query_pairs):
        flag(8, "A query parameter may redirect you to another address.")

    if len(raw_url) > 200:
        flag(12, "The full address is unusually long.")
    elif len(raw_url) > 100:
        flag(6, "The full address is longer than usual.")

    if raw_url.count("%") >= 5:
        flag(5, "The address contains many encoded characters.")
    if port is not None and port not in {80, 443}:
        flag(6, "The website uses a non-standard port.")
    if parsed.scheme.lower() == "http":
        flag(2, "The connection does not use HTTPS.")

    score = min(score, 100)
    if score >= 35:
        verdict, risk_level = "Likely phishing", "High"
    elif score >= 15:
        verdict, risk_level = "Suspicious", "Medium"
    else:
        verdict, risk_level = "No obvious phishing signs", "Low"

    return URLAssessment(
        normalized_url=parsed.geturl(),
        score=score,
        verdict=verdict,
        risk_level=risk_level,
        signals=signals,
    )