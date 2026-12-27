"""Common search interfaces, result types, and URL safety/deduplication helpers."""

from __future__ import annotations

import ipaddress
import socket
from abc import ABC, abstractmethod
from dataclasses import dataclass
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

ALLOWED_SCHEMES = {"http", "https"}
TRACKING_QUERY_PARAMS = {
    "fbclid",
    "gclid",
    "mc_cid",
    "mc_eid",
    "ref",
    "utm_campaign",
    "utm_content",
    "utm_medium",
    "utm_source",
    "utm_term",
}


class SearchError(Exception):
    """Raised when a web search backend fails or receives invalid input."""


@dataclass(frozen=True)
class SearchResult:
    """Single verified search result returned by a search provider."""

    title: str
    url: str
    snippet: str = ""
    publisher: str | None = None


def derive_publisher(url: str, domain: str | None = None) -> str | None:
    """Return publisher domain from metadata or URL without guessing brand names."""
    if isinstance(domain, str) and domain.strip():
        return domain.strip().lower()
    try:
        hostname = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return None
    if hostname.startswith("www."):
        hostname = hostname[4:]
    return hostname or None


def validate_url(url: str) -> str | None:
    """Return a cleaned http/https URL without fragments, or None if invalid."""
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return None

    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return None
    if not parts.hostname:
        return None
    # Reject URLs containing embedded userinfo credentials.
    if parts.username or parts.password:
        return None

    # Validate explicit port numbers cleanly.
    try:
        _ = parts.port
    except ValueError:
        return None

    return urlunsplit((scheme, parts.netloc, parts.path or "/", parts.query, ""))


def canonical_url(url: str) -> str | None:
    """Return a normalized key for URL deduplication, or None if invalid."""
    valid = validate_url(url)
    if valid is None:
        return None
    parts = urlsplit(valid)
    hostname = (parts.hostname or "").lower()
    if hostname.startswith("www."):
        hostname = hostname[4:]

    port = parts.port
    default_port = 80 if parts.scheme == "http" else 443
    netloc = hostname if port in (None, default_port) else f"{hostname}:{port}"

    path = parts.path.rstrip("/") or "/"
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_query.sort()
    query = urlencode(filtered_query)

    return urlunsplit((parts.scheme, netloc, path, query, ""))


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def is_safe_public_url(url: str, *, check_dns: bool = True) -> tuple[bool, str | None]:
    """Check that a URL is valid http/https and does not point to a local/private host."""
    valid = validate_url(url)
    if valid is None:
        return False, "Invalid or unsupported URL (only public http/https URLs are allowed)."

    hostname = (urlsplit(valid).hostname or "").lower()
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        return False, f"Blocked non-public hostname: {hostname!r}."

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_non_public_ip(ip_obj):
            return False, f"Blocked non-public IP address: {hostname!r}."
        return True, None

    if not check_dns:
        return True, None

    try:
        infos = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except OSError:
        # Let the HTTP client report the actual network/DNS error during fetch.
        return True, None

    for info in infos:
        addr = info[4][0]
        try:
            resolved_ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if _is_non_public_ip(resolved_ip):
            return False, f"Blocked hostname {hostname!r} resolving to non-public address {addr}."

    return True, None


def deduplicate_results(
    results: list[SearchResult],
    *,
    max_results: int | None = None,
) -> list[SearchResult]:
    """Deduplicate search results by canonical URL while preserving order."""
    seen: set[str] = set()
    unique: list[SearchResult] = []
    for item in results:
        key = canonical_url(item.url)
        if key is None or key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if max_results is not None and len(unique) >= max_results:
            break
    return unique


class BaseSearchProvider(ABC):
    """Abstract interface for provider-independent web search backends."""

    name: str = "base"

    @abstractmethod
    def search(self, query: str, *, max_results: int = 8) -> list[SearchResult]:
        """Search the web for query and return validated, deduplicated SearchResults."""
