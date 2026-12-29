"""DuckDuckGo web search provider using the `ddgs` package."""

from __future__ import annotations

import logging
import os
import random
import time
from typing import Any, Callable
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

from research.search_provider import (
    BaseSearchProvider,
    SearchError,
    SearchResult,
    deduplicate_results,
    derive_publisher,
    validate_url,
)

DEFAULT_MAX_RESULTS = 8
MAX_ALLOWED_RESULTS = 25
DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_NO_RESULTS_RETRIES = 1
DEFAULT_RETRY_DELAY_SECONDS = 0.75
DEFAULT_MAX_RETRY_DELAY_SECONDS = 6.0

# In ddgs 9.16.1, 'yahoo' is enabled and returns direct absolute URLs (using
# Bing's index under the hood). 'bing' is disabled in ddgs 9.16.1 and is NOT
# present in ENGINES["text"].
DEFAULT_DDGS_BACKEND = "yahoo"
BACKEND_ENV_VAR = "RESEARCH_DDGS_BACKEND"
_META_BACKENDS = frozenset({"auto", "all"})


def get_supported_ddgs_backends() -> frozenset[str]:
    """Return the text search backend names enabled in the installed `ddgs` package."""
    try:
        from ddgs.engines import ENGINES
    except ImportError as exc:
        raise SearchError(
            "The 'ddgs' package is not installed. Install it with: pip install ddgs"
        ) from exc
    text_engines = ENGINES.get("text", {})
    return frozenset(name.lower() for name in text_engines.keys())


def resolve_ddgs_backend(backend: str | None = None) -> str:
    """Resolve and strictly validate the configured DDGS text search backend(s).

    Checks explicit `backend` first, then RESEARCH_DDGS_BACKEND, then
    DEFAULT_DDGS_BACKEND ('yahoo'). Unsupported or disabled backend names raise
    ValueError instead of silently falling back to an unrelated backend.
    """
    raw = backend if backend is not None else os.getenv(BACKEND_ENV_VAR)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        selected = DEFAULT_DDGS_BACKEND
    elif isinstance(raw, str):
        selected = raw.strip()
    else:
        raise ValueError(
            f"DDGS backend must be a comma-separated string, got {type(raw).__name__}."
        )

    parts = [item.strip().lower() for item in selected.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            f"Invalid {BACKEND_ENV_VAR}={selected!r}: empty backend name in comma-separated list."
        )

    # Deduplicate while preserving configured order.
    deduped = list(dict.fromkeys(parts))
    supported = get_supported_ddgs_backends()
    allowed = supported | _META_BACKENDS
    unsupported = [name for name in deduped if name not in allowed]
    if unsupported:
        supported_list = ", ".join(sorted(supported))
        raise ValueError(
            f"Unsupported or disabled DDGS backend(s): {', '.join(unsupported)}. "
            f"Supported text backends in installed ddgs: {supported_list} (or auto/all)."
        )

    return ",".join(deduped)

_NO_RESULTS_MESSAGES = {
    "no results found",
    "no results found.",
}
_PERMANENT_MESSAGES = (
    "query is mandatory",
    "invalid proxy",
    "invalid url",
    "unsupported scheme",
    "bad request",
    "unauthorized",
    "forbidden",
)
_RATE_LIMIT_TOKENS = (
    "ratelimit",
    "rate limit",
    "too many requests",
    "429",
)
_TRANSIENT_TOKENS = (
    "timeout",
    "timed out",
    "connect",
    "connection",
    "temporary",
    "temporarily unavailable",
    "network",
    "reset by peer",
    "eof",
    "502",
    "503",
    "504",
)


def _normalize_ddgs_url(raw_url: str, *, backend: str | None = None) -> str | None:
    """Validate an absolute DDGS result URL; safely reject unverified relative URLs.

    Why relative URLs are rejected:
    - `DDGS.text()` does not attach the originating engine name to each result dict.
    - Live testing against ddgs 9.16.1 showed that relative `/go/v1/...` paths are
      emitted by the `brave` backend and return HTTP 410 when resolved against
      `https://duckduckgo.com`.
    - Until a backend provides verified per-result origin metadata and a verified
      redirect origin, all relative paths (including `/go/v1/...` and `//...`) are
      rejected safely rather than guessed against an assumed host.
    """
    _ = backend  # Reserved for future per-result verified origin support.
    if not isinstance(raw_url, str):
        return None
    # Reject control characters (including CR/LF/tabs even at edges) and backslashes
    # to prevent parser/header/origin confusion.
    if "\\" in raw_url or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_url):
        return None
    cleaned = raw_url.strip()
    if not cleaned:
        return None

    # Reject protocol-relative ("//...") and all relative ("/...") paths when
    # the originating backend and redirect origin are not reliably verified.
    if cleaned.startswith("/"):
        return None

    # Delegate absolute http/https validation to the shared strict validator.
    parts = urlsplit(cleaned)
    if not parts.scheme:
        return None
    return validate_url(cleaned)


def parse_ddgs_results(
    raw_results: Any,
    *,
    max_results: int = DEFAULT_MAX_RESULTS,
    backend: str | None = None,
) -> list[SearchResult]:
    """Parse raw DDGS dictionary entries into validated, deduplicated SearchResults."""
    if not raw_results:
        return []

    parsed: list[SearchResult] = []
    for entry in raw_results:
        if not isinstance(entry, dict):
            continue

        raw_url = entry.get("href") or entry.get("url")
        cleaned_url = _normalize_ddgs_url(raw_url, backend=backend) if isinstance(raw_url, str) else None
        if cleaned_url is None:
            continue

        raw_title = entry.get("title")
        title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else "Untitled source"

        raw_snippet = entry.get("body") or entry.get("snippet") or ""
        snippet = " ".join(raw_snippet.split()) if isinstance(raw_snippet, str) else ""

        parsed.append(
            SearchResult(
                title=title,
                url=cleaned_url,
                snippet=snippet,
                publisher=derive_publisher(cleaned_url),
            )
        )

    return deduplicate_results(parsed, max_results=max_results)


def classify_search_error(exc: Exception) -> str:
    """Classify a DDGS exception as 'no_results', 'rate_limit', 'transient', or 'permanent'.

    In ddgs 9.16.1, `BaseSearchEngine.request()` returns None for every non-200 HTTP
    response (including 202/429/503), and `DDGS._search_sync()` raises
    `DDGSException("No results found.")` whenever `results` is empty and `err` is None
    (including when timed-out futures never completed). Because genuine empty results
    and silent upstream failures produce the same exception, it gets its own category.
    """
    class_name = type(exc).__name__.lower()
    message = str(exc).strip().lower()

    if message in _NO_RESULTS_MESSAGES:
        return "no_results"

    if any(token in message for token in _PERMANENT_MESSAGES):
        return "permanent"

    if "ratelimit" in class_name or any(token in message for token in _RATE_LIMIT_TOKENS):
        return "rate_limit"

    if "timeout" in class_name or any(token in class_name or token in message for token in _TRANSIENT_TOKENS):
        return "transient"

    return "permanent"


def _compute_backoff_delay(
    retry_index: int,
    base_delay: float,
    max_delay: float,
    *,
    rate_limit: bool = False,
) -> float:
    """Return bounded exponential backoff delay with jitter (0.0 when base_delay <= 0)."""
    if base_delay <= 0 or max_delay <= 0:
        return 0.0
    multiplier = 2.0 if rate_limit else 1.0
    raw_delay = min(max_delay, base_delay * multiplier * (2 ** retry_index))
    jitter = random.uniform(0.0, min(0.5, raw_delay * 0.25))
    return min(max_delay, raw_delay + jitter)


class DuckDuckGoSearchProvider(BaseSearchProvider):
    """Web search backend powered by `ddgs.DDGS`."""

    name = "duckduckgo"

    def __init__(
        self,
        *,
        backend: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        no_results_retries: int = DEFAULT_NO_RESULTS_RETRIES,
        retry_delay: float = DEFAULT_RETRY_DELAY_SECONDS,
        max_retry_delay: float = DEFAULT_MAX_RETRY_DELAY_SECONDS,
        client_factory: Callable[[float], Any] | None = None,
    ) -> None:
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("Search timeout must be a positive number.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer.")
        if (
            isinstance(no_results_retries, bool)
            or not isinstance(no_results_retries, int)
            or no_results_retries < 0
        ):
            raise ValueError("no_results_retries must be a non-negative integer.")

        self.backend = resolve_ddgs_backend(backend)
        self.timeout = float(timeout)
        self.max_retries = max_retries
        self.no_results_retries = no_results_retries
        self.retry_delay = max(0.0, float(retry_delay))
        self.max_retry_delay = max(self.retry_delay, float(max_retry_delay))
        self._client_factory = client_factory
        self.last_diagnostics: dict[str, Any] = {}

    def _create_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory(self.timeout)
        try:
            from ddgs import DDGS
        except ImportError as exc:
            raise SearchError(
                "The 'ddgs' package is not installed. Install it with: pip install ddgs"
            ) from exc
        return DDGS(timeout=int(max(1, round(self.timeout))))

    def search(self, query: str, *, max_results: int = DEFAULT_MAX_RESULTS) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results < 1:
            raise ValueError("max_results must be a positive integer.")

        limit = min(max_results, MAX_ALLOWED_RESULTS)
        cleaned_query = query.strip()

        # Request a small buffer to keep up to `limit` unique results after deduplication.
        fetch_count = min(limit + 3, MAX_ALLOWED_RESULTS)

        transient_retries_used = 0
        no_results_retries_used = 0
        total_attempts = 0
        max_total_attempts = 1 + max(self.max_retries, self.no_results_retries)
        last_error_text: str | None = None
        self.last_diagnostics = {
            "provider": type(self).__name__,
            "backend": self.backend,
            "query": cleaned_query,
            "attempts": 0,
            "raw_count": 0,
            "parsed_count": 0,
            "last_error": None,
        }

        while total_attempts < max_total_attempts:
            total_attempts += 1
            self.last_diagnostics["attempts"] = total_attempts
            try:
                client = self._create_client()
                if hasattr(client, "__enter__") and hasattr(client, "__exit__"):
                    with client as ctx:
                        raw = list(
                            ctx.text(cleaned_query, max_results=fetch_count, backend=self.backend) or []
                        )
                else:
                    raw = list(
                        client.text(cleaned_query, max_results=fetch_count, backend=self.backend) or []
                    )
                parsed = parse_ddgs_results(raw, max_results=limit, backend=self.backend)
                self.last_diagnostics["raw_count"] = len(raw)
                self.last_diagnostics["parsed_count"] = len(parsed)
                self.last_diagnostics["last_error"] = last_error_text
                logger.info(
                    "Search succeeded: provider=%s backend=%s attempts=%d raw=%d parsed=%d query=%r",
                    type(self).__name__,
                    self.backend,
                    total_attempts,
                    len(raw),
                    len(parsed),
                    cleaned_query,
                )
                return parsed
            except SearchError as exc:
                self.last_diagnostics["last_error"] = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Search configuration/error: provider=%s backend=%s attempt=%d error=%s",
                    type(self).__name__,
                    self.backend,
                    total_attempts,
                    self.last_diagnostics["last_error"],
                )
                raise
            except Exception as exc:
                kind = classify_search_error(exc)
                last_error_text = f"{type(exc).__name__}: {exc}"
                self.last_diagnostics["last_error"] = last_error_text
                logger.warning(
                    "Search attempt failed: provider=%s backend=%s attempt=%d kind=%s error=%s",
                    type(self).__name__,
                    self.backend,
                    total_attempts,
                    kind,
                    last_error_text,
                )

                if kind == "no_results":
                    if no_results_retries_used < self.no_results_retries and total_attempts < max_total_attempts:
                        delay = _compute_backoff_delay(
                            no_results_retries_used,
                            self.retry_delay,
                            self.max_retry_delay,
                        )
                        no_results_retries_used += 1
                        if delay > 0:
                            time.sleep(delay)
                        continue
                    # Graceful empty result: do not crash the research workflow.
                    return []

                if kind in {"rate_limit", "transient"}:
                    if transient_retries_used < self.max_retries and total_attempts < max_total_attempts:
                        delay = _compute_backoff_delay(
                            transient_retries_used,
                            self.retry_delay,
                            self.max_retry_delay,
                            rate_limit=(kind == "rate_limit"),
                        )
                        transient_retries_used += 1
                        if delay > 0:
                            time.sleep(delay)
                        continue
                    if kind == "rate_limit":
                        raise SearchError(
                            f"DuckDuckGo search rate limit reached after {total_attempts} attempt(s) "
                            f"({type(exc).__name__}): {exc}"
                        ) from exc
                    raise SearchError(
                        f"DuckDuckGo search failed after {total_attempts} attempt(s) "
                        f"({type(exc).__name__}): {exc}"
                    ) from exc

                # Permanent error: fail immediately without wasting retries.
                raise SearchError(
                    f"DuckDuckGo search failed ({type(exc).__name__}): {exc}"
                ) from exc

        return []


def _is_transient_search_error(exc: Exception) -> bool:
    """Backward-compatible helper returning True for retryable transient/rate-limit errors."""
    return classify_search_error(exc) in {"transient", "rate_limit"}

