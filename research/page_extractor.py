"""Safe HTTP webpage fetching and boilerplate-stripped text extraction."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from research.search_provider import SearchResult, derive_publisher, is_safe_public_url

DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_MAX_BYTES = 512_000  # 500 KB per page
DEFAULT_MAX_CHARS = 4_000
DEFAULT_MAX_REDIRECTS = 5
DEFAULT_MAX_RETRIES = 1
RETRYABLE_HTTP_STATUS = {502, 503, 504}
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
BOILERPLATE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "button",
    "input",
    "select",
    "textarea",
    "canvas",
    "menu",
    "dialog",
)
BOILERPLATE_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search"}
DEFAULT_USER_AGENT = "AutoPilotAI-ResearchAgent/1.0 (+https://github.com/autopilot-ai)"


@dataclass(frozen=True)
class ExtractedPage:
    """Result of fetching and extracting readable text from a single URL."""

    url: str
    final_url: str
    title: str
    content: str
    snippet: str = ""
    publisher: str | None = None
    published_date: str | None = None
    success: bool = False
    error: str | None = None
    truncated: bool = False


def extract_text_from_html(
    html: str,
    *,
    fallback_title: str = "",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> tuple[str, str, str | None, bool]:
    """Strip page boilerplate and return (title, text, published_date, truncated)."""
    if not isinstance(html, str) or not html.strip():
        return fallback_title.strip(), "", None, False

    soup = BeautifulSoup(html, "html.parser")

    # Extract title and explicit publication date before stripping tags.
    title = _extract_title(soup, fallback_title)
    published_date = _extract_published_date(soup)

    for tag_name in BOILERPLATE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    for tag in list(soup.find_all(True)):
        # A child tag becomes inert after its parent is decomposed.
        if tag.attrs is None:
            continue
        role = (tag.get("role") or "").strip().lower()
        aria_hidden = str(tag.get("aria-hidden") or "").strip().lower()
        if role in BOILERPLATE_ROLES or aria_hidden == "true":
            tag.decompose()

    # Prefer semantic article/main containers when they hold meaningful content.
    container = None
    for selector in ("article", "main"):
        candidate = soup.find(selector)
        if candidate is not None:
            candidate_text = _normalize_text(candidate.get_text(separator="\n"))
            if len(candidate_text) >= 150:
                container = candidate
                break

    if container is None:
        container = soup.body if soup.body is not None else soup

    text = _normalize_text(container.get_text(separator="\n"))
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0].rstrip() + "..."
        truncated = True

    return title, text, published_date, truncated


def _extract_title(soup: BeautifulSoup, fallback_title: str) -> str:
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and isinstance(og_title.get("content"), str) and og_title["content"].strip():
        return " ".join(og_title["content"].split())
    if soup.title and soup.title.string and soup.title.string.strip():
        return " ".join(soup.title.string.split())
    return fallback_title.strip() or "Untitled source"


def _extract_published_date(soup: BeautifulSoup) -> str | None:
    meta_specs = (
        {"property": "article:published_time"},
        {"name": "pubdate"},
        {"name": "publishdate"},
        {"name": "date"},
        {"itemprop": "datePublished"},
    )
    for attrs in meta_specs:
        tag = soup.find("meta", attrs=attrs)
        if tag and isinstance(tag.get("content"), str) and tag["content"].strip():
            return tag["content"].strip()
    return None


def _normalize_text(raw: str) -> str:
    lines: list[str] = []
    for line in raw.splitlines():
        collapsed = re.sub(r"[ \t]+", " ", line).strip()
        if collapsed:
            lines.append(collapsed)
    return "\n".join(lines)


class PageExtractor:
    """Fetch public web pages with strict timeouts, size caps, and safe redirects."""

    def __init__(
        self,
        *,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_chars: int = DEFAULT_MAX_CHARS,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        check_dns: bool = True,
        client: httpx.Client | None = None,
    ) -> None:
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("Page extractor timeout must be positive.")
        if max_bytes < 1024:
            raise ValueError("max_bytes must be at least 1024.")
        if max_chars < 100:
            raise ValueError("max_chars must be at least 100.")

        self.timeout = float(timeout)
        self.max_bytes = max_bytes
        self.max_chars = max_chars
        self.max_redirects = max_redirects
        self.max_retries = max_retries
        self.check_dns = check_dns
        self._client = client

    def _build_client(self) -> tuple[httpx.Client, bool]:
        if self._client is not None:
            return self._client, False
        client = httpx.Client(
            timeout=self.timeout,
            follow_redirects=False,
            headers={"User-Agent": DEFAULT_USER_AGENT},
        )
        return client, True

    def extract(
        self,
        url: str,
        *,
        title: str = "",
        snippet: str = "",
    ) -> ExtractedPage:
        """Fetch a single URL and return an ExtractedPage (never raises on fetch failures)."""
        safe, reason = is_safe_public_url(url, check_dns=self.check_dns)
        if not safe:
            return ExtractedPage(
                url=url,
                final_url=url,
                title=title or "Untitled source",
                content="",
                snippet=snippet,
                publisher=derive_publisher(url),
                success=False,
                error=reason,
            )

        client, owns_client = self._build_client()
        try:
            return self._fetch_and_parse(client, url, title=title, snippet=snippet)
        finally:
            if owns_client:
                client.close()

    def extract_many(self, results: Iterable[SearchResult]) -> list[ExtractedPage]:
        """Extract content for a sequence of SearchResults, reusing one HTTP client."""
        client, owns_client = self._build_client()
        pages: list[ExtractedPage] = []
        try:
            for item in results:
                safe, reason = is_safe_public_url(item.url, check_dns=self.check_dns)
                if not safe:
                    pages.append(
                        ExtractedPage(
                            url=item.url,
                            final_url=item.url,
                            title=item.title,
                            content="",
                            snippet=item.snippet,
                            publisher=item.publisher or derive_publisher(item.url),
                            success=False,
                            error=reason,
                        )
                    )
                    continue
                pages.append(
                    self._fetch_and_parse(
                        client,
                        item.url,
                        title=item.title,
                        snippet=item.snippet,
                    )
                )
        finally:
            if owns_client:
                client.close()
        return pages

    def _fetch_and_parse(
        self,
        client: httpx.Client,
        url: str,
        *,
        title: str,
        snippet: str,
    ) -> ExtractedPage:
        current_url = url
        redirects = 0
        attempt = 0

        while True:
            try:
                with client.stream(
                    "GET",
                    current_url,
                    timeout=self.timeout,
                    follow_redirects=False,
                ) as response:
                    status = response.status_code

                    if status in {301, 302, 303, 307, 308}:
                        location = response.headers.get("location")
                        if not location:
                            return _failed_page(url, current_url, title, snippet, "Redirect missing Location header.")
                        redirects += 1
                        if redirects > self.max_redirects:
                            return _failed_page(url, current_url, title, snippet, "Too many redirects.")
                        next_url = urljoin(current_url, location)
                        safe, reason = is_safe_public_url(next_url, check_dns=self.check_dns)
                        if not safe:
                            return _failed_page(url, next_url, title, snippet, f"Unsafe redirect blocked: {reason}")
                        current_url = next_url
                        continue

                    if status in RETRYABLE_HTTP_STATUS and attempt < self.max_retries:
                        attempt += 1
                        time.sleep(0.5 * attempt)
                        continue

                    if status >= 400:
                        return _failed_page(
                            url,
                            current_url,
                            title,
                            snippet,
                            f"HTTP {status} error while fetching page.",
                        )

                    content_type = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                    if content_type and content_type not in ALLOWED_CONTENT_TYPES:
                        return _failed_page(
                            url,
                            current_url,
                            title,
                            snippet,
                            f"Unsupported content type: {content_type!r}.",
                        )

                    raw_chunks: list[bytes] = []
                    total_bytes = 0
                    byte_truncated = False
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue
                        remaining = self.max_bytes - total_bytes
                        if len(chunk) > remaining:
                            raw_chunks.append(chunk[:remaining])
                            byte_truncated = True
                            break
                        raw_chunks.append(chunk)
                        total_bytes += len(chunk)

                    encoding = response.encoding or "utf-8"
                    raw_text = b"".join(raw_chunks).decode(encoding, errors="replace")

            except (httpx.TimeoutException, httpx.ConnectError) as exc:
                if attempt < self.max_retries:
                    attempt += 1
                    time.sleep(0.5 * attempt)
                    continue
                return _failed_page(
                    url,
                    current_url,
                    title,
                    snippet,
                    f"Request failed ({type(exc).__name__}): {exc}",
                )
            except httpx.HTTPError as exc:
                return _failed_page(
                    url,
                    current_url,
                    title,
                    snippet,
                    f"HTTP error ({type(exc).__name__}): {exc}",
                )
            except Exception as exc:
                return _failed_page(
                    url,
                    current_url,
                    title,
                    snippet,
                    f"Unexpected extraction error ({type(exc).__name__}): {exc}",
                )

            if content_type == "text/plain":
                normalized = _normalize_text(raw_text)
                truncated = byte_truncated
                if len(normalized) > self.max_chars:
                    normalized = normalized[: self.max_chars].rsplit(" ", 1)[0].rstrip() + "..."
                    truncated = True
                if not normalized:
                    return _failed_page(url, current_url, title, snippet, "Page contained no readable text.")
                return ExtractedPage(
                    url=url,
                    final_url=current_url,
                    title=title or "Untitled source",
                    content=normalized,
                    snippet=snippet,
                    publisher=derive_publisher(current_url),
                    success=True,
                    truncated=truncated,
                )

            try:
                parsed_title, text, published_date, char_truncated = extract_text_from_html(
                    raw_text,
                    fallback_title=title,
                    max_chars=self.max_chars,
                )
            except Exception as exc:
                return _failed_page(
                    url,
                    current_url,
                    title,
                    snippet,
                    f"Failed to parse HTML ({type(exc).__name__}): {exc}",
                )

            if not text:
                return _failed_page(
                    url,
                    current_url,
                    parsed_title or title,
                    snippet,
                    "No meaningful article text found on page.",
                )

            return ExtractedPage(
                url=url,
                final_url=current_url,
                title=parsed_title or title or "Untitled source",
                content=text,
                snippet=snippet,
                publisher=derive_publisher(current_url),
                published_date=published_date,
                success=True,
                truncated=byte_truncated or char_truncated,
            )


def _failed_page(
    original_url: str,
    final_url: str,
    title: str,
    snippet: str,
    error: str,
) -> ExtractedPage:
    return ExtractedPage(
        url=original_url,
        final_url=final_url,
        title=title or "Untitled source",
        content="",
        snippet=snippet,
        publisher=derive_publisher(final_url or original_url),
        success=False,
        error=error,
    )
