"""Provider-independent web search and webpage extraction for AutoPilot AI."""

from research.duckduckgo_search import DuckDuckGoSearchProvider, parse_ddgs_results
from research.page_extractor import ExtractedPage, PageExtractor, extract_text_from_html
from research.search_provider import (
    BaseSearchProvider,
    SearchError,
    SearchResult,
    canonical_url,
    deduplicate_results,
    derive_publisher,
    is_safe_public_url,
    validate_url,
)

__all__ = [
    "BaseSearchProvider",
    "DuckDuckGoSearchProvider",
    "ExtractedPage",
    "PageExtractor",
    "SearchError",
    "SearchResult",
    "canonical_url",
    "deduplicate_results",
    "derive_publisher",
    "extract_text_from_html",
    "is_safe_public_url",
    "parse_ddgs_results",
    "validate_url",
]
