"""
Authorized Search Provider Layer for TruthLens AI.

Provider priority (configured strictly via environment variables):
1. Google Custom Search JSON API (when GOOGLE_API_KEY and GOOGLE_CSE_ID are set)
2. SerpAPI Google News Engine (when SERPAPI_API_KEY is set)
3. Official Google News Search RSS Feed (default, zero-key public RSS endpoint)

Never scrapes google.com HTML search pages and never fabricates results.
The active search provider name is always returned transparently.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Optional
from urllib.parse import quote_plus, urlparse

import defusedxml.ElementTree as ET
import requests
from bs4 import BeautifulSoup

from src.url_extractor import safe_fetch_bytes

logger = logging.getLogger(__name__)

PROVIDER_GOOGLE_CSE = "Google Custom Search JSON API"
PROVIDER_SERPAPI = "SerpAPI Google News"
PROVIDER_GOOGLE_NEWS_RSS = "Google News RSS (Official Public Feed)"


class SearchProviderError(RuntimeError):
    """Raised when the configured search provider fails, times out, or rate-limits."""


@dataclass
class SearchHit:
    """Normalized news search result returned by any search provider."""

    title: str
    publisher: str
    publisher_url: str
    published_date: str
    link: str
    snippet: str = ""
    provider: str = ""


@dataclass
class SearchBatchResult:
    """Batch of search hits plus transparent provider metadata."""

    provider_name: str
    hits: list[SearchHit]


def get_active_search_provider() -> str:
    """Report which authorized search provider will be used based on env vars."""
    if os.environ.get("GOOGLE_API_KEY") and os.environ.get("GOOGLE_CSE_ID"):
        return PROVIDER_GOOGLE_CSE
    if os.environ.get("SERPAPI_API_KEY"):
        return PROVIDER_SERPAPI
    return PROVIDER_GOOGLE_NEWS_RSS


def _sanitize_error_message(exc: Exception) -> str:
    """Scrub API keys and query-string credentials from network/HTTP exception text."""
    msg = f"{type(exc).__name__}: {exc}"
    msg = re.sub(
        r"((?:api_key|key|token|cx|secret)=)[^&\s'\"]+",
        r"\1[REDACTED]",
        msg,
        flags=re.IGNORECASE,
    )
    return msg[:220]


def _clean_rss_description(raw_html: str) -> str:
    """Strip HTML tags from RSS <description> to produce a clean plain-text summary."""
    if not raw_html or not raw_html.strip():
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    return text[:280]


def _search_google_custom_search(query: str, max_items: int = 10, *, region: str = "US") -> list[SearchHit]:
    """Query Google Custom Search JSON API using GOOGLE_API_KEY and GOOGLE_CSE_ID."""
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    cse_id = os.environ.get("GOOGLE_CSE_ID", "").strip()
    if not api_key or not cse_id:
        raise SearchProviderError("GOOGLE_API_KEY and GOOGLE_CSE_ID are required for Google Custom Search.")

    clean_q = re.sub(r"[\x00-\x1f\x7f]+", " ", (query or "").strip())[:250]
    try:
        params = {"key": api_key, "cx": cse_id, "q": clean_q, "num": min(max_items, 10)}
        if region in {"IN", "US"}:
            params["gl"] = region.lower()
        elif region == "HI":
            params["gl"] = "in"
            params["lr"] = "lang_hi"
        resp = requests.get(
            "https://www.googleapis.com/customsearch/v1",
            params=params,
            timeout=(8.0, 12.0),
        )
        if resp.status_code == 429:
            raise SearchProviderError("Google Custom Search API rate limit exceeded (HTTP 429).")
        if resp.status_code >= 400:
            raise SearchProviderError(f"Google Custom Search API returned HTTP {resp.status_code}.")
        payload = resp.json()
    except SearchProviderError:
        raise
    except Exception as exc:
        raise SearchProviderError(f"Google Custom Search API request failed ({_sanitize_error_message(exc)}).") from exc

    hits: list[SearchHit] = []
    for item in payload.get("items", []):
        link = str(item.get("link") or "").strip()
        host = (urlparse(link).hostname or "").lower().removeprefix("www.")
        pagemap = item.get("pagemap") or {}
        metatags = (pagemap.get("metatags") or [{}])[0] if isinstance(pagemap.get("metatags"), list) else {}
        pub_name = str(metatags.get("og:site_name") or item.get("displayLink") or host).strip()
        pub_date = str(
            metatags.get("article:published_time")
            or metatags.get("pubdate")
            or ""
        ).strip()
        hits.append(
            SearchHit(
                title=str(item.get("title") or "").strip(),
                publisher=pub_name,
                publisher_url=f"https://{host}" if host else "",
                published_date=pub_date,
                link=link,
                snippet=str(item.get("snippet") or "").strip(),
                provider=PROVIDER_GOOGLE_CSE,
            )
        )
    return hits


def _search_serpapi_google_news(query: str, max_items: int = 20, *, region: str = "US") -> list[SearchHit]:
    """Query SerpAPI Google News engine using SERPAPI_API_KEY."""
    api_key = os.environ.get("SERPAPI_API_KEY", "").strip()
    if not api_key:
        raise SearchProviderError("SERPAPI_API_KEY is required for SerpAPI search.")

    clean_q = re.sub(r"[\x00-\x1f\x7f]+", " ", (query or "").strip())[:250]
    gl = "in" if region in {"IN", "HI"} else "us"
    hl = "hi" if region == "HI" else "en"
    try:
        resp = requests.get(
            "https://serpapi.com/search.json",
            params={"engine": "google_news", "q": clean_q, "gl": gl, "hl": hl, "api_key": api_key},
            timeout=(8.0, 15.0),
        )
        if resp.status_code == 429:
            raise SearchProviderError("SerpAPI rate limit exceeded (HTTP 429).")
        if resp.status_code >= 400:
            raise SearchProviderError(f"SerpAPI returned HTTP {resp.status_code}.")
        payload = resp.json()
    except SearchProviderError:
        raise
    except Exception as exc:
        raise SearchProviderError(f"SerpAPI request failed ({_sanitize_error_message(exc)}).") from exc

    hits: list[SearchHit] = []
    for item in payload.get("news_results", [])[:max_items]:
        source = item.get("source") or {}
        pub_name = str(source.get("name") or "").strip() if isinstance(source, dict) else str(source)
        link = str(item.get("link") or "").strip()
        host = (urlparse(link).hostname or "").lower().removeprefix("www.")
        hits.append(
            SearchHit(
                title=str(item.get("title") or "").strip(),
                publisher=pub_name or host,
                publisher_url=f"https://{host}" if host else "",
                published_date=str(item.get("date") or "").strip(),
                link=link,
                snippet=str(item.get("snippet") or "").strip(),
                provider=PROVIDER_SERPAPI,
            )
        )
    return hits


def _search_google_news_rss(
    query: str,
    *,
    region: str = "US",
    max_items: int = 25,
) -> list[SearchHit]:
    """Query the official public Google News RSS endpoint over SSRF-safe HTTP."""
    clean_q = re.sub(r"[\x00-\x1f\x7f]+", " ", (query or "").strip())[:250]
    if region == "HI":
        params = f"q={quote_plus(clean_q)}&hl=hi&gl=IN&ceid=IN:hi"
    elif region == "IN":
        params = f"q={quote_plus(clean_q)}&hl=en-IN&gl=IN&ceid=IN:en"
    else:
        params = f"q={quote_plus(clean_q)}&hl=en-US&gl=US&ceid=US:en"

    rss_url = f"https://news.google.com/rss/search?{params}"
    try:
        status_code, _final_url, body_bytes, _ctype = safe_fetch_bytes(
            rss_url,
            allowed_content_prefixes=(
                "application/rss+xml",
                "application/xml",
                "text/xml",
                "text/html",
            ),
            timeout=(8.0, 12.0),
        )
        if status_code == 429:
            raise SearchProviderError("Google News RSS rate limit reached (HTTP 429). Try again shortly.")
        if status_code >= 400:
            raise SearchProviderError(f"Google News RSS returned HTTP {status_code}.")
        root = ET.fromstring(body_bytes)
    except SearchProviderError:
        raise
    except Exception as exc:
        raise SearchProviderError(f"Could not reach Google News RSS ({_sanitize_error_message(exc)}).") from exc

    hits: list[SearchHit] = []
    for item in root.findall(".//item")[:max_items]:
        source_el = item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None else ""
        source_url = (source_el.attrib.get("url") or "").strip() if source_el is not None else ""
        desc = _clean_rss_description(item.findtext("description") or "")
        hits.append(
            SearchHit(
                title=(item.findtext("title") or "").strip(),
                publisher=source_name,
                publisher_url=source_url,
                published_date=(item.findtext("pubDate") or "").strip(),
                link=(item.findtext("link") or "").strip(),
                snippet=desc,
                provider=PROVIDER_GOOGLE_NEWS_RSS,
            )
        )
    return hits


def search_news(
    query: str,
    *,
    region: str = "US",
    max_items: int = 25,
) -> SearchBatchResult:
    """
    Dispatch a news search using the highest-priority authorized search provider.
    """
    provider = get_active_search_provider()
    if provider == PROVIDER_GOOGLE_CSE:
        hits = _search_google_custom_search(query, max_items=max_items, region=region)
        return SearchBatchResult(provider_name=provider, hits=hits)
    if provider == PROVIDER_SERPAPI:
        hits = _search_serpapi_google_news(query, max_items=max_items, region=region)
        return SearchBatchResult(provider_name=provider, hits=hits)

    hits = _search_google_news_rss(query, region=region, max_items=max_items)
    return SearchBatchResult(provider_name=PROVIDER_GOOGLE_NEWS_RSS, hits=hits)
