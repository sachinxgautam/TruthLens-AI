"""
SSRF-safe URL validation, Google News URL decoding, HTTP fetching,
and article content/metadata extraction for TruthLens AI.

Security Guarantees:
--------------------
- Only HTTP and HTTPS schemes are allowed (no file://, ftp://, javascript:, etc.).
- Embedded credentials, non-web ports, localhost, private/loopback/link-local/
  multicast/reserved IPs, and internal hostnames are blocked via DNS + ipaddress.
- Redirects are handled manually (`allow_redirects=False`) and every redirect
  hop is re-validated against SSRF rules before requesting.
- Timeouts and response-size caps (5 MB) prevent hanging or memory exhaustion.
- Fetched HTML is parsed statically; scripts are never executed.
"""

from __future__ import annotations

import importlib.util
import ipaddress
import json
import logging
import re
import socket
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import parse_qs, urljoin, urlparse

import requests
import trafilatura
from bs4 import BeautifulSoup
from googlenewsdecoder import gnewsdecoder

logger = logging.getLogger(__name__)

ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {None, 80, 443}
MAX_REDIRECTS = 5
MAX_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MB
CONNECT_TIMEOUT_SEC = 8.0
READ_TIMEOUT_SEC = 15.0

BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "127.0.0.1",
    "0.0.0.0",
    "::1",
}

BLOCKED_HOST_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".localdomain",
    ".arpa",
)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate",
    "Upgrade-Insecure-Requests": "1",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
}

PAYWALL_MARKERS = (
    "subscribe to continue",
    "subscribers only",
    "already a subscriber",
    "for subscribers only",
    "unlock this article",
    "create a free account to read",
    "sign in to continue reading",
    "register to continue reading",
    "this article is for subscribers",
    "upgrade to read the full",
    "become a member to read",
    "paywall",
)

KNOWN_DOMAIN_NAMES = {
    "bbc.com": "BBC News",
    "bbc.co.uk": "BBC News",
    "reuters.com": "Reuters",
    "thehindu.com": "The Hindu",
    "apnews.com": "Associated Press",
    "nytimes.com": "The New York Times",
    "theguardian.com": "The Guardian",
    "washingtonpost.com": "The Washington Post",
    "aljazeera.com": "Al Jazeera",
    "indianexpress.com": "The Indian Express",
    "newindianexpress.com": "The New Indian Express",
    "ndtv.com": "NDTV",
    "timesofindia.indiatimes.com": "The Times of India",
    "hindustantimes.com": "Hindustan Times",
    "livemint.com": "Mint",
    "moneycontrol.com": "Moneycontrol",
    "tribuneindia.com": "The Tribune",
    "indiatoday.in": "India Today",
    "theprint.in": "ThePrint",
    "business-standard.com": "Business Standard",
    "deccanherald.com": "Deccan Herald",
    "financialexpress.com": "The Financial Express",
    "news18.com": "News18",
    "firstpost.com": "Firstpost",
    "news.sky.com": "Sky News",
    "france24.com": "France 24",
    "dw.com": "Deutsche Welle",
    "cnn.com": "CNN",
    "npr.org": "NPR",
    "bloomberg.com": "Bloomberg",
    "ft.com": "Financial Times",
    "economist.com": "The Economist",
    "economictimes.indiatimes.com": "The Economic Times",
    "economictimes.com": "The Economic Times",
    "aajtak.in": "Aaj Tak",
    "abplive.com": "ABP News",
    "bhaskar.com": "Dainik Bhaskar",
    "amarujala.com": "Amar Ujala",
    "navbharattimes.indiatimes.com": "Navbharat Times",
}

PUBLISHER_BODY_SELECTORS: dict[str, tuple[str, ...]] = {
    "ndtv.com": (
        "div#ins_storybody",
        "div.ins_storybody",
        "div.sp-cn",
        "div.story__content",
        "div[itemprop='articleBody']",
    ),
    "timesofindia.indiatimes.com": (
        "div._s30J",
        "div.ga-headlines",
        "div[data-articlebody]",
        "div.Normal",
        "div[itemprop='articleBody']",
    ),
    "thehindu.com": (
        "div.articlebodycontent",
        "div[id^='content-body-']",
        "div[itemprop='articleBody']",
    ),
    "indianexpress.com": (
        "div#pcl-full-content",
        "div.full-details",
        "div.story_details",
        "div[itemprop='articleBody']",
    ),
    "newindianexpress.com": (
        "div.story-content",
        "div[itemprop='articleBody']",
        "article",
    ),
    "hindustantimes.com": (
        "div.storyDetails",
        "div.detail",
        "div[data-articlebody]",
        "div[itemprop='articleBody']",
    ),
    "bbc.com": ("article [data-component='text-block']", "main article", "article"),
    "bbc.co.uk": ("article [data-component='text-block']", "main article", "article"),
    "reuters.com": ("div[data-testid='ArticleBody']", "article[data-testid='Article']", "article"),
    "apnews.com": ("div.RichTextStoryBody", "article .Page-storyBody", "main article"),
    "deccanherald.com": ("div.story-element-text", "div.story_content", "article"),
    "theguardian.com": ("div#maincontent", "div[data-gu-name='body']", "article"),
    "cnn.com": ("div.article__content", "section#body-text", "article"),
    "aljazeera.com": ("div.wysiwyg--all-content", "main article"),
    "livemint.com": ("div.mainArea", "div.storyParagraph", "article"),
    "indiatoday.in": ("div[itemprop='articleBody']", "div.description", "article"),
    "news18.com": ("div#article_body", "div.article_content", "article"),
    "firstpost.com": ("div.article-full-content", "div.full-cont", "article"),
    "theprint.in": ("div#post-content", "div.td-post-content", "article"),
}

GENERIC_BODY_SELECTORS: tuple[str, ...] = (
    "[itemprop='articleBody']",
    "article",
    "div.article-body",
    "div.story-body",
    "div.post-content",
    "main",
)


class InvalidURLError(ValueError):
    """Raised when a URL is malformed or uses a disallowed scheme/port."""


class SSRFBlockedError(ValueError):
    """Raised when a URL targets a private, local, or unsafe network address."""


class ResponseTooLargeError(ValueError):
    """Raised when an HTTP response exceeds MAX_RESPONSE_BYTES."""


LISTING_PAGE_WARNING = "This is a news listing page. Please paste a direct article URL."
MIXED_CONTENT_WARNING = (
    "Multiple unrelated articles were detected on this page. "
    "Analysis stopped — please paste a direct article URL."
)

LISTING_SECTION_WORDS = {
    "news",
    "world",
    "politics",
    "business",
    "tech",
    "technology",
    "science",
    "health",
    "sport",
    "sports",
    "entertainment",
    "culture",
    "opinion",
    "editorial",
    "national",
    "international",
    "local",
    "india",
    "uk",
    "us",
    "usa",
    "asia",
    "europe",
    "africa",
    "americas",
    "middle-east",
    "climate",
    "economy",
    "markets",
    "finance",
    "lifestyle",
    "travel",
    "latest",
    "trending",
    "headlines",
    "home",
    "top-stories",
    "breaking",
}

LISTING_SECTION_PREFIXES = {
    "category",
    "categories",
    "section",
    "sections",
    "topic",
    "topics",
    "tag",
    "tags",
    "author",
    "authors",
    "live",
    "video",
    "videos",
    "podcasts",
    "podcast",
    "newsletter",
    "newsletters",
    "archive",
    "archives",
    "index",
}

SEARCH_QUERY_PARAMS = {"q", "query", "s", "search", "keyword", "keywords", "term"}

ARTICLE_PATH_MARKERS = {"article", "articles", "story", "stories", "post", "posts", "news-story"}

NOISE_CONTAINER_RE = re.compile(
    r"(related|recommend|more-on|more-stories|more_stories|top-stories|most-read|"
    r"most-popular|trending|recirculation|newsletter|advert|ad-slot|ad_slot|sponsored|"
    r"promo-box|sidebar|comments|comment-section|taboola|outbrain|cookie|share-tools|"
    r"social-links|breadcrumb|read-more|read_more|up-next|footer|header)",
    flags=re.IGNORECASE,
)


@dataclass
class ExtractedArticle:
    """Structured result of URL resolution, safe HTTP fetch, and extraction."""

    input_url: str
    resolved_url: str
    final_url: str
    is_google_news: bool
    google_news_resolved: bool
    publisher: str
    publisher_domain: str
    headline: str
    publication_date: str
    article_text: str
    word_count: int
    fetch_status: str
    extraction_status: str
    status_message: str
    http_status: Optional[int] = None
    error_detail: Optional[str] = None
    canonical_url: str = ""
    validation_note: str = ""

    @property
    def is_success(self) -> bool:
        return self.fetch_status == "success" and bool(self.article_text.strip())


_NAT64_WELL_KNOWN_NET = ipaddress.IPv6Network("64:ff9b::/96")


def _is_public_ip(ip_str: str) -> bool:
    """Return True only if ip_str is a globally routable public IP address."""
    try:
        ip_obj = ipaddress.ip_address(ip_str)
    except ValueError:
        return False

    # Unwrap IPv4-mapped IPv6 (::ffff:a.b.c.d) and NAT64 well-known prefix (64:ff9b::/96)
    # so NAT64 networks (e.g. Cloudflare WARP) work while still blocking private embedded IPv4s.
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        elif ip_obj in _NAT64_WELL_KNOWN_NET:
            ip_obj = ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)

    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return False
    return bool(ip_obj.is_global)


def validate_public_url(url: str) -> str:
    """
    Validate that ``url`` is an HTTP/HTTPS public URL safe against SSRF.

    Checks scheme, credentials, port, hostname, and DNS-resolved IP addresses.
    Returns the normalized URL string or raises InvalidURLError / SSRFBlockedError.
    """
    if not url or not isinstance(url, str):
        raise InvalidURLError("Please enter a valid HTTP or HTTPS news article URL.")

    cleaned = url.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise InvalidURLError("URL contains disallowed control characters.")
    if len(cleaned) > 2048:
        raise InvalidURLError("URL exceeds maximum allowed length (2,048 characters).")

    parsed = urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ALLOWED_SCHEMES:
        raise InvalidURLError(
            f"Unsupported URL scheme '{scheme or 'none'}'. Only http:// and https:// URLs are allowed."
        )

    if parsed.username or parsed.password:
        raise InvalidURLError("URLs containing embedded username/password credentials are not allowed.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise InvalidURLError(f"Invalid port in URL: {exc}") from exc

    if port not in ALLOWED_PORTS:
        raise SSRFBlockedError(
            f"Port {port} is blocked. Only standard web ports (80/443) are permitted."
        )

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise InvalidURLError("URL is missing a valid hostname.")

    if hostname in BLOCKED_HOSTNAMES or hostname.endswith(BLOCKED_HOST_SUFFIXES):
        raise SSRFBlockedError(
            f"Access to local or internal hostname '{hostname}' is blocked for security (SSRF protection)."
        )

    # Check literal IP first
    try:
        ip_literal = ipaddress.ip_address(hostname)
        if not _is_public_ip(str(ip_literal)):
            raise SSRFBlockedError(
                f"Access to non-public IP address '{hostname}' is blocked for security (SSRF protection)."
            )
        return cleaned
    except ValueError:
        pass  # Not an IP literal; continue to DNS check

    # Require at least one dot for public DNS hostnames
    if "." not in hostname:
        raise SSRFBlockedError(
            f"Single-label internal hostname '{hostname}' is blocked for security (SSRF protection)."
        )

    lookup_port = port or (443 if scheme == "https" else 80)
    try:
        addr_info = socket.getaddrinfo(hostname, lookup_port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise InvalidURLError(f"Could not resolve hostname '{hostname}': {exc}") from exc

    resolved_ips = {item[4][0].split("%")[0] for item in addr_info if item[4]}
    if not resolved_ips:
        raise InvalidURLError(f"No IP addresses resolved for hostname '{hostname}'.")

    for ip_addr in resolved_ips:
        if not _is_public_ip(ip_addr):
            raise SSRFBlockedError(
                f"Hostname '{hostname}' resolved to a non-public IP ({ip_addr}) and was blocked."
            )

    return cleaned


def is_google_news_url(url: str) -> bool:
    """Return True if the URL belongs to Google News (news.google.com)."""
    try:
        host = (urlparse(url.strip()).hostname or "").lower()
    except ValueError:
        return False
    return host == "news.google.com" or host == "news.url.google.com"


def resolve_google_news_url(url: str, timeout: float = 12.0) -> tuple[bool, str, str]:
    """
    Resolve a ``news.google.com`` URL to its underlying original publisher URL.

    Returns ``(success, resolved_url, detail_message)``.
    Never pretends a ``news.google.com`` link is the original publisher URL.
    """
    validated = validate_public_url(url)
    if not is_google_news_url(validated):
        return True, validated, "Direct publisher URL."

    try:
        decoded = gnewsdecoder(validated, timeout=timeout)
    except Exception as exc:
        return False, "", f"Google News decoder failed: {exc}"

    if not isinstance(decoded, dict) or not decoded.get("status", decoded.get("success")):
        err_msg = decoded.get("message", "Decoder could not extract original URL.") if isinstance(decoded, dict) else "Invalid decoder response."
        return False, "", f"Could not decode Google News URL: {err_msg}"

    target = str(decoded.get("decoded_url") or "").strip()
    if not target or is_google_news_url(target):
        return False, "", "Google News URL did not resolve to an external publisher URL."

    try:
        safe_target = validate_public_url(target)
    except (InvalidURLError, SSRFBlockedError) as exc:
        return False, "", f"Resolved Google News target failed security validation: {exc}"

    return True, safe_target, "Resolved Google News link to original publisher URL."


def safe_fetch_bytes(
    url: str,
    *,
    allowed_content_prefixes: tuple[str, ...] = (
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "application/xml",
        "text/xml",
        "application/rss+xml",
    ),
    max_bytes: int = MAX_RESPONSE_BYTES,
    timeout: tuple[float, float] = (CONNECT_TIMEOUT_SEC, READ_TIMEOUT_SEC),
) -> tuple[int, str, bytes, str]:
    """
    Fetch a public HTTP/HTTPS resource with redirect-by-redirect SSRF validation,
    strict timeouts, content-type filtering, and streaming size limit.

    Returns ``(status_code, final_url, body_bytes, content_type)``.
    """
    current_url = validate_public_url(url)
    visited: set[str] = set()

    for _hop in range(MAX_REDIRECTS + 1):
        if current_url in visited:
            raise InvalidURLError("Redirect loop detected while fetching URL.")
        visited.add(current_url)

        resp = requests.get(
            current_url,
            headers=DEFAULT_HEADERS,
            allow_redirects=False,
            stream=True,
            timeout=timeout,
        )

        if resp.status_code in {301, 302, 303, 307, 308}:
            location = resp.headers.get("Location")
            resp.close()
            if not location:
                raise InvalidURLError("Received HTTP redirect without a Location header.")
            next_url = urljoin(current_url, location.strip())
            current_url = validate_public_url(next_url)
            continue

        content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        content_len_hdr = resp.headers.get("Content-Length")
        if content_len_hdr and content_len_hdr.isdigit() and int(content_len_hdr) > max_bytes:
            resp.close()
            raise ResponseTooLargeError(
                f"Response size ({int(content_len_hdr):,} bytes) exceeds {max_bytes:,}-byte limit."
            )

        if resp.status_code == 200 and content_type and not any(
            content_type.startswith(prefix) for prefix in allowed_content_prefixes
        ):
            resp.close()
            raise InvalidURLError(
                f"Unsupported content type '{content_type}'. Expected an HTML news article or RSS page."
            )

        chunks: list[bytes] = []
        total = 0
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    total += len(chunk)
                    if total > max_bytes:
                        raise ResponseTooLargeError(
                            f"Response body exceeded maximum allowed size of {max_bytes:,} bytes."
                        )
                    chunks.append(chunk)
        finally:
            resp.close()

        return resp.status_code, current_url, b"".join(chunks), content_type

    raise InvalidURLError(f"Exceeded maximum redirect limit ({MAX_REDIRECTS}).")


def _domain_to_publisher_name(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    for known_dom, pretty_name in KNOWN_DOMAIN_NAMES.items():
        if host == known_dom or host.endswith(f".{known_dom}"):
            return pretty_name
    return host or "Unknown Publisher"


def _has_direct_article_url_cues(path: str) -> bool:
    """Return True when a URL path contains strong structural cues of a single article."""
    segments = [s for s in path.split("/") if s]
    if not segments:
        return False

    lower_segs = [s.lower() for s in segments]
    if any(seg in ARTICLE_PATH_MARKERS for seg in lower_segs[:-1]):
        return True

    # Date path like /2026/12/18/ or /2026-12-18/
    if re.search(r"/(?:19|20)\d{2}/(?:0?\d|1[0-2])(?:/\d{1,2})?/", path):
        return True

    last = segments[-1].lower()
    if last.endswith((".html", ".htm", ".ece", ".cms", ".shtml", ".aspx")):
        return True
    # Numeric or BBC-style trailing ID like world-us-canada-68123456 or cm879zv1v791o
    if re.search(r"-\d{5,}$", last) or re.fullmatch(r"c[a-z0-9]{10,}", last):
        return True
    # Long descriptive article slug (e.g., 4+ hyphenated words or >= 28 chars)
    if last.count("-") >= 3 or len(last) >= 28:
        return True
    return False


def classify_listing_url(url: str) -> tuple[bool, str]:
    """
    Detect homepage, category, section, topic, tag, or search-result URLs.

    Returns ``(is_listing, reason)``.
    """
    parsed = urlparse((url or "").strip())
    host = (parsed.hostname or "").lower()
    path = parsed.path or "/"
    segments = [s for s in path.split("/") if s]
    lower_segs = [s.lower() for s in segments]
    query_params = parse_qs(parsed.query)

    # Search result URLs
    if "search" in lower_segs or any(k.lower() in SEARCH_QUERY_PARAMS for k in query_params):
        return True, "URL points to a search results page."

    # Google News sections/topics/homepages (only /articles/, /rss/articles/, /read/ are articles)
    if host in {"news.google.com", "news.url.google.com"}:
        if not lower_segs or lower_segs[0] not in {"articles", "rss", "read"}:
            return True, "Google News homepage, topic, or section URL detected instead of a direct article link."
        return False, ""

    # Homepage URL (/, /en, /uk, /us, /in, etc.)
    if not segments or (
        len(segments) == 1
        and lower_segs[0] in {"en", "uk", "us", "in", "au", "ca", "fr", "de", "es", "it", "jp"}
    ):
        return True, "URL points to a homepage rather than a direct article."

    has_article_cues = _has_direct_article_url_cues(path)

    # Explicit category / topic / tag / archive / video prefix without article cues
    if lower_segs[0] in LISTING_SECTION_PREFIXES and not has_article_cues:
        return True, f"URL points to a '{lower_segs[0]}' listing page."
    if len(lower_segs) >= 2 and lower_segs[1] in LISTING_SECTION_PREFIXES and not has_article_cues:
        return True, f"URL points to a '{lower_segs[1]}' listing page."

    # Shallow news/section URLs such as /news, /news/world, /news/uk, /world/europe, /politics
    if not has_article_cues and len(segments) <= 3:
        if all(
            seg in LISTING_SECTION_WORDS or seg in LISTING_SECTION_PREFIXES
            for seg in lower_segs
        ):
            return True, f"URL path '{path}' matches a news category or section listing."

    return False, ""


def _extract_meta_from_soup(html_text: str, final_url: str) -> dict[str, Any]:
    """Extract OpenGraph, canonical, JSON-LD, and HTML metadata without executing scripts."""
    soup = BeautifulSoup(html_text, "html.parser")

    def _meta(*attrs_list: dict[str, str]) -> str:
        for attrs in attrs_list:
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content"):
                val = str(tag["content"]).strip()
                if val:
                    return val
        return ""

    headline = _meta(
        {"property": "og:title"},
        {"name": "twitter:title"},
        {"name": "title"},
    )
    if not headline and soup.title and soup.title.string:
        headline = soup.title.string.strip()

    h1_tag = soup.find("h1")
    h1_text = h1_tag.get_text(" ", strip=True) if h1_tag else ""

    publisher = _meta(
        {"property": "og:site_name"},
        {"name": "publisher"},
        {"name": "application-name"},
    )

    pub_date = _meta(
        {"property": "article:published_time"},
        {"name": "article:published_time"},
        {"name": "pubdate"},
        {"name": "publish_date"},
        {"name": "date"},
        {"itemprop": "datePublished"},
    )
    if not pub_date:
        time_tag = soup.find("time", attrs={"datetime": True})
        if time_tag:
            pub_date = str(time_tag["datetime"]).strip()

    canonical_url = ""
    canon_link = soup.find("link", attrs={"rel": lambda v: v and "canonical" in [x.lower() for x in (v if isinstance(v, list) else [v])]})
    if canon_link and canon_link.get("href"):
        canonical_url = urljoin(final_url, str(canon_link["href"]).strip())
    if not canonical_url:
        og_url = _meta({"property": "og:url"})
        if og_url:
            canonical_url = urljoin(final_url, og_url)

    og_type = _meta({"property": "og:type"}).lower()
    meta_description = _meta(
        {"property": "og:description"},
        {"name": "description"},
        {"name": "twitter:description"},
    )

    jsonld_types: set[str] = set()
    jsonld_body = ""
    for ld_tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            raw_json = ld_tag.string or ""
            if not raw_json.strip():
                continue
            payload = json.loads(raw_json)
            queue = payload if isinstance(payload, list) else [payload]
            while queue:
                item = queue.pop(0)
                if not isinstance(item, dict):
                    continue
                if "@graph" in item and isinstance(item["@graph"], list):
                    queue.extend(item["@graph"])
                raw_type = item.get("@type")
                if isinstance(raw_type, list):
                    jsonld_types.update(str(t) for t in raw_type)
                elif raw_type:
                    jsonld_types.add(str(raw_type))
                if not headline and item.get("headline"):
                    headline = str(item["headline"]).strip()
                if not pub_date and item.get("datePublished"):
                    pub_date = str(item["datePublished"]).strip()
                if not publisher and isinstance(item.get("publisher"), dict):
                    pub_name = item["publisher"].get("name")
                    if pub_name:
                        publisher = str(pub_name).strip()
                if not jsonld_body and isinstance(item.get("articleBody"), str):
                    cand_jb = re.sub(r"\s+", " ", item["articleBody"]).strip()
                    if len(cand_jb) >= 80:
                        jsonld_body = cand_jb
                if not canonical_url and isinstance(item.get("mainEntityOfPage"), str):
                    canonical_url = urljoin(final_url, item["mainEntityOfPage"].strip())
                elif not canonical_url and isinstance(item.get("mainEntityOfPage"), dict):
                    m_id = item["mainEntityOfPage"].get("@id")
                    if m_id:
                        canonical_url = urljoin(final_url, str(m_id).strip())
        except Exception:
            continue

    if not publisher:
        publisher = _domain_to_publisher_name(final_url)

    return {
        "headline": headline,
        "h1_text": h1_text,
        "publisher": publisher,
        "publication_date": pub_date,
        "canonical_url": canonical_url,
        "og_type": og_type,
        "meta_description": meta_description,
        "jsonld_types": jsonld_types,
        "jsonld_body": jsonld_body,
    }


def extract_headline_from_url(url: str) -> str:
    """
    Extract a clean readable headline/topic string from an article URL slug
    without fabricating facts (handles NDTV `-123456`, TOI `articleshow/123.cms`,
    The Hindu `.ece`, BBC/Guardian/IE descriptive slugs).
    """
    parsed = urlparse((url or "").strip())
    segments = [s for s in parsed.path.split("/") if s]
    if not segments:
        return ""

    # Times of India / Economic Times put slug before /articleshow/<id>.cms
    candidate_seg = segments[-1]
    if len(segments) >= 3 and segments[-2].lower() in {"articleshow", "videoshow", "photostory"}:
        candidate_seg = segments[-3]
    elif candidate_seg.lower() in {"index.html", "index.htm", "amp", "amp_story"} and len(segments) >= 2:
        candidate_seg = segments[-2]

    # Strip known extensions & trailing publisher numeric/opaque IDs
    slug = re.sub(r"\.(?:html?|ece|cms|shtml|aspx?|php)$", "", candidate_seg, flags=re.IGNORECASE)
    slug = re.sub(r"-(?:\d{4,}|articleshow)$", "", slug, flags=re.IGNORECASE)
    slug = re.sub(r"[_+/]+", " ", slug)
    slug = re.sub(r"-+", " ", slug).strip()

    # Ignore pure opaque IDs (e.g., BBC cwx2e25pp62vo or bare numbers)
    words = [w for w in re.findall(r"[A-Za-z0-9']+", slug) if not (w.isdigit() and len(w) >= 6)]
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w) and len(w) >= 2]
    if len(alpha_words) < 3:
        return ""
    if len(alpha_words) == 1 or re.fullmatch(r"c[a-z0-9]{9,}", candidate_seg.lower()):
        return ""
    return " ".join(words[:16])


def _extract_with_newspaper3k(html_text: str, final_url: str) -> tuple[str, str]:
    """Optional `newspaper3k` HTML parser fallback when installed."""
    if importlib.util.find_spec("newspaper") is None:
        return "", ""
    try:
        from newspaper import Article  # type: ignore

        art = Article(url=final_url)
        art.set_html(html_text)
        art.parse()
        return (art.title or "").strip(), (art.text or "").strip()
    except Exception as exc:
        logger.debug("newspaper3k fallback failed for %s: %s", final_url, exc)
        return "", ""


def _extract_body_with_bs4(clean_soup: BeautifulSoup, publisher_domain: str, meta: dict[str, Any]) -> str:
    """
    Publisher-specific + semantic BeautifulSoup extraction fallback covering
    NDTV, Times of India, The Hindu, Indian Express, Hindustan Times, BBC, etc.
    """
    selectors: list[str] = []
    for dom, dom_selectors in PUBLISHER_BODY_SELECTORS.items():
        if publisher_domain == dom or publisher_domain.endswith(f".{dom}"):
            selectors.extend(dom_selectors)
            break
    selectors.extend(GENERIC_BODY_SELECTORS)

    best_text = ""
    for sel in selectors:
        try:
            containers = clean_soup.select(sel)
        except Exception:
            continue
        for container in containers:
            paragraphs = [
                p.get_text(" ", strip=True)
                for p in container.find_all("p")
                if len(p.get_text(" ", strip=True).split()) >= 5
            ]
            joined = re.sub(r"\s+", " ", " ".join(paragraphs)).strip()
            if len(joined) > len(best_text):
                best_text = joined
        if len(best_text) >= 120:
            return best_text

    if len(best_text) >= 40:
        return best_text

    jsonld_body = str(meta.get("jsonld_body") or "").strip()
    if len(jsonld_body) >= 40:
        return jsonld_body

    return ""


def _fetch_with_playwright(url: str, timeout_ms: int = 12000) -> str:
    """
    Optional JS-rendering fallback when Playwright is installed and an HTTP 200
    page returned an empty client-side shell. Never bypasses auth or CAPTCHAs.
    """
    if importlib.util.find_spec("playwright") is None:
        return ""
    try:
        safe_url = validate_public_url(url)
        from playwright.sync_api import sync_playwright  # type: ignore

        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=DEFAULT_HEADERS["User-Agent"])
                page.goto(safe_url, wait_until="domcontentloaded", timeout=timeout_ms)
                return page.content()
            finally:
                browser.close()
    except Exception as exc:
        logger.debug("Playwright fallback skipped/failed for %s: %s", url, exc)
        return ""


def _prune_non_article_dom(html_text: str) -> BeautifulSoup:
    """Strip navigation, ads, related-story modules, and scripts from HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form", "nav", "footer", "aside"]):
        tag.decompose()

    # Remove <header> unless it wraps the entire body/main article paragraphs
    for hdr in soup.find_all("header"):
        if len(hdr.find_all("p")) < 3:
            hdr.decompose()

    protected_tags = {"html", "body", "main"}
    for el in list(soup.find_all(True)):
        if el.attrs is None or el.name in protected_tags:
            continue
        attr_blob = " ".join(
            [
                str(el.get("id") or ""),
                " ".join(el.get("class") or []) if isinstance(el.get("class"), list) else str(el.get("class") or ""),
                str(el.get("data-testid") or ""),
                str(el.get("data-component") or ""),
                str(el.get("aria-label") or ""),
            ]
        )
        if attr_blob.strip() and NOISE_CONTAINER_RE.search(attr_blob):
            # Never prune the primary article body itself
            if el.name == "article" and len(el.find_all("p")) >= 3:
                continue
            if el.find("h1") and len(el.find_all("p")) >= 4:
                continue
            el.decompose()

    return soup


def _detect_listing_or_mixed_page(
    clean_soup: BeautifulSoup,
    meta: dict[str, Any],
    final_url: str,
) -> tuple[Optional[str], str]:
    """
    Detect whether the parsed HTML represents a listing/category page or a
    mixed multi-article hub rather than a single direct article.

    Returns ``(status_or_none, detail_message)``.
    """
    jsonld_types = {t.lower() for t in meta.get("jsonld_types", set())}
    og_type = str(meta.get("og_type") or "").lower()
    has_article_schema = bool(
        jsonld_types & {"newsarticle", "article", "reportagenewsarticle", "opinionnewsarticle", "blogposting"}
    )
    has_listing_schema = bool(jsonld_types & {"collectionpage", "searchresultspage", "itemlist"})

    # 1. Explicit listing schema without article schema
    if has_listing_schema and not has_article_schema:
        return "listing_page", LISTING_PAGE_WARNING

    # 2. Canonical URL or final URL indicates a listing/category page and metadata is not an article
    url_is_listing, _url_reason = classify_listing_url(final_url)
    canon_url = str(meta.get("canonical_url") or "")
    canon_is_listing = classify_listing_url(canon_url)[0] if canon_url.startswith("http") else False
    if (url_is_listing or canon_is_listing) and not has_article_schema and og_type != "article":
        return "listing_page", LISTING_PAGE_WARNING

    # 3. Multiple <article> cards in DOM (typical of news hubs, search pages, category feeds)
    article_tags = clean_soup.find_all("article")
    if len(article_tags) >= 3:
        art_word_counts = [len(a.get_text(" ", strip=True).split()) for a in article_tags]
        total_art_words = sum(art_word_counts)
        max_art_words = max(art_word_counts) if art_word_counts else 0
        # If no single <article> dominates (>= 65% of words and >= 150 words), it's a multi-article listing
        if max_art_words < 150 or (total_art_words > 0 and max_art_words / total_art_words < 0.65):
            if url_is_listing or canon_is_listing or og_type in {"", "website"}:
                return "listing_page", LISTING_PAGE_WARNING
            return "mixed_content", MIXED_CONTENT_WARNING

    # 4. Many linked story headline cards (<h2>/<h3> containing <a>) without a dominant article body
    root_container = clean_soup.find("main") or clean_soup.body or clean_soup
    linked_cards = 0
    seen_card_titles: set[str] = set()
    for heading in root_container.find_all(["h2", "h3"]):
        link = heading.find("a", href=True)
        if link:
            title_txt = link.get_text(" ", strip=True)
            if len(title_txt.split()) >= 4 and title_txt.lower() not in seen_card_titles:
                seen_card_titles.add(title_txt.lower())
                linked_cards += 1

    # Measure clean paragraph text outside linked card headings
    p_texts = [
        p.get_text(" ", strip=True)
        for p in root_container.find_all("p")
        if len(p.get_text(" ", strip=True).split()) >= 12
    ]
    long_p_words = sum(len(t.split()) for t in p_texts)

    if linked_cards >= 5 and (not has_article_schema and og_type != "article" or long_p_words < 120):
        if url_is_listing or canon_is_listing or og_type in {"", "website"}:
            return "listing_page", LISTING_PAGE_WARNING
        return "mixed_content", MIXED_CONTENT_WARNING

    return None, ""


def _isolate_single_article_html(clean_soup: BeautifulSoup) -> str:
    """
    When a clean single <article> tag holds substantial content, isolate it
    alongside <head> so Trafilatura excludes peripheral site widgets.
    """
    article_tags = clean_soup.find_all("article")
    substantive = [a for a in article_tags if len(a.get_text(" ", strip=True).split()) >= 60]
    if len(substantive) == 1:
        head_html = str(clean_soup.head) if clean_soup.head else ""
        return f"<html>{head_html}<body>{substantive[0]}</body></html>"
    return str(clean_soup)


def _body_matches_headline(headline: str, body: str, meta: dict[str, Any]) -> bool:
    """Validate that extracted body plausibly corresponds to the page's headline."""
    if not headline or not body:
        return True
    jsonld_types = {t.lower() for t in meta.get("jsonld_types", set())}
    if (
        meta.get("og_type") == "article"
        or bool(meta.get("publication_date"))
        or bool(jsonld_types & {"newsarticle", "article", "reportagenewsarticle", "opinionnewsarticle"})
    ):
        return True

    h_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", headline.lower())
        if len(tok) >= 4 and tok not in {"news", "latest", "world", "breaking", "update", "report"}
    }
    if len(h_tokens) < 3:
        return True

    body_lower = body.lower()
    matches = sum(1 for tok in h_tokens if tok in body_lower)
    return matches >= 1


def _looks_paywalled(html_text: str, extracted_body: str, http_status: Optional[int]) -> bool:
    """Heuristically identify paywalls or subscriber-only blocks."""
    if http_status in {401, 402, 403, 429, 451}:
        return True
    word_count = len(extracted_body.split())
    combined_lower = (extracted_body + "\n" + html_text[:40000]).lower()
    if word_count < 120 and any(marker in combined_lower for marker in PAYWALL_MARKERS):
        return True
    return False


def extract_article_from_html(
    html_text: str,
    *,
    input_url: str,
    resolved_url: str,
    final_url: str,
    is_google_news: bool = False,
    google_news_resolved: bool = True,
    http_status: int = 200,
) -> ExtractedArticle:
    """
    Extract and validate single-article body and metadata from raw HTML.

    Rejects listing/category pages, mixed multi-article pages, paywalls, and
    incomplete/empty extractions instead of returning noisy snippets.
    """
    meta = _extract_meta_from_soup(html_text, final_url)
    publisher_domain = (urlparse(final_url).hostname or "").lower().removeprefix("www.")
    canonical_url = str(meta.get("canonical_url") or "")

    clean_soup = _prune_non_article_dom(html_text)
    page_kind_err, page_kind_msg = _detect_listing_or_mixed_page(clean_soup, meta, final_url)
    if page_kind_err is not None:
        return ExtractedArticle(
            input_url=input_url,
            resolved_url=resolved_url,
            final_url=final_url,
            is_google_news=is_google_news,
            google_news_resolved=google_news_resolved,
            publisher=str(meta["publisher"]),
            publisher_domain=publisher_domain,
            headline=str(meta["headline"]),
            publication_date=str(meta["publication_date"]),
            article_text="",
            word_count=0,
            fetch_status=page_kind_err,
            extraction_status=page_kind_err,
            status_message=page_kind_msg,
            http_status=http_status,
            canonical_url=canonical_url,
            validation_note=page_kind_msg,
        )

    isolated_html = _isolate_single_article_html(clean_soup)

    extracted_doc: Any = None
    try:
        extracted_doc = trafilatura.bare_extraction(
            isolated_html,
            url=final_url,
            with_metadata=True,
            include_comments=False,
            include_links=False,
            favor_precision=True,
            deduplicate=True,
        )
    except Exception as exc:
        logger.warning("Trafilatura extraction error for %s: %s", final_url, exc)

    doc_dict: dict[str, Any] = {}
    if isinstance(extracted_doc, dict):
        doc_dict = extracted_doc
    elif extracted_doc is not None and hasattr(extracted_doc, "as_dict"):
        doc_dict = extracted_doc.as_dict()

    body = str(doc_dict.get("text") or "").strip()
    news_title = ""
    if len(body) < 80:
        news_title, news_body = _extract_with_newspaper3k(isolated_html, final_url)
        if len(news_body) > len(body):
            body = news_body
    if len(body) < 80:
        bs4_body = _extract_body_with_bs4(clean_soup, publisher_domain, meta)
        if len(bs4_body) > len(body):
            body = bs4_body

    headline = str(doc_dict.get("title") or news_title or meta["headline"] or meta["h1_text"] or "").strip()
    publisher = str(doc_dict.get("sitename") or meta["publisher"] or _domain_to_publisher_name(final_url)).strip()
    pub_date = str(doc_dict.get("date") or meta["publication_date"] or "").strip()

    if _looks_paywalled(html_text, body, http_status):
        return ExtractedArticle(
            input_url=input_url,
            resolved_url=resolved_url,
            final_url=final_url,
            is_google_news=is_google_news,
            google_news_resolved=google_news_resolved,
            publisher=publisher,
            publisher_domain=publisher_domain,
            headline=headline,
            publication_date=pub_date,
            article_text="",
            word_count=0,
            fetch_status="paywalled_or_blocked",
            extraction_status="paywall_detected",
            status_message="We couldn't access this article automatically. Please paste the article text below.",
            http_status=http_status,
            error_detail="Paywall or subscriber-only access restriction detected.",
            canonical_url=canonical_url,
        )

    # Last non-paywall metadata fallback if page provided headline + substantive meta description
    if (not body or len(body) < 40) and headline and len(str(meta.get("meta_description") or "").strip()) >= 50:
        body = str(meta["meta_description"]).strip()

    if not body or len(body) < 40:
        return ExtractedArticle(
            input_url=input_url,
            resolved_url=resolved_url,
            final_url=final_url,
            is_google_news=is_google_news,
            google_news_resolved=google_news_resolved,
            publisher=publisher,
            publisher_domain=publisher_domain,
            headline=headline,
            publication_date=pub_date,
            article_text="",
            word_count=0,
            fetch_status="empty_extraction",
            extraction_status="empty_body",
            status_message=(
                "No main article body could be extracted from this page (it may rely on client-side "
                "JavaScript rendering or lack a single article). Please paste a direct article text manually."
            ),
            http_status=http_status,
            canonical_url=canonical_url,
        )

    if not _body_matches_headline(headline, body, meta):
        return ExtractedArticle(
            input_url=input_url,
            resolved_url=resolved_url,
            final_url=final_url,
            is_google_news=is_google_news,
            google_news_resolved=google_news_resolved,
            publisher=publisher,
            publisher_domain=publisher_domain,
            headline=headline,
            publication_date=pub_date,
            article_text="",
            word_count=0,
            fetch_status="mixed_content",
            extraction_status="validation_failed",
            status_message=MIXED_CONTENT_WARNING,
            http_status=http_status,
            canonical_url=canonical_url,
            validation_note="Extracted text did not align with the page headline or article metadata.",
        )

    # Combine headline and body cleanly if body doesn't already open with headline
    if headline and body and not body.lower().startswith(headline.lower()[:40]):
        full_text = f"{headline}. {body}"
    else:
        full_text = body

    word_count = len(full_text.split())
    validation_note = "Validated single-article metadata (headline, publisher, canonical URL)."

    return ExtractedArticle(
        input_url=input_url,
        resolved_url=resolved_url,
        final_url=final_url,
        is_google_news=is_google_news,
        google_news_resolved=google_news_resolved,
        publisher=publisher,
        publisher_domain=publisher_domain,
        headline=headline,
        publication_date=pub_date,
        article_text=full_text,
        word_count=word_count,
        fetch_status="success",
        extraction_status="extracted",
        status_message="Article fetched and extracted successfully.",
        http_status=http_status,
        canonical_url=canonical_url,
        validation_note=validation_note,
    )


def fetch_and_extract_article(url: str) -> ExtractedArticle:
    """
    End-to-end URL workflow:
    1. Validate HTTP/HTTPS public URL (SSRF-safe).
    2. Detect & decode Google News URLs to original publisher URLs.
    3. Fetch HTML safely with redirect validation, timeouts, and size cap.
    4. Extract headline, publisher, publication date, and article body.
    """
    raw_url = (url or "").strip()
    is_gnews = is_google_news_url(raw_url)

    try:
        validated_url = validate_public_url(raw_url)
    except SSRFBlockedError as exc:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url="",
            final_url="",
            is_google_news=is_gnews,
            google_news_resolved=False,
            publisher="",
            publisher_domain="",
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="ssrf_blocked",
            extraction_status="blocked",
            status_message=str(exc),
            error_detail=str(exc),
        )
    except InvalidURLError as exc:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url="",
            final_url="",
            is_google_news=is_gnews,
            google_news_resolved=False,
            publisher="",
            publisher_domain="",
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="invalid_url",
            extraction_status="invalid",
            status_message=str(exc),
            error_detail=str(exc),
        )

    # Detect category / homepage / search-result / section listing URLs upfront
    is_listing_input, listing_reason = classify_listing_url(validated_url)
    if is_listing_input:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=validated_url,
            final_url=validated_url,
            is_google_news=is_gnews,
            google_news_resolved=False,
            publisher=_domain_to_publisher_name(validated_url),
            publisher_domain=(urlparse(validated_url).hostname or "").lower().removeprefix("www."),
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="listing_page",
            extraction_status="listing_page",
            status_message=LISTING_PAGE_WARNING,
            validation_note=listing_reason,
        )

    resolved_url = validated_url
    gnews_resolved = not is_gnews
    if is_gnews:
        ok, decoded_url, detail = resolve_google_news_url(validated_url)
        if not ok:
            return ExtractedArticle(
                input_url=raw_url,
                resolved_url="",
                final_url="",
                is_google_news=True,
                google_news_resolved=False,
                publisher="Google News (unresolved)",
                publisher_domain="news.google.com",
                headline="",
                publication_date="",
                article_text="",
                word_count=0,
                fetch_status="resolution_failed",
                extraction_status="unresolved",
                status_message=detail,
                error_detail=detail,
            )
        resolved_url = decoded_url
        gnews_resolved = True

        is_listing_resolved, resolved_reason = classify_listing_url(resolved_url)
        if is_listing_resolved:
            return ExtractedArticle(
                input_url=raw_url,
                resolved_url=resolved_url,
                final_url=resolved_url,
                is_google_news=True,
                google_news_resolved=True,
                publisher=_domain_to_publisher_name(resolved_url),
                publisher_domain=(urlparse(resolved_url).hostname or "").lower().removeprefix("www."),
                headline="",
                publication_date="",
                article_text="",
                word_count=0,
                fetch_status="listing_page",
                extraction_status="listing_page",
                status_message=LISTING_PAGE_WARNING,
                validation_note=resolved_reason,
            )

    pub_domain = (urlparse(resolved_url).hostname or "").lower().removeprefix("www.")
    pub_fallback = _domain_to_publisher_name(resolved_url)

    try:
        status_code, final_url, body_bytes, _ctype = safe_fetch_bytes(resolved_url)
    except SSRFBlockedError as exc:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=resolved_url,
            final_url="",
            is_google_news=is_gnews,
            google_news_resolved=gnews_resolved,
            publisher=pub_fallback,
            publisher_domain=pub_domain,
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="ssrf_blocked",
            extraction_status="blocked",
            status_message=str(exc),
            error_detail=str(exc),
        )
    except (InvalidURLError, ResponseTooLargeError) as exc:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=resolved_url,
            final_url=resolved_url,
            is_google_news=is_gnews,
            google_news_resolved=gnews_resolved,
            publisher=pub_fallback,
            publisher_domain=pub_domain,
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="unavailable",
            extraction_status="fetch_rejected",
            status_message=str(exc),
            error_detail=str(exc),
        )
    except requests.exceptions.Timeout as exc:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=resolved_url,
            final_url=resolved_url,
            is_google_news=is_gnews,
            google_news_resolved=gnews_resolved,
            publisher=pub_fallback,
            publisher_domain=pub_domain,
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="network_error",
            extraction_status="timeout",
            status_message="Timed out while fetching the article page.",
            error_detail=str(exc),
        )
    except requests.exceptions.RequestException as exc:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=resolved_url,
            final_url=resolved_url,
            is_google_news=is_gnews,
            google_news_resolved=gnews_resolved,
            publisher=pub_fallback,
            publisher_domain=pub_domain,
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="network_error",
            extraction_status="network_error",
            status_message=f"Network error while fetching the article: {exc}",
            error_detail=str(exc),
        )

    if status_code in {401, 402, 403, 429, 451}:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=resolved_url,
            final_url=final_url,
            is_google_news=is_gnews,
            google_news_resolved=gnews_resolved,
            publisher=_domain_to_publisher_name(final_url),
            publisher_domain=(urlparse(final_url).hostname or "").lower().removeprefix("www."),
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="paywalled_or_blocked",
            extraction_status="blocked_http",
            status_message="We couldn't access this article automatically. Please paste the article text below.",
            http_status=status_code,
            error_detail=f"Publisher returned HTTP {status_code} (access blocked, rate-limited, or paywalled).",
        )

    if status_code >= 400:
        return ExtractedArticle(
            input_url=raw_url,
            resolved_url=resolved_url,
            final_url=final_url,
            is_google_news=is_gnews,
            google_news_resolved=gnews_resolved,
            publisher=_domain_to_publisher_name(final_url),
            publisher_domain=(urlparse(final_url).hostname or "").lower().removeprefix("www."),
            headline="",
            publication_date="",
            article_text="",
            word_count=0,
            fetch_status="unavailable",
            extraction_status="http_error",
            status_message=f"Article unavailable (HTTP {status_code}).",
            http_status=status_code,
        )

    html_text = body_bytes.decode("utf-8", errors="replace")
    result = extract_article_from_html(
        html_text,
        input_url=raw_url,
        resolved_url=resolved_url,
        final_url=final_url,
        is_google_news=is_gnews,
        google_news_resolved=gnews_resolved,
        http_status=status_code,
    )
    if result.fetch_status == "empty_extraction":
        rendered_html = _fetch_with_playwright(final_url or resolved_url)
        if rendered_html:
            rendered_res = extract_article_from_html(
                rendered_html,
                input_url=raw_url,
                resolved_url=resolved_url,
                final_url=final_url,
                is_google_news=is_gnews,
                google_news_resolved=gnews_resolved,
                http_status=status_code,
            )
            if rendered_res.is_success:
                return rendered_res
    return result
