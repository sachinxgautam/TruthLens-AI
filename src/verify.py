"""
Evidence-Based News Verification Engine for TruthLens AI.

Workflow:
1. Optional URL ingestion (`verify_news_url`): validates URL, decodes Google News
   redirects, fetches HTML safely (SSRF-protected), and extracts headline, body,
   publisher, and publication date.
2. Claim extraction (`extract_key_claims`): identifies headline, named entities,
   locations, numbers, and salient claim keywords to generate diverse queries.
3. Authorized news search (`src/search_service.py`): retrieves actual news reports
   from Google Custom Search JSON API, SerpAPI, or official Google News RSS.
4. Credible publisher filtering & anti-syndication: excludes the submitted
   publisher itself, filters to established independent publishers & credible
   fact-checkers, and collapses copied/syndicated wire reprints.
5. Stance & evidence comparison: assigns one of four transparent outcomes:
   - REAL: At least one trusted, domain-verified publisher confirms the same
     central news claim with no strong unresolved contradiction.
   - FAKE: Credible, relevant sources explicitly fact-check or directly disprove
     the submitted central claim with no supporting evidence.
   - CONFLICTING REPORTS: Credible, relevant sources report materially
     contradictory facts about the same central claim.
   - UNVERIFIED: No trusted publisher provides sufficient evidence to confirm or
     disprove the claim (never marks news FAKE simply because results are missing).
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import urlparse

from dateutil import parser as date_parser

from src.search_service import (
    SearchHit,
    SearchProviderError,
    get_active_search_provider,
    search_news,
)
from src.url_extractor import (
    ExtractedArticle,
    extract_article_from_html,
    extract_headline_from_url,
    fetch_and_extract_article,
    is_google_news_url,
    resolve_google_news_url,
    safe_fetch_bytes,
)

logger = logging.getLogger(__name__)

STATUS_REAL = "REAL"
STATUS_FAKE = "FAKE"
STATUS_UNVERIFIED = "NOT VERIFIED"
STATUS_NOT_VERIFIED = STATUS_UNVERIFIED  # Backward-compatible alias
STATUS_CONFLICTING = "CONFLICTING REPORTS"

LABEL_SUPPORTS = "SUPPORTS"
LABEL_CONTRADICTS = "CONTRADICTS"
LABEL_IRRELEVANT = "IRRELEVANT"
LABEL_INSUFFICIENT = "INSUFFICIENT"

STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "could", "did", "do", "does",
    "doing", "don", "down", "during", "each", "few", "for", "from", "further",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself",
    "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "now", "of",
    "off", "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
    "over", "own", "same", "she", "should", "so", "some", "such", "than", "that",
    "the", "their", "theirs", "them", "themselves", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "you", "your", "yours", "yourself", "yourselves",
    "said", "says", "say", "told", "according", "amid", "report", "reports", "news",
    "breaking", "latest", "update", "updated", "video", "watch", "live",
    "despite", "face", "faces", "facing", "even", "still", "also", "many", "much",
    "new", "last", "next", "year", "years", "week", "weeks", "day", "days",
    "month", "months", "time", "back", "way", "part", "make", "made", "take", "took",
    "give", "gave", "keep", "kept", "put", "puts", "need", "needs", "want", "wants",
    "show", "shows", "several", "people", "including", "following", "around", "since",
    "among", "within", "across", "without", "may", "might", "must", "set", "get",
    "beneath", "underneath", "above", "behind", "inside", "outside", "toward",
    "towards", "beside", "besides", "alongside",
}

NON_ACTOR_NOUNS = {
    "global", "local", "national", "international", "delegates", "ministers",
    "officials", "lawmakers", "parliament", "congress", "senate", "experts",
    "scientists", "researchers", "workers", "residents", "citizens", "voters",
    "witnesses", "protesters", "leaders", "members", "police", "climate",
    "clean", "energy", "global", "federal", "central", "state", "public",
}

CREDIBLE_PUBLISHER_ALIASES: dict[str, str] = {
    "reuters": "Reuters",
    "reuters fact check": "Reuters Fact Check",
    "associated press": "Associated Press",
    "ap news": "Associated Press",
    "ap fact check": "AP Fact Check",
    "ap": "Associated Press",
    "bbc": "BBC News",
    "bbc news": "BBC News",
    "bbc world": "BBC News",
    "the hindu": "The Hindu",
    "the indian express": "The Indian Express",
    "indian express": "The Indian Express",
    "the new indian express": "The New Indian Express",
    "new indian express": "The New Indian Express",
    "ndtv": "NDTV",
    "ndtv profit": "NDTV",
    "moneycontrol": "Moneycontrol",
    "moneycontrol.com": "Moneycontrol",
    "the tribune": "The Tribune",
    "tribuneindia": "The Tribune",
    "tribune india": "The Tribune",
    "india today": "India Today",
    "theprint": "ThePrint",
    "the print": "ThePrint",
    "the financial express": "The Financial Express",
    "financial express": "The Financial Express",
    "news18": "News18",
    "cnn-news18": "News18",
    "firstpost": "Firstpost",
    "al jazeera": "Al Jazeera",
    "al jazeera english": "Al Jazeera",
    "the guardian": "The Guardian",
    "guardian": "The Guardian",
    "npr": "NPR",
    "bloomberg": "Bloomberg",
    "financial times": "Financial Times",
    "cnn": "CNN",
    "the new york times": "The New York Times",
    "new york times": "The New York Times",
    "nytimes": "The New York Times",
    "the washington post": "The Washington Post",
    "washington post": "The Washington Post",
    "abc news": "ABC News",
    "cbs news": "CBS News",
    "nbc news": "NBC News",
    "pbs": "PBS News",
    "pbs newshour": "PBS News",
    "deutsche welle": "Deutsche Welle",
    "dw": "Deutsche Welle",
    "france 24": "France 24",
    "afp": "AFP",
    "afp fact check": "AFP Fact Check",
    "cbc": "CBC News",
    "cbc news": "CBC News",
    "cnbc": "CNBC",
    "politico": "Politico",
    "axios": "Axios",
    "the wall street journal": "The Wall Street Journal",
    "wall street journal": "The Wall Street Journal",
    "wsj": "The Wall Street Journal",
    "usa today": "USA Today",
    "sky news": "Sky News",
    "the times of india": "The Times of India",
    "times of india": "The Times of India",
    "hindustan times": "Hindustan Times",
    "livemint": "Mint",
    "mint": "Mint",
    "the economic times": "The Economic Times",
    "economic times": "The Economic Times",
    "deccan herald": "Deccan Herald",
    "business standard": "Business Standard",
    "the telegraph": "The Telegraph",
    "the economist": "The Economist",
    "time": "TIME",
    "los angeles times": "Los Angeles Times",
    "forbes": "Forbes",
    "nikkei asia": "Nikkei Asia",
    "south china morning post": "South China Morning Post",
    "the globe and mail": "The Globe and Mail",
    "the sydney morning herald": "The Sydney Morning Herald",
    # Credible IFCN-aligned fact-checking outlets
    "snopes": "Snopes",
    "politifact": "PolitiFact",
    "factcheck.org": "FactCheck.org",
    "full fact": "Full Fact",
    "alt news": "Alt News",
    "boom": "BOOM Live",
    "boom live": "BOOM Live",
    "vishvas news": "Vishvas News",
    "factly": "Factly",
    "lead stories": "Lead Stories",
    # Credible Hindi & regional Indian publishers
    "aaj tak": "Aaj Tak",
    "abp news": "ABP News",
    "abp live": "ABP News",
    "dainik bhaskar": "Dainik Bhaskar",
    "amar ujala": "Amar Ujala",
    "navbharat times": "Navbharat Times",
    "ndtv india": "NDTV India",
    "bbc news hindi": "BBC News",
    "bbc hindi": "BBC News",
}

CREDIBLE_PUBLISHER_DOMAINS: dict[str, str] = {
    # Trusted Indian Publishers
    "ndtv.com": "NDTV",
    "newindianexpress.com": "The New Indian Express",
    "timesofindia.indiatimes.com": "The Times of India",
    "hindustantimes.com": "Hindustan Times",
    "livemint.com": "Mint",
    "moneycontrol.com": "Moneycontrol",
    "tribuneindia.com": "The Tribune",
    "thehindu.com": "The Hindu",
    "indianexpress.com": "The Indian Express",
    "indiatoday.in": "India Today",
    "theprint.in": "ThePrint",
    "business-standard.com": "Business Standard",
    "deccanherald.com": "Deccan Herald",
    "financialexpress.com": "The Financial Express",
    "news18.com": "News18",
    "firstpost.com": "Firstpost",
    # Trusted International Publishers
    "bbc.com": "BBC News",
    "bbc.co.uk": "BBC News",
    "reuters.com": "Reuters",
    "apnews.com": "Associated Press",
    "cnn.com": "CNN",
    "aljazeera.com": "Al Jazeera",
    "news.sky.com": "Sky News",
    "theguardian.com": "The Guardian",
    "france24.com": "France 24",
    "dw.com": "Deutsche Welle",
    # Additional established international outlets & IFCN fact-checkers
    "npr.org": "NPR",
    "bloomberg.com": "Bloomberg",
    "ft.com": "Financial Times",
    "nytimes.com": "The New York Times",
    "washingtonpost.com": "The Washington Post",
    "abcnews.go.com": "ABC News",
    "cbsnews.com": "CBS News",
    "nbcnews.com": "NBC News",
    "pbs.org": "PBS News",
    "cbc.ca": "CBC News",
    "cnbc.com": "CNBC",
    "politico.com": "Politico",
    "axios.com": "Axios",
    "wsj.com": "The Wall Street Journal",
    "usatoday.com": "USA Today",
    "economictimes.indiatimes.com": "The Economic Times",
    "economictimes.com": "The Economic Times",
    "timesofindia.com": "The Times of India",
    "telegraph.co.uk": "The Telegraph",
    "economist.com": "The Economist",
    "snopes.com": "Snopes",
    "politifact.com": "PolitiFact",
    "factcheck.org": "FactCheck.org",
    "fullfact.org": "Full Fact",
    "altnews.in": "Alt News",
    "boomlive.in": "BOOM Live",
    # Established Hindi outlets
    "aajtak.in": "Aaj Tak",
    "abplive.com": "ABP News",
    "bhaskar.com": "Dainik Bhaskar",
    "amarujala.com": "Amar Ujala",
    "navbharattimes.indiatimes.com": "Navbharat Times",
    "ndtv.in": "NDTV India",
}

SATIRE_DOMAINS: dict[str, str] = {
    "theonion.com": "The Onion",
    "babylonbee.com": "The Babylon Bee",
    "clickhole.com": "ClickHole",
    "waterfordwhispersnews.com": "Waterford Whispers News",
    "newsthump.com": "NewsThump",
    "fakingnews.firstpost.com": "Faking News",
    "fakingnews.com": "Faking News",
}

HINDI_STOPWORDS = {
    "है", "हैं", "था", "थी", "थे", "हो", "हुआ", "हुई", "हुए",
    "का", "की", "के", "को", "में", "पर", "से", "ने", "और", "या",
    "यह", "वह", "ये", "वे", "इस", "उस", "एक", "भी", "ही", "तो",
    "कहा", "बताया", "लिए", "गया", "गई", "गए", "कर", "रहा", "रही", "रहे",
    "नहीं", "क्या", "क्यों", "कब", "कैसे", "कि", "जो", "जब", "तब",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)\b[^>]*>.*?</(?:script|style)>", flags=re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _sanitize_user_input_text(raw: str, *, max_chars: int = 50_000) -> str:
    """Strip HTML/script payloads and control characters from untrusted user input."""
    text = str(raw or "")[:max_chars]
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]+", " ", text)
    return text.strip()

DIRECT_DEBUNK_CUES = (
    "debunks the claim",
    "debunk the claim",
    "debunks claim",
    "debunked the claim",
    "debunks",
    "debunked",
    "debunking",
    "debunk",
    "false claim",
    "falsehood",
    "false",
    "fake news",
    "fake claim",
    "fake",
    "hoax",
    "fabricated",
    "concocted",
    "not true",
    "untrue",
    "no truth",
    "baseless",
    "unfounded",
    "no evidence",
    "zero evidence",
    "without evidence",
    "lacks evidence",
    "unsubstantiated",
    "fact check",
    "fact-check",
    "factcheck",
    "misleading",
    "misinformation",
    "disinformation",
    "disinformation alert",
    "misattributed",
    "rejects the claim",
    "rejects claim",
    "rejected the claim",
    "dismisses the claim",
    "dismisses claim",
    "dismisses the viral claim",
    "dismissed the viral claim",
    "warns against",
    "clarifies that no",
    "fake claims",
    "false claims",
    "rubbishes",
    "busted",
    "satire",
    "parody",
    "scam",
    "altered",
    "doctored",
    "ai-generated",
    # Common Hindi debunk / fact-check cues
    "फर्जी",
    "झूठा",
    "झूठ",
    "अफवाह",
    "गलत दावा",
    "दावा गलत",
    "फैक्ट चेक",
    "तथ्य जांच",
    "भ्रामक",
    "निराधार",
    "बेबुनियाद",
    "खंडन",
)

DISPUTE_CUES = (
    "denies",
    "denied",
    "disputes",
    "disputed",
    "retracted",
    "contradicts",
    "contradicted",
    "refutes",
    "refuted",
)

CLAIM_REFUTATION_PHRASES = (
    "no evidence that",
    "not true that",
    "falsely claimed",
    "wrongly claimed",
    "incorrectly claimed",
    "never happened",
    "never took place",
    "never existed",
    "did not happen",
    "is not true",
    "are not true",
    "has not occurred",
    "no cyberattack",
    "no outage",
    "no breach",
    "not been crippled",
    "operating normally",
    "no announcement",
    "no rbi announcement",
    "no such announcement",
    "made no announcement",
    "has made no announcement",
    "did not announce",
    "never announced",
    "did not issue",
    "never issued",
    "not been issued",
)

HEADLINE_NEGATION_CUES = (
    "did not",
    "didn't",
    "never",
    "was not",
    "were not",
)

NEGATION_CUES = CLAIM_REFUTATION_PHRASES + HEADLINE_NEGATION_CUES

GENERIC_TOPIC_WORDS = {
    "india", "indian", "pakistan", "pakistani", "china", "chinese",
    "border", "borders", "civilian", "civilians", "firing", "fire", "fired",
    "kill", "killed", "kills", "killing", "death", "deaths", "dead", "died",
    "injure", "injured", "injury", "incident", "incidents", "clash", "clashes",
    "skirmish", "attack", "attacks", "attacked", "troop", "troops", "soldier",
    "soldiers", "army", "military", "force", "forces", "security", "police",
    "official", "officials", "authority", "authorities", "government",
    "minister", "tension", "tensions", "conflict", "war", "peace",
    "ceasefire", "situation", "area", "sector", "region", "zone", "nation",
    "national", "country", "international", "world", "global", "person",
    "people", "family", "families", "village", "villages", "city", "town",
    "state", "district", "local", "central", "federal", "agency", "claim",
    "claims", "claimed", "allege", "alleges", "alleged", "accuse", "accuses",
    "accused", "blame", "blames", "blamed", "statement", "confirm", "confirmed",
    "confirms", "announce", "announces", "announced", "report", "reports",
    "reported", "issue", "issues", "issued",
    "rise", "rises", "rising", "alert", "probe", "inquiry", "investigation",
    "talk", "talks", "meeting", "diplomatic", "tie", "ties", "relation",
    "relations", "history", "monitor", "evacuate", "evacuated", "protocol",
    "exchange", "cross", "heavy", "along", "night", "overnight", "morning",
    "evening", "today", "yesterday", "recent", "latest", "breaking",
    "viral", "check", "fact", "online", "social", "media",
}

COUNTRY_ACTORS = {
    "india", "indian", "pakistan", "pakistani", "china", "chinese",
    "russia", "russian", "ukraine", "ukrainian", "israel", "israeli",
    "iran", "iranian", "america", "american", "usa", "britain", "british",
    "england", "france", "french", "germany", "german", "japan", "japanese",
    "australia", "australian", "canada", "canadian",
}

KNOWN_SUBNATIONAL_PLACES = {
    "kashmir", "jammu", "ladakh", "punjab", "sindh", "balochistan", "khyber",
    "gujarat", "rajasthan", "manipur", "assam", "kerala", "maharashtra",
    "pahalgam", "poonch", "uri", "kupwara", "srinagar", "baramulla", "rajouri",
    "kathua", "samba", "aknoor", "akhnoor", "amritsar", "attari", "wagah",
    "ferozepur", "gurdaspur", "pathankot", "fazilka", "lahore", "karachi",
    "rawalpindi", "peshawar", "quetta", "sialkot", "sriharikota", "mumbai",
    "bengaluru", "chennai", "kolkata", "hyderabad", "ahmedabad", "gaza",
    "rafah", "kyiv", "crimea", "donbas", "tokyo", "london", "geneva",
    "new york", "california", "texas", "florida",
}

DIPLOMATIC_CAPITALS = {
    "new delhi", "delhi", "islamabad", "washington", "beijing", "moscow",
    "brussels", "paris", "berlin", "ottawa", "canberra",
}

NON_PLACE_WORDS = {
    "border", "sector", "region", "area", "zone", "province", "state",
    "district", "valley", "village", "city", "town", "incident", "clash",
    "firing", "talk", "talks", "police", "army", "forces", "troops",
    "ministry", "government", "times", "news", "post", "report", "today",
    "yesterday", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "january", "february", "march", "april", "may",
    "june", "july", "august", "september", "october", "november", "december",
}

ANTONYM_CLAIM_PAIRS = [
    ({"approved", "passed", "enacted", "confirmed", "signed"}, {"rejected", "blocked", "vetoed", "halted", "dismissed"}),
    ({"died", "dead", "killed", "passed away"}, {"alive", "survived", "unharmed"}),
    ({"resigned", "stepped down", "fired", "ousted"}, {"remains", "stays", "retained", "reappointed"}),
    ({"banned", "prohibited", "suspended"}, {"lifted", "allowed", "resumed", "reinstated"}),
    ({"arrested", "detained", "charged"}, {"released", "acquitted", "cleared"}),
    ({"lands", "landed", "landing", "succeeded", "succeeds", "touchdown"}, {"failed", "crashed", "aborted"}),
]

WIRE_SYNDICATION_TAG_RE = re.compile(
    r"(?:\((?:pti|ani|ians|reuters|ap|afp)\)|\|\s*(?:pti|ani|ians)\b|\b(?:with inputs from|source:)\s*(?:pti|ani|ians)\b)",
    flags=re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?(?!\w)")
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_EXPLICIT_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+(?:19|20)\d{2}"
    r"|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}-\d{2}-\d{2})\b",
    flags=re.IGNORECASE,
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_ENTITY_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9''-]+(?:\s+(?:of|the|and|for|on|in)\s+[A-Z][a-zA-Z0-9''-]+|\s+[A-Z][a-zA-Z0-9''-]+){0,3}|[A-Z]{2,6})\b"
)
_LOCATION_PREPOSITION_RE = re.compile(
    r"\b(?:in|at|from|near|across|along)\s+([A-Z][a-zA-Z''-]+(?:\s+[A-Z][a-zA-Z''-]+)?)\b"
)
_LOCATION_MODIFIER_RE = re.compile(
    r"\b([A-Z][a-zA-Z''-]+)\s+(?:border|sector|province|state|region|district|valley|city|town|village|corridor|front|coast|port|airport)\b"
)
_ATTRIBUTION_ACTION_RE = re.compile(
    r"(?:^|[\s,;:(])([A-Za-z][A-Za-z'-]+(?:\s+(?:troops|forces|army|rangers|military|security|police|bsf))?)\s+"
    r"(?:had\s+)?(?:opened\s+fire\s+first|opening\s+fire\s+first|fired\s+first|initiated\s+(?:the\s+)?firing|started\s+(?:the\s+)?firing)\b",
    flags=re.IGNORECASE,
)

INDIA_CONTEXT_CUES = {
    "india", "indian", "delhi", "new delhi", "mumbai", "bengaluru", "chennai",
    "kolkata", "hyderabad", "kerala", "maharashtra", "gujarat", "punjab",
    "kashmir", "pakistan", "pakistani", "bsf", "loc", "parliament",
    "lok sabha", "rajya sabha", "rbi", "sebi", "isro", "rupee", "rupees", "crore", "modi",
    "uddhav", "thackeray", "ncp", "sena", "the hindu", "times of india",
    "ndtv", "indian express", "deccan herald", "moneycontrol", "tribune",
    "economic times",
}


@dataclass
class ExtractedClaims:
    """Important headline, entities, locations, numbers, and search queries."""

    headline: str
    entities: list[str]
    locations: list[str]
    numbers: list[str]
    keywords: list[str]
    search_queries: list[str]
    event_years: list[str] = field(default_factory=list)
    event_date: Optional[str] = None
    specific_locations: list[str] = field(default_factory=list)
    is_meta_debunk_input: bool = False


@dataclass
class ClassifiedCandidate:
    """Audit record for how an individual search hit was classified."""

    source_name: str
    headline: str
    label: str  # "SUPPORTS" | "CONTRADICTS" | "IRRELEVANT" | "INSUFFICIENT"
    reason: str
    published_date: str = ""
    url: str = ""


@dataclass
class MatchedSource:
    """One credible independent news report matched during verification."""

    source_name: str
    headline: str
    published_date: str
    url: str
    summary: str
    stance: str  # "Supports" | "Contradicts"
    overlap_score: float
    matched_terms: list[str] = field(default_factory=list)
    is_conflict: bool = False
    is_direct_debunk: bool = False
    conflict_reason: str = ""
    classification_label: str = LABEL_SUPPORTS
    evidence_strength: float = 1.0
    is_wire_syndicated: bool = False
    body_verified: bool = False


@dataclass
class VerificationResult:
    """Complete evidence-based verification result returned to the UI."""

    status: str  # "REAL" | "FAKE" | "NOT VERIFIED" | "CONFLICTING REPORTS"
    short_explanation: str
    matching_sources: list[MatchedSource]
    supporting_count: int
    contradicting_count: int
    independent_source_count: int
    syndicated_collapsed_count: int
    total_candidates_checked: int
    extracted_claims: ExtractedClaims
    matching_details: str
    differences_summary: str
    date_summary: str
    search_provider: str
    extracted_article: Optional[ExtractedArticle] = None
    search_error: Optional[str] = None
    verification_completed: bool = True
    irrelevant_count: int = 0
    insufficient_count: int = 0
    classified_candidates: list[ClassifiedCandidate] = field(default_factory=list)
    excluded_count: int = 0
    supporting_strength: float = 0.0
    contradicting_strength: float = 0.0


def _extract_specific_locations(text: str) -> list[str]:
    """
    Extract normalized specific sub-national place names (states, regions, cities,
    border sectors) while excluding country-level actors like India or Pakistan.
    """
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_place: str) -> None:
        cleaned = re.sub(r"\s+", " ", (raw_place or "").strip(" ,.;:!?")).strip()
        if not cleaned:
            return
        words = cleaned.split()
        while words and words[-1].lower() in NON_PLACE_WORDS:
            words.pop()
        if not words:
            return
        cleaned = " ".join(words)
        low = cleaned.lower()
        if low in COUNTRY_ACTORS or low in STOPWORDS or len(low) <= 2:
            return
        if low not in seen:
            seen.add(low)
            found.append(low)

    for match in _LOCATION_PREPOSITION_RE.findall(text or ""):
        _add(match)
    for match in _LOCATION_MODIFIER_RE.findall(text or ""):
        _add(match)

    low_text = (text or "").lower()
    for place in KNOWN_SUBNATIONAL_PLACES:
        if re.search(rf"\b{re.escape(place)}\b", low_text):
            _add(place)

    return found


def _unwrap_meta_claim(headline: str) -> tuple[str, bool]:
    """
    If a headline wraps an underlying factual claim inside a fact-check/debunk frame
    (e.g., "Claim that X is fake: PIB" or "PIB debunks claim that X"), extract the
    underlying claim X so fact-checking sources are evaluated against the actual
    central claim rather than treated as agreeing with the "is fake" wrapper.

    Returns ``(unwrapped_claim, was_unwrapped)``.
    """
    text = re.sub(r"\s+", " ", (headline or "").strip())
    if not text:
        return "", False

    # Strip leading "Fact Check:" / "Reality Check:" prefix if present
    prefix_match = re.match(
        r"^(?:fact[- ]?check|reality[- ]?check)\s*[:|\-|—–]\s*(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if prefix_match:
        inner = prefix_match.group(1).strip()
        if len(inner.split()) >= 4:
            text = inner

    patterns = (
        re.compile(
            r"^(?:viral\s+)?claims?\s+(?:that|about|of)\s+(.+?)\s+(?:is|are)\s+"
            r"(?:fake|false|baseless|untrue|misleading|hoax|fabricated|misinformation|not true|debunked)"
            r"(?:\s*[:|\-|—–].*)?$",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"^(?:[A-Z][A-Za-z.&\s]{1,28}?)\s+"
            r"(?:debunks?|refutes?|dismisses?|rejects?|busts?)\s+"
            r"(?:viral\s+|fake\s+|false\s+)?(?:claims?|rumours?|rumors?|reports?|news)\s+"
            r"(?:that|about|of)\s+(.+?)(?:\s*[|\-—–]\s*[A-Za-z\s]+)?$",
            flags=re.IGNORECASE,
        ),
        re.compile(
            r"^(?:viral\s+(?:video|post|message|claim)\s+claiming\s+)(.+?)\s+(?:is|are)\s+"
            r"(?:fake|false|hoax|fabricated|misleading).*$",
            flags=re.IGNORECASE,
        ),
    )
    for pat in patterns:
        m = pat.match(text)
        if m:
            candidate = m.group(1).strip(" '\"")
            if len(candidate.split()) >= 4:
                return candidate, True

    # Question-and-verdict or separator-and-verdict fact-check frames, e.g.:
    #   "New Rs 1,000 note with temple design? PIB Fact Check debunks viral claim"
    #   "New Rs 1,000 note image goes viral, PIB Fact Check reveals the truth"
    verdict_cue_re = re.compile(
        r"\b(?:debunks?|refutes?|dismisses?|rejects?|busts?|fake|false|hoax|fabricated|"
        r"baseless|misleading|misinformation|disinformation|fact[- ]?check|untrue|not true|"
        r"no announcement|warns against|reveals? (?:the )?truth|here'?s (?:the )?truth|"
        r"know the truth|clarifies?)\b",
        flags=re.IGNORECASE,
    )
    q_match = re.match(r"^(.+?)\?\s*(.+)$", text)
    if q_match and verdict_cue_re.search(q_match.group(2)):
        lhs = re.sub(
            r"\s+(?:goes viral|going viral|is viral)\s*$",
            "",
            q_match.group(1).strip(" '\""),
            flags=re.IGNORECASE,
        ).strip()
        if len(lhs.split()) >= 4:
            return lhs, True

    sep_match = re.match(
        r"^(.+?)\s*(?:,|—|–|:|-|\|)\s*"
        r"((?:[A-Z][A-Za-z.&\s]{1,35}\s+)?"
        r"(?:fact[- ]?check\b.*|debunks?\b.*|dismisses?\b.*|refutes?\b.*|rejects?\b.*|"
        r"warns?\b.*|reveals? (?:the )?truth.*|clarifies?.*))$",
        text,
        flags=re.IGNORECASE,
    )
    if sep_match and verdict_cue_re.search(sep_match.group(2)):
        lhs = re.sub(
            r"\s+(?:goes viral|going viral|is viral)\s*$",
            "",
            sep_match.group(1).strip(" '\""),
            flags=re.IGNORECASE,
        ).strip()
        if len(lhs.split()) >= 4:
            return lhs, True

    lead_false_match = re.match(
        r"^(?:fake|false|fabricated|misleading|baseless|untrue)\s+"
        r"(?:claims?|news|rumours?|rumors?|posts?|videos?|reports?)\s+"
        r"(?:that|about|of|on)\s+(.+)$",
        text,
        flags=re.IGNORECASE,
    )
    if lead_false_match:
        inner_claim = lead_false_match.group(1).strip(" '\"")
        if len(inner_claim.split()) >= 4:
            return inner_claim, True

    return headline, False


def extract_key_claims(
    raw_text: str,
    *,
    explicit_headline: str = "",
    event_date_hint: str = "",
) -> ExtractedClaims:
    """
    Extract the headline, named entities/names, locations, event year/date,
    numbers, and top claim keywords, and build 2-3 diverse search queries.
    """
    text = (raw_text or "").strip()
    if not text and not explicit_headline:
        return ExtractedClaims("", [], [], [], [], [])

    if explicit_headline.strip():
        headline = explicit_headline.strip()
    else:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        first_block = lines[0] if lines else text
        first_sentence = re.split(r"(?<=[.!?])\s+", first_block)[0].strip()
        headline = first_sentence if len(first_sentence.split()) >= 4 else first_block
    headline = re.sub(r"^(?:video|watch|live|explained|photos?|in pics)\s*[|:\-—–]\s*", "", headline, flags=re.IGNORECASE).strip()
    headline = re.sub(r"\s+[-|—–]\s+[A-Z][\w\s.&']{1,35}$", "", headline).strip()

    unwrapped_claim, was_unwrapped = _unwrap_meta_claim(headline)
    if was_unwrapped:
        headline = unwrapped_claim
        sample_window = unwrapped_claim
    else:
        sample_window = (headline + ". " + text[:1500]).strip()
    raw_entities = _ENTITY_PHRASE_RE.findall(sample_window)
    entities: list[str] = []
    seen_ent: set[str] = set()
    skip_caps = {
        "The", "A", "An", "In", "On", "At", "To", "For", "From", "By", "With",
        "Breaking", "Update", "Exclusive", "Report", "Video", "Watch", "Read",
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
    }
    for ent in raw_entities:
        ent_clean = ent.strip()
        if not ent_clean or ent_clean in skip_caps or len(ent_clean) < 2:
            continue
        low = ent_clean.lower()
        # Preserve all-caps organization acronyms like "WHO", "US", "UN"
        if (low in STOPWORDS and not ent_clean.isupper()) or low in seen_ent:
            continue
        seen_ent.add(low)
        entities.append(ent_clean)
        if len(entities) >= 12:
            break

    locations: list[str] = []
    seen_loc: set[str] = set()
    for loc in _LOCATION_PREPOSITION_RE.findall(sample_window):
        loc_clean = loc.strip()
        if loc_clean and loc_clean.lower() not in seen_loc and loc_clean not in skip_caps:
            seen_loc.add(loc_clean.lower())
            locations.append(loc_clean)

    # Extract specific sub-national places from headline + lead paragraph
    specific_locations = _extract_specific_locations((headline + " " + text[:500]).strip())

    # Event year & explicit date detection (prefer headline/lead, then article metadata date)
    headline_years = _YEAR_RE.findall(headline)
    lead_years = _YEAR_RE.findall(text[:600])
    event_years = list(dict.fromkeys(headline_years or lead_years))

    parsed_event_dt: Optional[datetime] = None
    if event_date_hint:
        parsed_event_dt = _parse_date_safe(event_date_hint)
    if parsed_event_dt is None:
        explicit_date_match = _EXPLICIT_DATE_RE.search(headline + " " + text[:400])
        if explicit_date_match:
            parsed_event_dt = _parse_date_safe(explicit_date_match.group(0))

    event_date_str: Optional[str] = None
    if parsed_event_dt is not None:
        event_date_str = parsed_event_dt.strftime("%Y-%m-%d")
        if not event_years:
            event_years = [str(parsed_event_dt.year)]

    norm_sample = re.sub(r"(?<=\d),(?=\d{3}\b)", "", sample_window)
    norm_headline_for_q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", headline)
    numbers = list(dict.fromkeys(_NUMBER_RE.findall(norm_sample)))[:8]

    tokens_ordered = re.findall(r"(?:[\u0900-\u097F]+|[A-Za-z0-9''-]+)", norm_sample.lower())
    keywords: list[str] = []
    seen_kw: set[str] = set()
    for tok in tokens_ordered:
        tok_clean = tok.strip("'-")
        if _DEVANAGARI_RE.search(tok_clean):
            if len(tok_clean) < 2 or tok_clean in HINDI_STOPWORDS or tok_clean in seen_kw:
                continue
        else:
            if len(tok_clean) <= 2 or tok_clean in STOPWORDS or tok_clean in seen_kw:
                continue
        seen_kw.add(tok_clean)
        keywords.append(tok_clean)
        if len(keywords) >= 18:
            break

    queries: list[str] = []
    headline_words = [
        w.strip(".,!?;:।")
        for w in re.findall(r"(?:[\u0900-\u097F]+|[A-Za-z0-9.''%-]+)", norm_headline_for_q)
        if w.strip(".,!?;:।")
    ]
    primary_q = " ".join(headline_words[:12]).strip()
    if primary_q:
        queries.append(primary_q)

    # Secondary query: entities + top event keywords (catches alternative headline wording)
    ent_terms = " ".join(entities[:4])
    extra_kw = [k for k in keywords[:8] if k not in ent_terms.lower()]
    secondary_q = " ".join([ent_terms] + extra_kw[:5]).strip()
    if secondary_q and len(secondary_q.split()) >= 3 and secondary_q.lower() != primary_q.lower():
        queries.append(secondary_q)

    # Fact-check / clarification query: when input had a debunk/fact-check frame or is a short claim
    # whose 3rd broad query would otherwise just repeat the headline, search with "fake fact check"
    # so official clarifications (e.g. RBI/PIB/fact-check outlets) are always retrieved alongside straight news.
    if (was_unwrapped or len(headline_words) <= 9) and keywords:
        fc_q = " ".join(keywords[:4] + ["fake", "fact check"]).strip()
        if fc_q.lower() not in {q.lower() for q in queries}:
            queries.append(fc_q)
    elif len(keywords) >= 5:
        head_kw = keywords[:2]
        tail_kw = [k for k in keywords[2:] if k not in head_kw][-4:]
        broad_q = " ".join(head_kw + tail_kw).strip()
        if broad_q and broad_q.lower() not in {q.lower() for q in queries}:
            queries.append(broad_q)

    return ExtractedClaims(
        headline=headline,
        entities=entities,
        locations=locations,
        numbers=numbers,
        keywords=keywords,
        search_queries=queries,
        event_years=event_years,
        event_date=event_date_str,
        specific_locations=specific_locations,
        is_meta_debunk_input=was_unwrapped,
    )


def _match_trusted_domain(source_url: str) -> Optional[str]:
    """Return canonical publisher name if `source_url` host is in the trusted allowlist."""
    if not source_url or not source_url.strip():
        return None
    host = (urlparse(source_url.strip()).hostname or "").lower().removeprefix("www.")
    if not host:
        return None
    for dom, canonical in CREDIBLE_PUBLISHER_DOMAINS.items():
        if host == dom or host.endswith(f".{dom}"):
            return canonical
    return None


def _is_google_news_host(source_url: str) -> bool:
    host = (urlparse((source_url or "").strip()).hostname or "").lower().removeprefix("www.")
    return host == "news.google.com" or host.endswith(".news.google.com")


def canonicalize_credible_publisher(
    source_name: str,
    source_url: str = "",
) -> Optional[str]:
    """
    Validate that the publisher belongs to the trusted allowlist.

    When `source_url` specifies an actual publisher domain (i.e., not a bare
    Google News redirector), the domain MUST match `CREDIBLE_PUBLISHER_DOMAINS`
    so spoofed/fake domains using a famous name are rejected.
    """
    name_clean = re.sub(r"\s+", " ", (source_name or "").strip()).lower()
    alias_canonical: Optional[str] = CREDIBLE_PUBLISHER_ALIASES.get(name_clean)
    if alias_canonical is None:
        for alias, canonical in CREDIBLE_PUBLISHER_ALIASES.items():
            if len(alias) >= 4 and (
                name_clean.startswith(alias + " ") or name_clean.endswith(" " + alias)
            ):
                alias_canonical = canonical
                break

    if source_url and source_url.strip() and not _is_google_news_host(source_url):
        domain_canonical = _match_trusted_domain(source_url)
        if domain_canonical is None:
            # Strict domain validation: never trust an unallowlisted or spoofed domain
            return None
        if alias_canonical and (
            alias_canonical == domain_canonical
            or alias_canonical.startswith(domain_canonical)
            or domain_canonical.startswith(alias_canonical)
        ):
            return alias_canonical
        return domain_canonical

    return alias_canonical


_OPINION_URL_RE = re.compile(
    r"/(?:opinion|opinions|editorial|editorials|commentisfree|columns?|blogs?|letters?|op-ed|viewpoint)/",
    flags=re.IGNORECASE,
)
_OPINION_TITLE_RE = re.compile(
    r"(?:^\s*(?:opinion|editorial|commentary|op-ed|op ed|column|viewpoint|guest essay|letters?\s+to\s+the\s+editor)\s*[:|\-|—|–]"
    r"|[|\-—–]\s*(?:opinion|editorial|commentary|op-ed)\s*$)",
    flags=re.IGNORECASE,
)


def _is_opinion_or_editorial(title: str, url: str = "", snippet: str = "") -> bool:
    """Reject opinion columns, editorials, and blogs from factual verification."""
    if url and _OPINION_URL_RE.search(url):
        return True
    if _OPINION_TITLE_RE.search(title or ""):
        return True
    if re.match(r"^\s*(?:opinion|editorial|op-ed)\s*:", snippet or "", flags=re.IGNORECASE):
        return True
    return False


def _normalize_publisher_token(name: str) -> str:
    s = re.sub(r"^the\s+", "", (name or "").lower().strip())
    return re.sub(r"[^a-z0-9]", "", s)


def _matches_excluded_publisher(
    canonical_pub: str,
    publisher_url: str,
    exclude_publisher: str,
    exclude_domain: str,
) -> bool:
    """Prevent the submitted article's own publisher from counting as independent evidence."""
    if exclude_publisher:
        excl_canon = canonicalize_credible_publisher(exclude_publisher, "") or exclude_publisher
        if _normalize_publisher_token(canonical_pub) == _normalize_publisher_token(excl_canon):
            return True
    if exclude_domain and publisher_url:
        cand_host = (urlparse(publisher_url).hostname or "").lower().removeprefix("www.")
        excl_host = exclude_domain.lower().removeprefix("www.")
        if cand_host and excl_host and (cand_host == excl_host or cand_host.endswith(f".{excl_host}")):
            return True
    return False


def _light_stem(tok: str) -> str:
    """Lightweight suffix normalization so verb tenses and plurals align safely."""
    if len(tok) <= 3 or not tok.isascii():
        return tok
    stem = tok
    if tok.endswith("ies") and len(tok) > 4:
        stem = tok[:-3] + "y"
    elif tok.endswith("ing") and len(tok) >= 6:
        stem = tok[:-3]
    elif tok.endswith("ed") and len(tok) >= 5:
        stem = tok[:-2]
    elif tok.endswith(("shes", "ches", "xes", "zes", "sses")) and len(tok) >= 5:
        stem = tok[:-2]
    elif tok.endswith("s") and not tok.endswith("ss") and len(tok) > 4:
        stem = tok[:-1]
    elif tok.endswith("e") and len(tok) >= 5 and not tok.endswith("ee"):
        stem = tok[:-1]
    return tok if stem in STOPWORDS else stem


def _content_tokens(text: str, *, include_acronyms: bool = True) -> set[str]:
    normalized = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")
    normalized = re.sub(r"\bcyber[\s-]+attack\b", "cyberattack", normalized, flags=re.IGNORECASE)
    raw_words = re.findall(r"(?:[\u0900-\u097F]+|[A-Za-z0-9]+)", normalized)
    tokens: set[str] = set()
    for w in raw_words:
        if _DEVANAGARI_RE.search(w):
            if len(w) >= 2 and w not in HINDI_STOPWORDS:
                tokens.add(w)
            continue
        low = w.lower()
        if low == "pak":
            low = "pakistan"
        if include_acronyms and w.isupper() and len(w) >= 2:
            tokens.add(f"acr_{low}")
            continue
        if len(low) <= 2 or low in STOPWORDS:
            continue
        stemmed = _light_stem(low)
        if stemmed not in STOPWORDS:
            tokens.add(stemmed)
    return tokens


def _fuzzy_align_candidate_tokens(
    target_tokens: set[str], cand_tokens: set[str]
) -> set[str]:
    """Augment candidate token set with close typo matches (e.g. Chandrayan -> Chandrayaan)."""
    if not target_tokens or not cand_tokens:
        return cand_tokens
    augmented = set(cand_tokens)
    missing_targets = [
        t for t in target_tokens
        if t not in cand_tokens and len(t) >= 6 and t.isascii() and t.isalpha()
    ]
    if not missing_targets:
        return augmented
    cand_alpha = [
        c for c in cand_tokens
        if len(c) >= 6 and c.isascii() and c.isalpha()
    ]
    for tgt in missing_targets:
        for cand in cand_alpha:
            if tgt[0] == cand[0] and abs(len(tgt) - len(cand)) <= 2:
                if SequenceMatcher(None, tgt, cand).ratio() >= 0.84:
                    augmented.add(tgt)
                    break
    return augmented


def _strip_rss_publisher_suffix(title: str) -> str:
    return re.sub(r"\s+-\s+[^-]+$", "", (title or "").strip()).strip()


def _extract_wire_agency(raw_title: str, snippet: str = "") -> Optional[str]:
    match = WIRE_SYNDICATION_TAG_RE.search(f"{raw_title} {snippet}")
    if not match:
        return None
    agency = re.findall(r"(pti|ani|ians|reuters|ap|afp)", match.group(0), flags=re.IGNORECASE)
    return agency[0].lower() if agency else None


def _is_syndicated_copy(
    clean_title: str,
    existing_entries: list[tuple[str, Optional[str]]],
    raw_title: str = "",
    cand_snippet: str = "",
) -> bool:
    """
    Detect copied or syndicated wire reprints so identical stories published
    across outlets are not double-counted as independent confirmation.
    """
    norm_cand = _NON_ALNUM_RE.sub(" ", clean_title.lower()).strip()
    norm_cand = re.sub(r"\s+", " ", norm_cand)
    cand_tokens = _content_tokens(clean_title)
    cand_wire = _extract_wire_agency(raw_title or clean_title, cand_snippet)

    for prev, prev_wire in existing_entries:
        norm_prev = _NON_ALNUM_RE.sub(" ", prev.lower()).strip()
        norm_prev = re.sub(r"\s+", " ", norm_prev)
        if not norm_prev:
            continue
        seq_ratio = SequenceMatcher(None, norm_cand, norm_prev).ratio()
        if seq_ratio >= 0.90:
            return True

        prev_tokens = _content_tokens(prev)
        if cand_tokens and prev_tokens:
            jaccard = len(cand_tokens & prev_tokens) / len(cand_tokens | prev_tokens)
            if jaccard >= 0.88:
                return True
            if cand_wire and prev_wire and cand_wire == prev_wire and jaccard >= 0.58:
                return True
            if cand_wire and (seq_ratio >= 0.84 or jaccard >= 0.78):
                return True
    return False


def _normalize_actor_side(raw_actor: str) -> str:
    low = (raw_actor or "").lower().strip()
    if any(w in low for w in ("india", "indian", "bsf")):
        return "india"
    if any(w in low for w in ("pakistan", "pakistani", "rangers")):
        return "pakistan"
    if any(w in low for w in ("china", "chinese", "pla")):
        return "china"
    return " ".join(sorted(_content_tokens(low)))


def _has_debunk_polarity(text: str) -> bool:
    """Return True if text explicitly asserts a debunk, falsehood, or fact-check refutation."""
    low = (text or "").lower()
    return any(re.search(rf"\b{re.escape(cue)}\b", low) for cue in DIRECT_DEBUNK_CUES)


def _detect_stance_and_conflict(
    claims: ExtractedClaims,
    input_text: str,
    cand_title: str,
    cand_snippet: str = "",
    *,
    cand_body: str = "",
) -> tuple[bool, bool, str]:
    """
    Inspect candidate headline, description, and extracted excerpt for semantic
    claim polarity (SUPPORTS vs. CONTRADICTS / direct debunk / negation).

    Preserves the original submitted claim's headline separately so retrieved
    debunk/fact-check framing is never suppressed by background body wording, while
    avoiding false positives from conversational negations ("was not", "never")
    inside long background paragraphs.

    Returns ``(is_conflict, is_direct_debunk, reason)``.
    """
    cand_head_desc = f"{cand_title} {cand_snippet}".lower()
    cand_all = f"{cand_title} {cand_snippet} {cand_body}".lower()
    headline_lower = (claims.headline or "").lower()
    is_meta_debunk = getattr(claims, "is_meta_debunk_input", False)
    comparison_input_lower = headline_lower if is_meta_debunk else (headline_lower + " " + input_text).lower()

    # 1. Semantic debunk / fact-check / misinformation polarity check across full text:
    # A retrieved debunking/fact-check source must NEVER count as SUPPORTS unless the
    # exact phrase was legitimately part of an affirmative (non-meta-debunk) headline itself.
    for cue in DIRECT_DEBUNK_CUES:
        pattern = rf"\b{re.escape(cue)}\b"
        if not is_meta_debunk and re.search(pattern, headline_lower):
            continue
        if re.search(pattern, cand_all):
            return True, True, f"Explicitly debunks or refutes the claim ('{cue}')."

    for phrase in CLAIM_REFUTATION_PHRASES:
        pattern = rf"\b{re.escape(phrase)}\b"
        if not is_meta_debunk and re.search(pattern, headline_lower):
            continue
        if re.search(pattern, cand_all):
            return True, True, f"Directly refutes the central claim ('{phrase}')."

    # Actor reversal on attribution claims (e.g., who opened fire first)
    orig_attr = _ATTRIBUTION_ACTION_RE.search(claims.headline or input_text[:300])
    cand_attr = _ATTRIBUTION_ACTION_RE.search(f"{cand_title} {cand_snippet}")
    if orig_attr and cand_attr:
        orig_side = _normalize_actor_side(orig_attr.group(1))
        cand_side = _normalize_actor_side(cand_attr.group(1))
        if orig_side and cand_side and orig_side != cand_side:
            return (
                True,
                False,
                f"Attributes initiating action to a different side ('{cand_attr.group(1).strip()}' vs '{orig_attr.group(1).strip()}').",
            )

    # 2. Headline-level negations & dispute cues (scoped to headline/description, not body prose)
    for neg in HEADLINE_NEGATION_CUES:
        neg_pat = rf"\b{re.escape(neg)}\b"
        if re.search(neg_pat, cand_head_desc) and not re.search(neg_pat, comparison_input_lower):
            return True, False, f"Directly negates the central claim ('{neg}')."

    dispute_groups = (
        ("deny", "denies", "denied", "denying"),
        ("dispute", "disputes", "disputed", "disputing"),
        ("retract", "retracts", "retracted"),
        ("contradict", "contradicts", "contradicted", "contradicting"),
        ("refute", "refutes", "refuted", "refuting"),
    )
    for group in dispute_groups:
        cand_hit = next((w for w in group if re.search(rf"\b{re.escape(w)}\b", cand_head_desc)), None)
        if cand_hit and not any(re.search(rf"\b{re.escape(w)}\b", comparison_input_lower) for w in group):
            return True, False, f"Reports denial or dispute ('{cand_hit}')."

    # Compare headline action antonyms only on core headlines, not arbitrary body text
    cand_words = set(re.findall(r"[a-z]+", cand_title.lower()))
    headline_words = set(re.findall(r"[a-z]+", headline_lower))
    for group_a, group_b in ANTONYM_CLAIM_PAIRS:
        if (headline_words & group_a) and (cand_words & group_b):
            return True, False, "Reports an opposing action or outcome."
        if (headline_words & group_b) and (cand_words & group_a):
            return True, False, "Reports an opposing action or outcome."

    # Only compare headline numbers when both measure percentages/currency or share a nearby unit/metric
    orig_headline_nums = {
        n for n in _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", claims.headline))
        if not re.fullmatch(r"(?:19|20)\d{2}", n)
    }
    cand_headline_nums = {
        n for n in _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", cand_title))
        if not re.fullmatch(r"(?:19|20)\d{2}", n)
    }
    if orig_headline_nums and cand_headline_nums and not (orig_headline_nums & cand_headline_nums):
        def _num_context(text_str: str, nums: set[str]) -> set[str]:
            ctx: set[str] = set()
            for num in nums:
                if "%" in num:
                    ctx.add("percent")
                m = re.search(
                    rf"(?:\b([A-Za-z]+)\s+)?{re.escape(num)}(?:[-\s]+([A-Za-z]+))?",
                    text_str.lower(),
                )
                if m:
                    for grp in (m.group(1), m.group(2)):
                        if grp and grp not in STOPWORDS and len(grp) >= 2:
                            ctx.add(_light_stem(grp))
            return ctx

        orig_ctx = _num_context(claims.headline, orig_headline_nums)
        cand_ctx = _num_context(cand_title, cand_headline_nums)
        if orig_ctx & cand_ctx:
            return (
                True,
                False,
                f"Reported headline figures differ ({sorted(orig_headline_nums)} vs. {sorted(cand_headline_nums)}).",
            )

    return False, False, ""


def _parse_date_safe(date_str: str) -> Optional[datetime]:
    if not date_str or not date_str.strip():
        return None
    try:
        return parsedate_to_datetime(date_str.strip())
    except Exception:
        pass
    try:
        return date_parser.parse(date_str.strip(), fuzzy=True)
    except Exception:
        return None


def _build_source_summary(
    snippet: str,
    clean_title: str,
    claims: ExtractedClaims,
    is_conflict: bool,
    conflict_reason: str,
) -> str:
    """Create a plain-language explanation of why the source supports or contradicts the claim."""
    if is_conflict and conflict_reason:
        return conflict_reason
    cleaned_snip = re.sub(r"\s+", " ", (snippet or "").strip())
    # Google News RSS descriptions often repeat just the headline + publisher name; only use
    # snippet when it adds distinct content beyond the headline.
    if cleaned_snip and len(cleaned_snip) > len(clean_title) + 25 and clean_title[:35].lower() not in cleaned_snip.lower()[:50]:
        return cleaned_snip[:220]
    matched_entities = [
        ent for ent in claims.entities if ent.lower() in clean_title.lower()
    ]
    if matched_entities:
        return (
            f"Confirms reporting involving {', '.join(matched_entities[:2])} "
            "and aligns with the submitted central claim."
        )
    return "Reports on the same event and confirms the submitted central claim."


def _fetch_page_excerpt_safe(url: str) -> tuple[str, str]:
    """Fetch ``(meta_description_and_headline, body_excerpt)`` from a resolved article URL."""
    if not url or _is_google_news_host(url):
        return "", ""
    try:
        status_code, final_url, body_bytes, _ctype = safe_fetch_bytes(
            url, max_bytes=750_000, timeout=(2.5, 4.0)
        )
        if status_code >= 400 or not body_bytes:
            return "", ""
        html_text = body_bytes.decode("utf-8", errors="replace")
        ext = extract_article_from_html(
            html_text,
            input_url=url,
            resolved_url=url,
            final_url=final_url,
            http_status=status_code,
        )
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html_text[:80_000], "html.parser")
        meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
            "meta", attrs={"property": "og:description"}
        )
        desc_txt = str(meta_desc["content"]).strip() if meta_desc and meta_desc.get("content") else ""
        head_desc = re.sub(r"\s+", " ", f"{ext.headline or ''} {desc_txt}").strip()
        body_excerpt = re.sub(r"\s+", " ", ext.article_text[:1000] or "").strip()
        return head_desc, body_excerpt
    except Exception:
        return "", ""


_MEDIA_VISUAL_DEBUNK_RE = re.compile(
    r"\b(?:ai[- ]generated\s+(?:visuals?|images?|photos?|videos?|clips?)|"
    r"(?:doctored|manipulated|morphed|edited|fake)\s+(?:visuals?|images?|photos?|videos?|clips?)|"
    r"old\s+(?:video|photo|image|clip)\s+(?:shared|circulat|passed off))\b",
    flags=re.IGNORECASE,
)
_VISUAL_CLAIM_WORDS = {"video", "photo", "image", "picture", "visual", "clip", "note", "design", "footage"}
_CELESTIAL_OR_BROAD_NOUNS = {"moon", "earth", "sun", "mars", "space", "world"}


def _debunk_targets_central_claim(
    claims: ExtractedClaims,
    clean_title: str,
    cand_snippet: str,
    headline_tokens: set[str],
    action_tokens: set[str],
    entity_tokens: set[str],
    generic_stems: set[str],
    country_stems: set[str],
) -> tuple[bool, str]:
    """
    Verify that a retrieved fact-check/debunking article actually evaluates the
    submitted central claim rather than an unrelated side story sharing keywords
    (e.g., "AI-generated visuals..." or "Did ISRO chief visit RSS office after X?").
    """
    combined = f"{clean_title} {cand_snippet}".strip()
    cand_all_tokens = _content_tokens(combined)

    # 1. Media-authenticity fact-checks (AI visuals / doctored image / old photo)
    # do not disprove a core physical event unless the claim involves visuals OR
    # the debunk shares the core event action verb.
    hl_words_raw = set(re.findall(r"[a-z]+", (claims.headline or "").lower()))
    if _MEDIA_VISUAL_DEBUNK_RE.search(combined) and not (hl_words_raw & _VISUAL_CLAIM_WORDS):
        distinct_act = {
            t for t in action_tokens if t not in generic_stems and t not in entity_tokens
        }
        if distinct_act and not (distinct_act & cand_all_tokens):
            return False, "Fact-checks unrelated visual media rather than the central event."

    # 2. If candidate has a subordinate time clause after a question ("FACT CHECK: Did X after Y?"),
    # strip the trailing background premise so Y does not cause a false topic match.
    title_no_fc = re.sub(
        r"^(?:fact[- ]?check|reality[- ]?check|fake news alert)\s*[:|\-|—–]\s*",
        "",
        clean_title.strip(),
        flags=re.IGNORECASE,
    ).strip()
    unwrapped_target, was_unwrapped = _unwrap_meta_claim(title_no_fc)
    target_text = unwrapped_target if was_unwrapped else title_no_fc

    if "?" in target_text and not re.search(r"\b(?:alert|debunk|warning)\b", target_text, re.IGNORECASE):
        q_part = target_text.split("?", 1)[0].strip()
        sub_match = re.match(r"^(.+?)\s+(?:after|before|since)\s+.+$", q_part, flags=re.IGNORECASE)
        if sub_match and len(sub_match.group(1).split()) >= 4:
            target_text = sub_match.group(1).strip()

    target_tokens = _content_tokens(target_text)
    spec_hl_tokens = {
        t
        for t in headline_tokens
        if t not in generic_stems
        and t not in country_stems
        and not re.fullmatch(r"(?:19|20)\d{2}", t)
    }
    if spec_hl_tokens and target_tokens and not (spec_hl_tokens & target_tokens):
        return False, "Fact-checks a different side claim rather than the central claim."

    # 3. Require named subject alignment if candidate targets a foreign country actor
    # not present in the submitted claim (e.g., China moon claim vs Chandrayaan-3).
    named_subject_tokens = {
        t for t in entity_tokens
        if t not in country_stems
        and t not in generic_stems
        and t not in _CELESTIAL_OR_BROAD_NOUNS
        and not t.isdigit()
    }
    hl_countries = headline_tokens & country_stems
    target_countries = target_tokens & country_stems
    if (
        named_subject_tokens
        and not (named_subject_tokens & cand_all_tokens)
        and target_countries
        and not (target_countries <= hl_countries)
    ):
        return False, "Fact-checks a claim about a different country or mission."

    return True, ""


def _score_source_strength(src: MatchedSource) -> float:
    """
    Score how strong and direct an independent content-matched source is.
    Based strictly on directness, content alignment, verification depth, and
    reporting originality — never on publisher fame alone.
    """
    score = 1.0
    if src.is_direct_debunk:
        score += 0.35
    if src.overlap_score >= 0.60:
        score += 0.25
    elif src.overlap_score >= 0.38:
        score += 0.10
    elif src.overlap_score < 0.30:
        score -= 0.25
    if src.body_verified:
        score += 0.15
    if src.is_wire_syndicated:
        score -= 0.25
    return round(max(0.50, min(1.75, score)), 3)


def _decide_verdict_from_evidence(
    supporting: list[MatchedSource],
    contradicting: list[MatchedSource],
    *,
    excluded_count: int = 0,
    syndicated_collapsed: int = 0,
) -> tuple[str, str, float, float]:
    """
    Compute the final evidence-based verdict considering directness, independence,
    credibility verification, and relative strength rather than raw source counts alone.
    """
    for src in supporting:
        src.evidence_strength = _score_source_strength(src)
    for src in contradicting:
        src.evidence_strength = _score_source_strength(src)

    supp_strength = round(sum(s.evidence_strength for s in supporting), 2)
    cont_strength = round(sum(c.evidence_strength for c in contradicting), 2)

    excl_note = (
        f" Excluded {excluded_count} irrelevant/insufficient or duplicate report(s)."
        if excluded_count > 0
        else ""
    )

    if not supporting and not contradicting:
        return (
            STATUS_UNVERIFIED,
            "Insufficient or inconclusive evidence: no trusted publisher provided sufficient "
            "direct reporting to confirm or disprove this central claim. Absence of matching "
            "coverage does not prove a claim is fake.",
            supp_strength,
            cont_strength,
        )

    if supporting and not contradicting:
        if len(supporting) == 1:
            exp = (
                f"Confirmed by {supporting[0].source_name} directly reporting the same central claim, "
                f"with no credible contradicting evidence.{excl_note}"
            )
        else:
            pub_list = ", ".join(s.source_name for s in supporting[:4])
            exp = (
                f"Confirmed by {len(supporting)} trusted news publishers ({pub_list}) "
                f"reporting the same central claim, with no contradicting evidence.{excl_note}"
            )
        return STATUS_REAL, exp, supp_strength, cont_strength

    if contradicting and not supporting:
        pub_list = ", ".join(s.source_name for s in contradicting[:3])
        if len(contradicting) == 1:
            exp = (
                f"Explicitly fact-checked or directly disproven by {pub_list}, "
                f"with no credible supporting evidence.{excl_note}"
            )
        else:
            exp = (
                f"Directly disproven by {len(contradicting)} credible independent sources ({pub_list}) "
                f"with no supporting evidence.{excl_note}"
            )
        return STATUS_FAKE, exp, supp_strength, cont_strength

    # Both supporting and contradicting evidence exist: compare evidence strength & directness
    minority_has_direct_debunk = any(c.is_direct_debunk for c in contradicting)
    minority_has_strong_counter = any(c.overlap_score >= 0.50 for c in contradicting)
    supp_has_strong_direct = any(s.overlap_score >= 0.50 for s in supporting)

    supporting_dominates = (
        (len(supporting) >= 4 and supp_strength >= 3.20 * cont_strength)
        or (
            supp_strength >= 2.20 * cont_strength
            and not minority_has_direct_debunk
            and not minority_has_strong_counter
        )
    )
    if supporting_dominates:
        pub_list = ", ".join(s.source_name for s in supporting[:4])
        exp = (
            f"Strong, direct confirmation from {len(supporting)} independent credible sources ({pub_list}) "
            f"substantially outweighs {len(contradicting)} weaker or minority dissenting report(s).{excl_note}"
        )
        return STATUS_REAL, exp, supp_strength, cont_strength

    contradicting_dominates = (
        (len(contradicting) >= 4 and cont_strength >= 3.20 * supp_strength)
        or (
            len(contradicting) >= 3
            and all(c.is_direct_debunk for c in contradicting)
            and cont_strength >= 2.0 * supp_strength
        )
        or (
            cont_strength >= 2.20 * supp_strength
            and not supp_has_strong_direct
        )
    )
    if contradicting_dominates:
        pub_list = ", ".join(s.source_name for s in contradicting[:3])
        exp = (
            f"Strong direct evidence from {len(contradicting)} independent source(s) ({pub_list}) "
            f"disproves this claim and substantially outweighs {len(supporting)} weaker supporting report(s).{excl_note}"
        )
        return STATUS_FAKE, exp, supp_strength, cont_strength

    return (
        STATUS_CONFLICTING,
        f"Both sides have substantial, direct independent evidence that genuinely disagrees: "
        f"{len(supporting)} independent supporting source(s) vs. {len(contradicting)} contradicting source(s).{excl_note}",
        supp_strength,
        cont_strength,
    )


def _recheck_matched_sources_with_page_text(
    all_matched: list[MatchedSource],
    supporting: list[MatchedSource],
    contradicting: list[MatchedSource],
    claims: ExtractedClaims,
    raw_text: str,
    *,
    max_to_inspect: int = 5,
) -> None:
    """
    Read available headline, description, and article intro from resolved supporting
    URLs to ensure fact-checks or debunk articles are never misclassified as SUPPORTS.
    """
    candidates = [s for s in all_matched if not s.is_conflict][:max_to_inspect]
    if not candidates:
        return

    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
        excerpts = list(pool.map(lambda src: _fetch_page_excerpt_safe(src.url), candidates))

    for src, (head_desc, body_excerpt) in zip(candidates, excerpts):
        if not head_desc and not body_excerpt:
            continue
        src.body_verified = True
        is_conflict, is_debunk, conflict_reason = _detect_stance_and_conflict(
            claims, raw_text, src.headline, head_desc, cand_body=body_excerpt
        )
        if is_conflict:
            src.is_conflict = True
            src.is_direct_debunk = is_debunk
            src.conflict_reason = conflict_reason
            src.stance = "Contradicts"
            src.classification_label = LABEL_CONTRADICTS
            src.summary = conflict_reason
            if src in supporting:
                supporting.remove(src)
            if src not in contradicting:
                contradicting.append(src)
        src.evidence_strength = _score_source_strength(src)


def _resolve_article_links_parallel(sources: list[MatchedSource], max_to_decode: int = 8) -> None:
    """Decode Google News RSS redirect URLs to original publisher links when fast."""
    indices = [
        idx
        for idx, s in enumerate(sources[:max_to_decode])
        if is_google_news_url(s.url)
    ]
    if not indices:
        return

    def _decode_one(idx: int) -> tuple[int, str]:
        ok, decoded, _msg = resolve_google_news_url(sources[idx].url, timeout=6.0)
        return idx, (decoded if ok and decoded else sources[idx].url)

    with ThreadPoolExecutor(max_workers=min(4, len(indices))) as pool:
        for idx, resolved in pool.map(_decode_one, indices):
            sources[idx].url = resolved


def evaluate_news_candidates(
    *,
    raw_text: str,
    claims: ExtractedClaims,
    candidates: list[SearchHit],
    search_provider: str = "",
    exclude_publisher: str = "",
    exclude_domain: str = "",
    extracted_article: Optional[ExtractedArticle] = None,
    resolve_links: bool = False,
) -> VerificationResult:
    """
    Evaluate search hits against the exact event and central claim, classify each
    candidate as SUPPORTS / CONTRADICTS / IRRELEVANT / INSUFFICIENT, exclude
    syndicated duplicates, and assign REAL, FAKE, CONFLICTING REPORTS, or UNVERIFIED.
    """
    generic_stems = {_light_stem(w) for w in GENERIC_TOPIC_WORDS} | {"acr_un", "acr_us", "acr_uk"}
    country_stems = {_light_stem(w) for w in COUNTRY_ACTORS}
    non_actor_stems = {_light_stem(w) for w in NON_ACTOR_NOUNS}

    headline_tokens = _content_tokens(claims.headline)
    claim_tokens = set(headline_tokens)
    if len(claim_tokens) < 4:
        claim_tokens |= {_light_stem(k) for k in claims.keywords[:10]}
    entity_tokens = {
        tok
        for ent in claims.entities
        for tok in _content_tokens(ent)
    }
    all_target_tokens = claim_tokens | entity_tokens

    target_locs = set(
        claims.specific_locations
        or _extract_specific_locations((claims.headline + " " + raw_text[:500]).strip())
    )
    target_loc_stems = {
        _light_stem(tok)
        for loc in target_locs
        for tok in re.findall(r"[a-z]+", loc.lower())
    }
    target_years = set(claims.event_years or _YEAR_RE.findall(claims.headline + " " + raw_text[:600]))
    _denom_re = re.compile(
        r"(?:(?:rs\.?|inr|₹|\$|usd|eur|gbp|taka|pkr)\s*(\d+(?:\.\d+)?)\b|"
        r"\b(\d+(?:\.\d+)?)\s*(?:rupee|rupees|dollar|dollars|taka|euro|euros|pound|pounds)\b)",
        flags=re.IGNORECASE,
    )
    def _extract_denoms(s: str) -> set[str]:
        norm_s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s or "")
        return {g1 or g2 for g1, g2 in _denom_re.findall(norm_s) if (g1 or g2)}
    orig_denoms = _extract_denoms(claims.headline)
    target_date = _parse_date_safe(claims.event_date or "")
    if target_date is None and extracted_article and extracted_article.publication_date:
        target_date = _parse_date_safe(extracted_article.publication_date)
    if target_date is not None and not target_years:
        target_years = {str(target_date.year)}

    # Core action/claim tokens beyond countries, locations, and generic event wrappers
    action_tokens = {
        t
        for t in headline_tokens
        if t not in country_stems
        and t not in target_loc_stems
        and not re.fullmatch(r"(?:19|20)\d{2}", t)
        and t not in {"border", "incid", "report", "news", "new", "day", "year"}
    }

    # Prefer original non-wire-tagged reporting before syndicated wire reprints
    ordered_candidates = sorted(
        candidates,
        key=lambda item: bool(
            WIRE_SYNDICATION_TAG_RE.search(f"{item.title} {item.snippet}")
        ),
    )

    seen_publishers: set[str] = set()
    seen_urls: set[str] = set()
    accepted_entries: list[tuple[str, Optional[str]]] = []
    accepted_contra_entries: list[tuple[str, Optional[str]]] = []
    supporting: list[MatchedSource] = []
    contradicting: list[MatchedSource] = []
    classified_records: list[ClassifiedCandidate] = []
    syndicated_collapsed = 0
    irrelevant_count = 0
    insufficient_count = 0

    for item in ordered_candidates:
        raw_title = (item.title or "").strip()
        if not raw_title:
            continue

        canonical_pub = canonicalize_credible_publisher(item.publisher, item.publisher_url or item.link)
        if canonical_pub is None:
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=item.publisher or "Unknown",
                    headline=_strip_rss_publisher_suffix(raw_title),
                    label=LABEL_IRRELEVANT,
                    reason="Publisher is not on the established credible publisher list.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        if _matches_excluded_publisher(
            canonical_pub,
            item.publisher_url or item.link,
            exclude_publisher,
            exclude_domain,
        ):
            continue

        norm_link = (item.link or "").strip().rstrip("/")
        if norm_link and norm_link in seen_urls:
            continue
        if norm_link:
            seen_urls.add(norm_link)

        clean_title = _strip_rss_publisher_suffix(raw_title)
        if _is_opinion_or_editorial(clean_title, item.link or item.publisher_url, item.snippet):
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason="Opinion or editorial piece excluded from factual verification.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        cand_combined_text = f"{clean_title} {item.snippet}".strip()
        cand_tokens = _fuzzy_align_candidate_tokens(all_target_tokens, _content_tokens(clean_title))
        cand_combined_tokens = _fuzzy_align_candidate_tokens(
            all_target_tokens, _content_tokens(cand_combined_text)
        )
        if not cand_tokens or not all_target_tokens:
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason="No usable content tokens in candidate title.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        # --- Stage 1: Exact Event Relevance Gate (Time, Location, Specificity) ---
        cand_denoms = _extract_denoms(cand_combined_text)
        if orig_denoms and cand_denoms and not (orig_denoms & cand_denoms):
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason=(
                        f"Refers to a different currency or monetary denomination "
                        f"({', '.join(sorted(cand_denoms))} vs {', '.join(sorted(orig_denoms))})."
                    ),
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        cand_explicit_years = set(_YEAR_RE.findall(cand_combined_text))
        cand_pub_dt = _parse_date_safe(item.published_date)
        cand_pub_year = str(cand_pub_dt.year) if cand_pub_dt else None

        if target_years and cand_explicit_years and not (cand_explicit_years & target_years):
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason=(
                        f"Different event year ({', '.join(sorted(cand_explicit_years))} "
                        f"vs {', '.join(sorted(target_years))})."
                    ),
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        if target_date is not None and cand_pub_dt is not None:
            days_diff = abs(
                (cand_pub_dt.replace(tzinfo=None).date() - target_date.replace(tzinfo=None).date()).days
            )
            if days_diff > 45:
                irrelevant_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_IRRELEVANT,
                        reason=(
                            f"Published outside event timeframe ({cand_pub_dt.strftime('%Y-%m-%d')} "
                            f"vs {target_date.strftime('%Y-%m-%d')})."
                        ),
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue
        elif target_years and cand_pub_year and cand_pub_year not in target_years:
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason=f"Published in a different year ({cand_pub_year}).",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        cand_locs = set(_extract_specific_locations(cand_combined_text))
        conflicting_cand_locs = cand_locs - target_locs - DIPLOMATIC_CAPITALS
        if (
            target_locs
            and conflicting_cand_locs
            and not (target_locs & cand_locs)
            and not any(re.search(rf"\b{re.escape(loc)}\b", cand_combined_text.lower()) for loc in target_locs)
        ):
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason=(
                        f"Different incident location ({', '.join(sorted(conflicting_cand_locs))} "
                        f"vs {', '.join(sorted(target_locs))})."
                    ),
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        shared_all = sorted(all_target_tokens & cand_combined_tokens)
        shared_title = sorted(all_target_tokens & cand_tokens)
        shared_specific = [t for t in shared_all if t not in generic_stems]
        title_overlap = len(shared_title) / max(1, min(len(claim_tokens or all_target_tokens), len(cand_tokens)))
        comb_overlap = len(shared_all) / max(1, min(len(claim_tokens or all_target_tokens), len(cand_combined_tokens)))
        overlap = max(title_overlap, comb_overlap)

        if len(shared_all) < 2 or overlap < 0.22:
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason="Insufficient overlap with the submitted incident.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        target_specific = [t for t in all_target_tokens if t not in generic_stems]
        if target_specific and not shared_specific:
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason="Shares only generic topic words rather than specific event details.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        non_country_entity_tokens = (
            entity_tokens - country_stems - generic_stems - target_loc_stems - non_actor_stems
        )
        if non_country_entity_tokens and not (non_country_entity_tokens & cand_combined_tokens):
            irrelevant_count += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason="Does not match the main people or organisations involved.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        # --- Stage 2: Stance & Central Claim Sufficiency ---
        is_conflict, is_debunk, conflict_reason = _detect_stance_and_conflict(
            claims, raw_text, clean_title, item.snippet
        )

        # Require topic alignment for non-debunk conflicts so an unrelated figure mismatch
        # (e.g., an unrelated charity donation mentioning a temple and Rs 24 crore) is
        # marked IRRELEVANT rather than CONTRADICTS.
        specific_claim_tokens = {
            t
            for t in headline_tokens
            if t not in generic_stems
            and t not in country_stems
            and not re.fullmatch(r"(?:19|20)\d{2}", t)
        }
        if is_conflict and is_debunk:
            targets_claim, target_reason = _debunk_targets_central_claim(
                claims,
                clean_title,
                item.snippet,
                headline_tokens,
                action_tokens,
                entity_tokens,
                generic_stems,
                country_stems,
            )
            if not targets_claim:
                irrelevant_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_IRRELEVANT,
                        reason=target_reason,
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue

        if is_conflict and not is_debunk:
            min_spec_for_conflict = 2 if len(specific_claim_tokens) >= 4 else 1
            if len(specific_claim_tokens & cand_combined_tokens) < min_spec_for_conflict and overlap < 0.45:
                irrelevant_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_IRRELEVANT,
                        reason="Shares keywords with an unrelated event rather than contradicting this claim.",
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue

        if not is_conflict:
            headline_shared = headline_tokens & cand_combined_tokens
            if len(headline_tokens) >= 3 and len(headline_shared) < 2:
                insufficient_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_INSUFFICIENT,
                        reason="Topic-related, but does not confirm the central headline claim.",
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue

            distinctive_actions = {
                t
                for t in action_tokens
                if t not in generic_stems and t not in entity_tokens
            }
            if distinctive_actions and not (distinctive_actions & cand_combined_tokens):
                insufficient_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_INSUFFICIENT,
                        reason="Mentions matching actors or topic without confirming the core factual claim.",
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue

            if action_tokens and not (action_tokens & cand_combined_tokens):
                insufficient_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_INSUFFICIENT,
                        reason="Mentions event context without confirming the core factual action or claim.",
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue

            # If the submitted claim centers on a specific percentage/figure (e.g. "70%"),
            # require the supporting article to reference either that figure or a
            # high share of the core action words (prevents tangential topic hits).
            orig_hl_nums = {
                n.rstrip("%")
                for n in _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", claims.headline))
                if "%" in n
            }
            if orig_hl_nums:
                cand_nums_bare = {
                    n.rstrip("%")
                    for n in _NUMBER_RE.findall(re.sub(r"(?<=\d),(?=\d{3}\b)", "", cand_combined_text))
                }
                if not (orig_hl_nums & cand_nums_bare) and overlap < 0.70:
                    insufficient_count += 1
                    classified_records.append(
                        ClassifiedCandidate(
                            source_name=canonical_pub,
                            headline=clean_title,
                            label=LABEL_INSUFFICIENT,
                            reason="Topic-related, but omits key figures from the central claim.",
                            published_date=item.published_date or "",
                            url=item.link,
                        )
                    )
                    continue

            if len(specific_claim_tokens) >= 4:
                min_specific = min(3, max(2, len(specific_claim_tokens) // 3))
                if len(specific_claim_tokens & cand_combined_tokens) < min_specific and overlap < 0.35:
                    insufficient_count += 1
                    classified_records.append(
                        ClassifiedCandidate(
                            source_name=canonical_pub,
                            headline=clean_title,
                            label=LABEL_INSUFFICIENT,
                            reason="Related topic coverage without sufficient confirmation of specific central details.",
                            published_date=item.published_date or "",
                            url=item.link,
                        )
                    )
                    continue

            if overlap < 0.25 and len(shared_specific) < 2:
                insufficient_count += 1
                classified_records.append(
                    ClassifiedCandidate(
                        source_name=canonical_pub,
                        headline=clean_title,
                        label=LABEL_INSUFFICIENT,
                        reason="Partial event overlap; insufficient evidence to confirm the claim.",
                        published_date=item.published_date or "",
                        url=item.link,
                    )
                )
                continue

        # --- Stage 3: Publisher Independence & Anti-Syndication ---
        if canonical_pub in seen_publishers:
            continue

        # Never collapse a contradicting/debunking report against supporting reports,
        # but DO collapse duplicate/syndicated copies within each stance side.
        stance_entries = accepted_contra_entries if is_conflict else accepted_entries
        if _is_syndicated_copy(
            clean_title, stance_entries, raw_title=raw_title, cand_snippet=item.snippet
        ):
            syndicated_collapsed += 1
            classified_records.append(
                ClassifiedCandidate(
                    source_name=canonical_pub,
                    headline=clean_title,
                    label=LABEL_IRRELEVANT,
                    reason="Excluded as a duplicate or syndicated wire copy of an already counted report.",
                    published_date=item.published_date or "",
                    url=item.link,
                )
            )
            continue

        seen_publishers.add(canonical_pub)
        wire_agency = _extract_wire_agency(raw_title, item.snippet)
        stance_entries.append((clean_title, wire_agency))
        summary = _build_source_summary(
            item.snippet, clean_title, claims, is_conflict, conflict_reason
        )
        cls_label = LABEL_CONTRADICTS if is_conflict else LABEL_SUPPORTS
        classified_records.append(
            ClassifiedCandidate(
                source_name=canonical_pub,
                headline=clean_title,
                label=cls_label,
                reason=conflict_reason or "Confirms the same event and central factual claim.",
                published_date=item.published_date or "",
                url=item.link,
            )
        )
        src = MatchedSource(
            source_name=canonical_pub,
            headline=clean_title,
            published_date=item.published_date or "Date unavailable",
            url=item.link,
            summary=summary,
            stance="Contradicts" if is_conflict else "Supports",
            overlap_score=round(float(overlap), 3),
            matched_terms=shared_all[:6],
            is_conflict=is_conflict,
            is_direct_debunk=is_debunk,
            conflict_reason=conflict_reason,
            classification_label=cls_label,
            is_wire_syndicated=bool(wire_agency),
        )
        src.evidence_strength = _score_source_strength(src)
        if is_conflict:
            contradicting.append(src)
        else:
            supporting.append(src)

    # Post-pass temporal cluster guard when the submitted text had no explicit year/date:
    # exclude older outlier reports from prior years/incidents relative to the dominant cluster.
    if not target_years and target_date is None and (supporting or contradicting):
        dated_items = [
            (s, _parse_date_safe(s.published_date))
            for s in (supporting + contradicting)
        ]
        valid_dts = sorted(
            dt.replace(tzinfo=None).date()
            for _s, dt in dated_items
            if dt is not None
        )
        if len(valid_dts) >= 2:
            anchor_date = valid_dts[-1]
            recent_cluster = [d for d in valid_dts if (anchor_date - d).days <= 45]
            if len(recent_cluster) >= 2:
                kept_supp: list[MatchedSource] = []
                kept_cont: list[MatchedSource] = []
                for s in supporting:
                    dt = _parse_date_safe(s.published_date)
                    exp_yrs = set(_YEAR_RE.findall(s.headline))
                    if (dt is not None and (anchor_date - dt.replace(tzinfo=None).date()).days > 60) or (
                        exp_yrs and str(anchor_date.year) not in exp_yrs
                    ):
                        irrelevant_count += 1
                    else:
                        kept_supp.append(s)
                for s in contradicting:
                    dt = _parse_date_safe(s.published_date)
                    exp_yrs = set(_YEAR_RE.findall(s.headline))
                    if (dt is not None and (anchor_date - dt.replace(tzinfo=None).date()).days > 60) or (
                        exp_yrs and str(anchor_date.year) not in exp_yrs
                    ):
                        irrelevant_count += 1
                    else:
                        kept_cont.append(s)
                supporting = kept_supp
                contradicting = kept_cont

    all_matched = (contradicting + supporting)[:20]
    if resolve_links and all_matched:
        _resolve_article_links_parallel(all_matched)
        # Re-validate decoded destination URLs against the trusted domain allowlist
        trusted_matched: list[MatchedSource] = []
        for s in all_matched:
            if s.url and not _is_google_news_host(s.url) and _match_trusted_domain(s.url) is None:
                irrelevant_count += 1
                continue
            trusted_matched.append(s)
        if len(trusted_matched) != len(all_matched):
            supporting = [s for s in supporting if s in trusted_matched]
            contradicting = [s for s in contradicting if s in trusted_matched]
            all_matched = trusted_matched

        _recheck_matched_sources_with_page_text(
            all_matched, supporting, contradicting, claims, raw_text
        )

    # Guard against ambiguous/questioning clarification headlines ("Govt clarifies on viral claim",
    # "Here's what RBI says", "Reveals the truth") ever counting as affirmative SUPPORTS when their
    # article text was unavailable or did not confirm/refute the claim.
    _uncertain_clarification_re = re.compile(
        r"(?:\?\s*(?:govt|government|rbi|pib|police|officials?|ministry)?\s*(?:clarif|says|here'?s|what|know)|"
        r"\b(?:clarifies on (?:the )?(?:viral )?claim|reveals? (?:the )?truth|here'?s (?:the )?truth|"
        r"real or fake|fact or fiction|what the government says|viral claim)\b)",
        flags=re.IGNORECASE,
    )
    demoted_clarifications = [
        s for s in supporting if _uncertain_clarification_re.search(s.headline or "")
    ]
    if demoted_clarifications:
        for s in demoted_clarifications:
            supporting.remove(s)
            if s in all_matched:
                all_matched.remove(s)
            insufficient_count += 1

    parsed_dates = [_parse_date_safe(s.published_date) for s in all_matched]
    valid_dates = [d for d in parsed_dates if d is not None]
    if valid_dates:
        date_summary = (
            f"Coverage dates span {min(valid_dates).strftime('%Y-%m-%d')} "
            f"to {max(valid_dates).strftime('%Y-%m-%d')}."
        )
    else:
        date_summary = "Publication dates unavailable."

    excluded_total = irrelevant_count + insufficient_count + syndicated_collapsed
    status, explanation, supp_strength, cont_strength = _decide_verdict_from_evidence(
        supporting,
        contradicting,
        excluded_count=excluded_total,
        syndicated_collapsed=syndicated_collapsed,
    )
    if status == STATUS_REAL:
        all_matched = (supporting + contradicting)[:20]
    else:
        all_matched = (contradicting + supporting)[:20]

    top_shared = sorted({t for s in all_matched for t in s.matched_terms})[:8]
    matching_details = (
        f"Matched terms across relevant sources: {', '.join(top_shared)}."
        if top_shared
        else "No cross-source matches confirming the exact event and central claim."
    )
    if contradicting:
        differences_summary = "; ".join(
            f"{s.source_name}: {s.conflict_reason}" for s in contradicting[:3]
        )
    elif syndicated_collapsed or irrelevant_count or insufficient_count:
        differences_summary = (
            f"Excluded {irrelevant_count} irrelevant, {insufficient_count} insufficient, "
            f"and {syndicated_collapsed} duplicate/syndicated report(s)."
        )
    else:
        differences_summary = "No material differences detected among relevant matched reports."

    return VerificationResult(
        status=status,
        short_explanation=explanation,
        matching_sources=all_matched,
        supporting_count=len(supporting),
        contradicting_count=len(contradicting),
        independent_source_count=len(supporting) + len(contradicting),
        syndicated_collapsed_count=syndicated_collapsed,
        total_candidates_checked=len(candidates),
        extracted_claims=claims,
        matching_details=matching_details,
        differences_summary=differences_summary,
        date_summary=date_summary,
        search_provider=search_provider or get_active_search_provider(),
        extracted_article=extracted_article,
        irrelevant_count=irrelevant_count,
        insufficient_count=insufficient_count,
        classified_candidates=classified_records,
        excluded_count=excluded_total,
        supporting_strength=supp_strength,
        contradicting_strength=cont_strength,
    )


def _execute_news_search_plan(
    claims: ExtractedClaims,
    context_text: str,
    active_provider: str,
    *,
    include_india_fallback: bool = False,
) -> tuple[list[SearchHit], str, list[str]]:
    """Run the authorized search queries across editions and deduplicate candidate links."""
    lower_text = (claims.headline + " " + context_text).lower()
    use_hindi_edition = bool(_DEVANAGARI_RE.search(claims.headline + " " + context_text))
    use_india_edition = use_hindi_edition or any(cue in lower_text for cue in INDIA_CONTEXT_CUES)

    all_hits: list[SearchHit] = []
    seen_links: set[str] = set()
    search_errors: list[str] = []
    provider_used = active_provider

    if use_hindi_edition:
        search_plan: list[tuple[str, str]] = [(claims.search_queries[0], "HI"), (claims.search_queries[0], "IN")]
        extra_region = "HI"
    else:
        search_plan = [(claims.search_queries[0], "US")]
        if use_india_edition:
            search_plan.append((claims.search_queries[0], "IN"))
        extra_region = "IN" if use_india_edition else "US"
    for extra_q in claims.search_queries[1:]:
        search_plan.append((extra_q, extra_region))

    for idx, (query, region) in enumerate(search_plan):
        try:
            batch = search_news(query, region=region, max_items=25)
            provider_used = batch.provider_name
            for hit in batch.hits:
                key = hit.link or hit.title
                if key not in seen_links:
                    seen_links.add(key)
                    all_hits.append(hit)
        except SearchProviderError as exc:
            search_errors.append(str(exc))

        # Allow secondary/fact-check queries to run even when the initial query returned hits
        if idx >= 2 and len(all_hits) >= 55:
            break

    # If global/US queries returned scarce results for a headline search, also check IN edition
    if include_india_fallback and not use_india_edition and len(all_hits) < 6 and claims.search_queries:
        try:
            batch = search_news(claims.search_queries[0], region="IN", max_items=25)
            provider_used = batch.provider_name
            for hit in batch.hits:
                key = hit.link or hit.title
                if key not in seen_links:
                    seen_links.add(key)
                    all_hits.append(hit)
        except SearchProviderError as exc:
            search_errors.append(str(exc))

    return all_hits, provider_used, search_errors


def _insufficient_input_result(
    claims: ExtractedClaims,
    message: str,
    active_provider: str,
    extracted_article: Optional[ExtractedArticle] = None,
) -> VerificationResult:
    return VerificationResult(
        status=STATUS_UNVERIFIED,
        short_explanation=message,
        matching_sources=[],
        supporting_count=0,
        contradicting_count=0,
        independent_source_count=0,
        syndicated_collapsed_count=0,
        total_candidates_checked=0,
        extracted_claims=claims,
        matching_details="Insufficient text to extract claims.",
        differences_summary="Not applicable.",
        date_summary="Not applicable.",
        search_provider=active_provider,
        extracted_article=extracted_article,
        verification_completed=False,
    )


def _search_failed_result(
    claims: ExtractedClaims,
    provider_used: str,
    error_message: str,
    extracted_article: Optional[ExtractedArticle] = None,
) -> VerificationResult:
    return VerificationResult(
        status=STATUS_UNVERIFIED,
        short_explanation=(
            "Verification could not be completed because the news search provider failed or "
            "was unreachable. No sources were fabricated."
        ),
        matching_sources=[],
        supporting_count=0,
        contradicting_count=0,
        independent_source_count=0,
        syndicated_collapsed_count=0,
        total_candidates_checked=0,
        extracted_claims=claims,
        matching_details="Search failed.",
        differences_summary="Search failed.",
        date_summary="Unavailable.",
        search_provider=provider_used,
        extracted_article=extracted_article,
        search_error=error_message,
        verification_completed=False,
    )


def verify_news_text(
    raw_text: str,
    *,
    explicit_headline: str = "",
    exclude_publisher: str = "",
    exclude_domain: str = "",
    extracted_article: Optional[ExtractedArticle] = None,
    resolve_links: bool = True,
) -> VerificationResult:
    """Verify news claims from text using the configured authorized search provider."""
    text = _sanitize_user_input_text(raw_text, max_chars=50_000)
    clean_exp_hl = _sanitize_user_input_text(explicit_headline, max_chars=600)
    date_hint = extracted_article.publication_date if extracted_article else ""
    claims = extract_key_claims(
        text, explicit_headline=clean_exp_hl, event_date_hint=date_hint
    )
    active_provider = get_active_search_provider()

    if (not text and not clean_exp_hl) or not claims.search_queries or len(claims.keywords) < 2:
        return _insufficient_input_result(
            claims,
            "Please provide a valid news headline or article with enough details to verify.",
            active_provider,
            extracted_article=extracted_article,
        )

    all_hits, provider_used, search_errors = _execute_news_search_plan(
        claims, text, active_provider
    )

    if not all_hits and search_errors:
        return _search_failed_result(
            claims, provider_used, search_errors[0], extracted_article=extracted_article
        )

    return evaluate_news_candidates(
        raw_text=text,
        claims=claims,
        candidates=all_hits,
        search_provider=provider_used,
        exclude_publisher=exclude_publisher,
        exclude_domain=exclude_domain,
        extracted_article=extracted_article,
        resolve_links=resolve_links,
    )


def verify_news_headline(headline: str, *, resolve_links: bool = True) -> VerificationResult:
    """
    Search independent credible publishers by news headline and apply the exact-event
    4-way classification (SUPPORTS / CONTRADICTS / IRRELEVANT / INSUFFICIENT),
    anti-syndication deduplication, and 3-source verdict logic.
    """
    sanitized_hl = _sanitize_user_input_text(headline, max_chars=600)
    clean_headline = re.sub(r"\s+", " ", sanitized_hl).strip('"\'“”')
    claims = extract_key_claims(clean_headline, explicit_headline=clean_headline)
    active_provider = get_active_search_provider()

    if not clean_headline or not claims.search_queries or len(claims.keywords) < 2 or len(clean_headline.split()) < 3:
        return _insufficient_input_result(
            claims,
            "Please enter a complete news headline with enough event details to verify.",
            active_provider,
        )

    all_hits, provider_used, search_errors = _execute_news_search_plan(
        claims, clean_headline, active_provider, include_india_fallback=True
    )

    if not all_hits and search_errors:
        return _search_failed_result(claims, provider_used, search_errors[0])

    return evaluate_news_candidates(
        raw_text=clean_headline,
        claims=claims,
        candidates=all_hits,
        search_provider=provider_used,
        resolve_links=resolve_links,
    )


def _recover_headline_from_search(
    extracted: ExtractedArticle,
    slug_headline: str,
    target_url: str,
) -> tuple[str, str]:
    """
    When publisher HTTP access is restricted (e.g. HTTP 403 on NDTV), check search
    for an indexed entry matching the exact publisher domain & URL slug/ID so we
    cross-check the genuine headline and date without inventing text or matching
    a different article on the same site.
    """
    pub_domain = (extracted.publisher_domain or "").strip()
    if not pub_domain and not slug_headline:
        return "", ""

    url_ids = re.findall(r"\b\d{6,}\b", target_url)
    generic_stems = {_light_stem(w) for w in GENERIC_TOPIC_WORDS}
    country_stems = {_light_stem(w) for w in COUNTRY_ACTORS}
    specific_slug_tokens = {
        t
        for t in _content_tokens(slug_headline)
        if t not in generic_stems and t not in country_stems and not re.fullmatch(r"(?:19|20)\d{2}", t)
    }

    # If the URL slug has < 2 specific words and no searchable exact ID, do not guess by generic words
    if len(specific_slug_tokens) < 2 and not url_ids:
        return "", ""

    query = f"{pub_domain} {slug_headline}".strip() if slug_headline else target_url
    try:
        region = "IN" if any(c in (query + " " + target_url).lower() for c in INDIA_CONTEXT_CUES) else "US"
        batch = search_news(query, region=region, max_items=10)
    except SearchProviderError:
        return "", ""

    slug_tokens = _content_tokens(slug_headline) if slug_headline else set()
    excl_canon = canonicalize_credible_publisher(extracted.publisher, target_url) or extracted.publisher
    for hit in batch.hits:
        hit_pub = canonicalize_credible_publisher(hit.publisher, hit.publisher_url or hit.link) or hit.publisher
        if excl_canon and _normalize_publisher_token(hit_pub) == _normalize_publisher_token(excl_canon):
            if len(specific_slug_tokens) < 2 and url_ids:
                # Require exact article numeric ID match in the hit URL when slug is thin/generic
                if not any(aid in (hit.link or "") for aid in url_ids):
                    continue
            clean = _strip_rss_publisher_suffix(hit.title)
            if not slug_tokens or len(_content_tokens(clean) & slug_tokens) >= min(2, len(slug_tokens)):
                return clean, (hit.published_date or "")
    return "", ""


def verify_news_url(url: str, *, resolve_links: bool = True) -> VerificationResult:
    """
    End-to-end URL verification:
    1. Resolve & safely extract the submitted news article using multi-method HTTP,
       Trafilatura/newspaper3k, BeautifulSoup, and optional Playwright fallback.
    2. If direct page extraction fails on a valid article URL (e.g., HTTP 403/timeout/JS),
       automatically search trusted news sources using the URL, metadata headline, and
       slug details, and cross-check through the verification pipeline.
    3. Never fabricate content or report completion if neither extraction nor
       independent verification succeeded.
    """
    extracted = fetch_and_extract_article(url)
    check_host = (
        urlparse((extracted.final_url or extracted.resolved_url or url).strip()).hostname or ""
    ).lower().removeprefix("www.")
    satire_pub = next(
        (name for dom, name in SATIRE_DOMAINS.items() if check_host == dom or check_host.endswith(f".{dom}")),
        None,
    )
    if satire_pub is not None:
        sat_claims = extract_key_claims(extracted.headline or extract_headline_from_url(url))
        return VerificationResult(
            status=STATUS_FAKE,
            short_explanation=(
                f"This URL is from {satire_pub}, a known satire/parody publication rather than factual news reporting."
            ),
            matching_sources=[],
            supporting_count=0,
            contradicting_count=0,
            independent_source_count=0,
            syndicated_collapsed_count=0,
            total_candidates_checked=0,
            extracted_claims=sat_claims,
            matching_details="Identified known satire/parody domain.",
            differences_summary="Satire/parody content is not factual reporting.",
            date_summary=extracted.publication_date or "Unavailable.",
            search_provider=get_active_search_provider(),
            extracted_article=extracted,
            verification_completed=True,
        )

    if extracted.is_success and extracted.article_text.strip():
        return verify_news_text(
            extracted.article_text,
            explicit_headline=extracted.headline,
            exclude_publisher=extracted.publisher,
            exclude_domain=extracted.publisher_domain,
            extracted_article=extracted,
            resolve_links=resolve_links,
        )

    active_provider = get_active_search_provider()
    non_searchable_statuses = {
        "ssrf_blocked",
        "invalid_url",
        "listing_page",
        "mixed_content",
        "resolution_failed",
    }
    if extracted.fetch_status in non_searchable_statuses:
        return VerificationResult(
            status=STATUS_UNVERIFIED,
            short_explanation=extracted.status_message,
            matching_sources=[],
            supporting_count=0,
            contradicting_count=0,
            independent_source_count=0,
            syndicated_collapsed_count=0,
            total_candidates_checked=0,
            extracted_claims=ExtractedClaims(extracted.headline, [], [], [], [], []),
            matching_details="Article extraction failed; verification was not run.",
            differences_summary="Not applicable.",
            date_summary="Unavailable.",
            search_provider=active_provider,
            extracted_article=extracted,
            verification_completed=False,
        )

    target_url = extracted.final_url or extracted.resolved_url or url
    slug_headline = extract_headline_from_url(target_url)
    seed_headline = (extracted.headline or "").strip() or slug_headline
    seed_date = extracted.publication_date or ""

    recovered_official = False
    if not extracted.headline and (slug_headline or extracted.publisher_domain):
        rec_headline, rec_date = _recover_headline_from_search(extracted, slug_headline, target_url)
        if rec_headline:
            # Preserve the original URL claim polarity separately: never replace an
            # affirmative claim slug with a debunking headline retrieved from search.
            if not (_has_debunk_polarity(rec_headline) and not _has_debunk_polarity(slug_headline)):
                seed_headline = rec_headline
                recovered_official = True
        if rec_date and not seed_date:
            seed_date = rec_date

    fallback_query_text = seed_headline or target_url
    claims = extract_key_claims(
        fallback_query_text,
        explicit_headline=seed_headline or fallback_query_text,
        event_date_hint=seed_date,
    )
    generic_stems = {_light_stem(w) for w in GENERIC_TOPIC_WORDS}
    country_stems = {_light_stem(w) for w in COUNTRY_ACTORS}
    specific_slug_tokens = [
        t
        for t in _content_tokens(seed_headline)
        if t not in generic_stems and t not in country_stems and not re.fullmatch(r"(?:19|20)\d{2}", t)
    ]
    if not recovered_official and not extracted.headline and len(specific_slug_tokens) < 2:
        return VerificationResult(
            status=STATUS_UNVERIFIED,
            short_explanation=(
                "We couldn't access this article automatically and could not independently verify it "
                "from the URL alone. Please paste the article text below."
            ),
            matching_sources=[],
            supporting_count=0,
            contradicting_count=0,
            independent_source_count=0,
            syndicated_collapsed_count=0,
            total_candidates_checked=0,
            extracted_claims=claims,
            matching_details="Extraction failed and URL did not contain verifiable event details.",
            differences_summary="Unavailable.",
            date_summary="Unavailable.",
            search_provider=active_provider,
            extracted_article=extracted,
            verification_completed=False,
        )

    if not claims.search_queries:
        claims.search_queries = [fallback_query_text]

    all_hits, provider_used, search_errors = _execute_news_search_plan(
        claims,
        f"{fallback_query_text} {target_url}",
        active_provider,
        include_india_fallback=True,
    )

    if not all_hits and search_errors:
        return _search_failed_result(
            claims, provider_used, search_errors[0], extracted_article=extracted
        )

    if not all_hits or len(claims.keywords) < 2 and not seed_headline:
        return VerificationResult(
            status=STATUS_UNVERIFIED,
            short_explanation=(
                "We couldn't access this article automatically and could not independently verify it "
                "from the URL alone. Please paste the article text below."
            ),
            matching_sources=[],
            supporting_count=0,
            contradicting_count=0,
            independent_source_count=0,
            syndicated_collapsed_count=0,
            total_candidates_checked=len(all_hits),
            extracted_claims=claims,
            matching_details="Extraction failed and search found no verifiable evidence.",
            differences_summary="Unavailable.",
            date_summary="Unavailable.",
            search_provider=provider_used,
            extracted_article=extracted,
            verification_completed=False,
        )

    fallback_res = evaluate_news_candidates(
        raw_text=seed_headline,
        claims=claims,
        candidates=all_hits,
        search_provider=provider_used,
        exclude_publisher=extracted.publisher,
        exclude_domain=extracted.publisher_domain,
        extracted_article=extracted,
        resolve_links=resolve_links,
    )

    if fallback_res.supporting_count == 0 and fallback_res.contradicting_count == 0:
        fallback_res.verification_completed = False
        fallback_res.status = STATUS_UNVERIFIED
        fallback_res.short_explanation = (
            "We couldn't access this article automatically and could not independently verify it "
            "from trusted publishers. Please paste the article text below."
        )
        return fallback_res

    return fallback_res
