"""
Text preprocessing, source-leakage removal, and dataset deduplication utilities.

Design Notes (for ML engineering clarity):
------------------------------------------
1. Stateless per-document cleaning (`clean_text`) does NOT inspect corpus-wide
   statistics (such as IDF weights or vocabulary counts), so applying it to
   train/test splits introduces zero statistical leakage.
2. Source-leakage mitigation is critical on ISOT: most real ISOT articles begin
   with a wire-service dateline such as ``WASHINGTON (Reuters) -`` or mention
   ``Reuters`` / ``Getty Images`` / ``AP`` / ``AFP``. If not stripped, linear
   and tree models achieve artificially high accuracy by memorizing publisher
   tokens rather than writing patterns.
3. Deduplication MUST happen *before* stratified splitting; otherwise identical
   articles appear in both train and test sets and inflate evaluation metrics.
"""

from __future__ import annotations

import logging
import re
import string
from typing import Iterable, Optional

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

logger = logging.getLogger(__name__)

# Common news agency / wire-service / dataset-specific identifiers that cause
# source leakage in ISOT and similar corpora.
SOURCE_LEAKAGE_PATTERNS: list[str] = [
    # Standard datelines like "WASHINGTON (Reuters) -", "PALONG KHALI, Bangladesh (Reuters) -", "(Reuters) -"
    r"(?:^|\b)[A-Z][A-Za-z\s.,/()-]{0,50}\(\s*(?i:reuters|ap|afp|upi|bloomberg|cna|dpa|xinhua|tass)\s*\)\s*[-–—:]?\s*",
    # Standalone parenthetical wire tags anywhere in text
    r"(?i:\(\s*(?:reuters|associated press|ap|afp|upi|getty images|shutterstock)\s*\)\s*[-–—:]?)",
    # Common publisher / wire tokens that strongly leak dataset provenance
    r"(?i:\b(?:reuters|associated press|breitbart|infowars|daily caller|21st century wire|raw story|gateway pundit|getty images|huffington post|daily wire|zero hedge)\b)",
    # Trailing photo/wire credit lines such as "Reporting by ...; Editing by ..."
    r"(?i:\b(?:reporting by|editing by|writing by|additional reporting by)\s+[a-zA-Z\s.,'-]{2,80})",
    # Leading uppercase city/state dateline before a hyphen: "WASHINGTON - ", "LONDON, UK — "
    r"^\s*[A-Z]{3,}(?:[\s,]+[A-Z.]{2,})*\s*[-–—]\s+",
]

_COMPILED_SOURCE_PATTERNS = [re.compile(pat) for pat in SOURCE_LEAKAGE_PATTERNS]

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def ensure_nltk_resources(download_if_missing: bool = True) -> None:
    """Ensure required NLTK corpora are available locally."""
    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            if download_if_missing:
                logger.info("Downloading NLTK resource: %s", package_name)
                nltk.download(package_name, quiet=True)


def get_stopwords(
    extra_stopwords: Optional[Iterable[str]] = None,
    *,
    include_wire_stopwords: bool = True,
) -> set[str]:
    """Return English stopwords merged with any domain-specific additions."""
    ensure_nltk_resources(download_if_missing=True)
    try:
        stops = set(stopwords.words("english"))
    except LookupError:
        logger.warning("NLTK stopwords unavailable; falling back to empty stopword set.")
        stops = set()

    # Residual wire-service abbreviations that may survive regex stripping
    if include_wire_stopwords:
        stops.update({"reuters", "pic", "twitter", "com", "https", "http", "amp"})
    if extra_stopwords:
        stops.update(w.lower().strip() for w in extra_stopwords if w)
    return stops


def strip_source_and_location_tags(text: str) -> str:
    """Remove wire-service datelines, agency names, and location-tag prefixes."""
    if not isinstance(text, str):
        return ""
    cleaned = text
    for pattern in _COMPILED_SOURCE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


def clean_text(
    text: object,
    *,
    remove_sources: bool = True,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    stopword_set: Optional[set[str]] = None,
    lemmatizer: Optional[WordNetLemmatizer] = None,
) -> str:
    """
    Normalize and clean a single news article or claim string.

    Steps:
    1. Handle missing / non-string values safely.
    2. Strip HTML tags, URLs, and email addresses.
    3. Optionally remove source names and dateline location tags (to prevent source leakage).
    4. Lowercase and remove punctuation/digits.
    5. Collapse whitespace, optionally filter stopwords and lemmatize tokens.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""

    raw = str(text).strip()
    if not raw:
        return ""

    cleaned = _HTML_TAG_PATTERN.sub(" ", raw)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _EMAIL_PATTERN.sub(" ", cleaned)

    if remove_sources:
        cleaned = strip_source_and_location_tags(cleaned)

    cleaned = cleaned.lower()
    # Replace punctuation and numbers with spaces so hyphenated words split cleanly
    cleaned = cleaned.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    if not cleaned:
        return ""

    tokens = cleaned.split()

    if remove_stopwords:
        stops = stopword_set if stopword_set is not None else get_stopwords()
        tokens = [tok for tok in tokens if tok not in stops and len(tok) > 1]
    else:
        tokens = [tok for tok in tokens if len(tok) > 1]

    if lemmatize and tokens:
        lem = lemmatizer if lemmatizer is not None else WordNetLemmatizer()
        try:
            tokens = [lem.lemmatize(tok) for tok in tokens]
        except LookupError:
            # Fallback safely if wordnet is missing in an offline environment
            pass

    return " ".join(tokens)


def normalize_for_dedup(text: object) -> str:
    """Lightweight canonical representation used solely to detect duplicate articles."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    s = str(text).lower().strip()
    s = _URL_PATTERN.sub("", s)
    s = _NON_ALPHA_PATTERN.sub(" ", s)
    return _WHITESPACE_PATTERN.sub(" ", s).strip()


def prepare_dataframe(
    df: pd.DataFrame,
    *,
    title_col: Optional[str] = "title",
    text_col: str = "text",
    label_col: str = "label",
    remove_sources: bool = True,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Validate, clean, and deduplicate a news DataFrame before train/test splitting.

    Returns
    -------
    cleaned_df : pd.DataFrame
        DataFrame with ``raw_text``, ``clean_text``, ``dedup_key``, and ``label``.
    stats : dict[str, int]
        Counts of initial rows, missing-text rows dropped, empty-after-cleaning rows
        dropped, and duplicate rows removed.
    """
    if text_col not in df.columns:
        raise ValueError(f"Expected text column '{text_col}' not found in DataFrame.")
    if label_col not in df.columns:
        raise ValueError(f"Expected label column '{label_col}' not found in DataFrame.")

    work = df.copy()
    initial_rows = len(work)

    # Combine title + body when both exist; strip datelines on each before joining if requested
    if title_col and title_col in work.columns:
        titles = work[title_col].fillna("").astype(str).str.strip()
        bodies = work[text_col].fillna("").astype(str).str.strip()
        if remove_sources:
            titles_clean_src = titles.map(strip_source_and_location_tags).str.strip()
            bodies_clean_src = bodies.map(strip_source_and_location_tags).str.strip()
            work["raw_text"] = (titles + ". " + bodies).str.strip(". ").str.strip()
            work["_source_stripped_text"] = (titles_clean_src + ". " + bodies_clean_src).str.strip(". ").str.strip()
        else:
            work["raw_text"] = (titles + ". " + bodies).str.strip(". ").str.strip()
            work["_source_stripped_text"] = work["raw_text"]
    else:
        work["raw_text"] = work[text_col].fillna("").astype(str).str.strip()
        work["_source_stripped_text"] = (
            work["raw_text"].map(strip_source_and_location_tags)
            if remove_sources
            else work["raw_text"]
        )

    # Drop rows with missing labels or completely empty raw text
    work = work.dropna(subset=[label_col]).copy()
    work = work[work["raw_text"].str.len() > 0].copy()
    after_missing_rows = len(work)

    # Deduplicate using normalized text BEFORE splitting to avoid train/test leakage
    work["dedup_key"] = work["raw_text"].map(normalize_for_dedup)
    work = work[work["dedup_key"].str.len() > 0].copy()

    duplicates_removed = 0
    if deduplicate:
        before_dedup = len(work)
        work = work.drop_duplicates(subset=["dedup_key"], keep="first").copy()
        duplicates_removed = before_dedup - len(work)

    # Pre-load NLTK resources once for speed across tens of thousands of rows
    stops = get_stopwords() if remove_stopwords else set()
    lem = WordNetLemmatizer() if lemmatize else None

    work["clean_text"] = work["_source_stripped_text"].map(
        lambda val: clean_text(
            val,
            remove_sources=remove_sources,
            remove_stopwords=remove_stopwords,
            lemmatize=lemmatize,
            stopword_set=stops,
            lemmatizer=lem,
        )
    )
    work = work.drop(columns=["_source_stripped_text"])

    before_empty_clean = len(work)
    work = work[work["clean_text"].str.len() > 0].copy()
    empty_after_clean_dropped = before_empty_clean - len(work)

    work = work.reset_index(drop=True)

    stats = {
        "initial_rows": initial_rows,
        "missing_or_empty_dropped": initial_rows - after_missing_rows,
        "duplicates_removed": duplicates_removed,
        "empty_after_cleaning_dropped": empty_after_clean_dropped,
        "final_rows": len(work),
    }
    return work, stats
