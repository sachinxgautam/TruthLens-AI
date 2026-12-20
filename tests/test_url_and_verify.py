"""Tests for TruthLens AI URL verification, search providers, 4-way verdicts,
anti-syndication, SSRF protection, and Streamlit landing/result UI."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.search_service import (
    PROVIDER_GOOGLE_CSE,
    PROVIDER_GOOGLE_NEWS_RSS,
    PROVIDER_SERPAPI,
    SearchBatchResult,
    SearchHit,
    SearchProviderError,
    get_active_search_provider,
    search_news,
)
from src.url_extractor import (
    InvalidURLError,
    ResponseTooLargeError,
    SSRFBlockedError,
    classify_listing_url,
    extract_article_from_html,
    extract_headline_from_url,
    safe_fetch_bytes,
    validate_public_url,
)
from src.verify import (
    LABEL_CONTRADICTS,
    LABEL_INSUFFICIENT,
    LABEL_IRRELEVANT,
    LABEL_SUPPORTS,
    STATUS_CONFLICTING,
    STATUS_FAKE,
    STATUS_REAL,
    STATUS_UNVERIFIED,
    VerificationResult,
    canonicalize_credible_publisher,
    evaluate_news_candidates,
    extract_key_claims,
    verify_news_headline,
    verify_news_text,
    verify_news_url,
)


# ---------------------------------------------------------------------------
# 1. Search Provider Configuration & Rate Limit Handling
# ---------------------------------------------------------------------------

def test_search_provider_selection_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    assert get_active_search_provider() == PROVIDER_GOOGLE_NEWS_RSS

    monkeypatch.setenv("SERPAPI_API_KEY", "test-serp-key")
    assert get_active_search_provider() == PROVIDER_SERPAPI

    monkeypatch.setenv("GOOGLE_API_KEY", "test-gkey")
    monkeypatch.setenv("GOOGLE_CSE_ID", "test-cx")
    assert get_active_search_provider() == PROVIDER_GOOGLE_CSE


def test_search_rate_limit_raises_clean_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)

    public_addr = [(2, 1, 6, "", ("142.250.190.78", 443))]
    resp_429 = MagicMock()
    resp_429.status_code = 429
    resp_429.headers = {"Content-Type": "text/html"}
    resp_429.iter_content.return_value = [b"Rate limited"]
    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=resp_429):
            with pytest.raises(SearchProviderError, match="429"):
                search_news("test query")


# ---------------------------------------------------------------------------
# 2. Claim Extraction, Source Matching, Exclusion & Anti-Syndication
# ---------------------------------------------------------------------------

def test_extract_key_claims_generates_diverse_queries() -> None:
    article = (
        "Reserve Bank of India keeps repo rate unchanged at 6.5% in Mumbai.\n"
        "The central bank Governor said inflation remains a key concern in New Delhi."
    )
    claims = extract_key_claims(article)
    assert "Reserve Bank of India" in claims.headline
    assert "6.5%" in claims.numbers
    assert any("Reserve Bank of India" in e for e in claims.entities)
    assert len(claims.search_queries) >= 2


def test_credible_publisher_aliases_and_fact_checkers() -> None:
    assert canonicalize_credible_publisher("BBC News") == "BBC News"
    assert canonicalize_credible_publisher("Reuters") == "Reuters"
    assert canonicalize_credible_publisher("AP News") == "Associated Press"
    assert canonicalize_credible_publisher("The Hindu") == "The Hindu"
    assert canonicalize_credible_publisher("The Indian Express") == "The Indian Express"
    assert canonicalize_credible_publisher("NDTV") == "NDTV"
    assert canonicalize_credible_publisher("Snopes") == "Snopes"
    assert canonicalize_credible_publisher("Unverified Rumor Site") is None

    # Allowlisted Indian & international domains validated strictly
    assert canonicalize_credible_publisher("Deccan Herald", "https://www.deccanherald.com/india/story") == "Deccan Herald"
    assert canonicalize_credible_publisher("Moneycontrol.com", "https://www.moneycontrol.com/news/1") == "Moneycontrol"
    assert canonicalize_credible_publisher("ThePrint", "https://theprint.in/politics/1") == "ThePrint"
    assert canonicalize_credible_publisher("The New Indian Express", "https://www.newindianexpress.com/1") == "The New Indian Express"
    assert canonicalize_credible_publisher("India Today", "https://www.indiatoday.in/1") == "India Today"
    assert canonicalize_credible_publisher("The Tribune", "https://www.tribuneindia.com/1") == "The Tribune"
    assert canonicalize_credible_publisher("Financial Express", "https://www.financialexpress.com/1") == "The Financial Express"
    assert canonicalize_credible_publisher("News18", "https://www.news18.com/1") == "News18"
    assert canonicalize_credible_publisher("Firstpost", "https://www.firstpost.com/1") == "Firstpost"

    # Spoofed/fake domain mimicking a famous publisher name MUST be rejected
    assert canonicalize_credible_publisher("BBC News", "https://bbc-news-fake.example.com/article") is None
    assert canonicalize_credible_publisher("Deccan Herald", "https://deccanherald.fakeblog.xyz/post") is None
    assert canonicalize_credible_publisher("Reuters", "https://reuters-wire-mirror.net/story") is None


def test_excludes_original_publisher_and_collapses_syndicated_copies() -> None:
    text = "ISRO launches new earth observation satellite from Sriharikota"
    claims = extract_key_claims(text)
    candidates = [
        # Original publisher (BBC) -> must be excluded from independent count
        SearchHit(
            title="ISRO launches new earth observation satellite from Sriharikota - BBC News",
            publisher="BBC News",
            publisher_url="https://www.bbc.com",
            published_date="Fri, 18 Dec 2026 09:00:00 GMT",
            link="https://www.bbc.com/news/articles/isro1",
        ),
        # Two copied PTI reprints -> collapse to 1
        SearchHit(
            title="ISRO launches new earth observation satellite from Sriharikota (PTI) - NDTV",
            publisher="NDTV",
            publisher_url="https://www.ndtv.com",
            published_date="Fri, 18 Dec 2026 09:10:00 GMT",
            link="https://www.ndtv.com/isro1",
        ),
        SearchHit(
            title="ISRO launches new earth observation satellite from Sriharikota (PTI) - The Hindu",
            publisher="The Hindu",
            publisher_url="https://www.thehindu.com",
            published_date="Fri, 18 Dec 2026 09:15:00 GMT",
            link="https://www.thehindu.com/isro1",
        ),
        # Independent Reuters report with different headline wording -> 2nd independent confirmation
        SearchHit(
            title="India space agency ISRO puts earth observation satellite into orbit from Sriharikota - Reuters",
            publisher="Reuters",
            publisher_url="https://www.reuters.com",
            published_date="Fri, 18 Dec 2026 10:00:00 GMT",
            link="https://www.reuters.com/isro1",
        ),
        # 3rd independent confirmation -> satisfies >= 3 threshold for REAL
        SearchHit(
            title="Earth observation satellite launched successfully by ISRO from Sriharikota - Associated Press",
            publisher="Associated Press",
            publisher_url="https://apnews.com",
            published_date="Fri, 18 Dec 2026 10:30:00 GMT",
            link="https://apnews.com/isro1",
        ),
    ]
    res = evaluate_news_candidates(
        raw_text=text,
        claims=claims,
        candidates=candidates,
        exclude_publisher="BBC News",
        exclude_domain="bbc.com",
        resolve_links=False,
    )
    assert res.status == STATUS_REAL
    assert res.supporting_count == 3
    assert res.syndicated_collapsed_count == 1
    assert {s.source_name for s in res.matching_sources} == {"NDTV", "Reuters", "Associated Press"}


# ---------------------------------------------------------------------------
# 3. Four Verification Outcomes & Exact Event Matching Tests
# ---------------------------------------------------------------------------

def test_four_verification_verdicts() -> None:
    # 1. REAL (at least ONE trusted publisher confirms the same central claim)
    claims_real = extract_key_claims("Parliament approves clean energy grid bill in London")
    res_real = evaluate_news_candidates(
        raw_text="Parliament approves clean energy grid bill in London",
        claims=claims_real,
        candidates=[
            SearchHit("Parliament approves clean energy grid bill in London - BBC News", "BBC News", "https://bbc.com", "2026-12-18", "https://bbc.com/1"),
            SearchHit("UK lawmakers pass clean energy grid legislation in London - Reuters", "Reuters", "https://reuters.com", "2026-12-18", "https://reuters.com/1"),
            SearchHit("Clean energy grid bill cleared by UK Parliament in London - The Guardian", "The Guardian", "https://theguardian.com", "2026-12-18", "https://theguardian.com/1"),
        ],
    )
    assert res_real.status == STATUS_REAL
    assert res_real.supporting_count == 3
    assert res_real.contradicting_count == 0
    assert "Confirmed by 3 trusted news publishers" in res_real.short_explanation

    # 1b. Single trusted publisher confirmation is sufficient for REAL
    res_single_real = evaluate_news_candidates(
        raw_text="Parliament approves clean energy grid bill in London",
        claims=claims_real,
        candidates=[
            SearchHit("Parliament approves clean energy grid bill in London - BBC News", "BBC News", "https://bbc.com", "2026-12-18", "https://bbc.com/1"),
        ],
    )
    assert res_single_real.status == STATUS_REAL
    assert res_single_real.supporting_count == 1
    assert "Confirmed by BBC News" in res_single_real.short_explanation

    # 2. FAKE (trusted publisher explicitly fact-checks / disproves central claim)
    claims_fake = extract_key_claims("WHO orders mandatory global internet shutdown in Geneva")
    res_fake = evaluate_news_candidates(
        raw_text="WHO orders mandatory global internet shutdown in Geneva",
        claims=claims_fake,
        candidates=[
            SearchHit(
                "Fact check: Claim that WHO ordered global internet shutdown in Geneva is false - Reuters",
                "Reuters Fact Check",
                "https://reuters.com",
                "2026-12-18",
                "https://reuters.com/fc1",
            ),
        ],
    )
    assert res_fake.status == STATUS_FAKE
    assert res_fake.contradicting_count == 1
    assert res_fake.supporting_count == 0
    assert all(s.stance == "Contradicts" for s in res_fake.matching_sources)

    # 3. CONFLICTING REPORTS (supporting + disputing/opposing reports on same event)
    claims_conf = extract_key_claims("Central bank approves 5% interest rate hike in Tokyo")
    res_conf = evaluate_news_candidates(
        raw_text="Central bank approves 5% interest rate hike in Tokyo",
        claims=claims_conf,
        candidates=[
            SearchHit("Central bank approves 5% interest rate hike in Tokyo - Bloomberg", "Bloomberg", "https://bloomberg.com", "2026-12-18", "https://bloomberg.com/1"),
            SearchHit("Central bank denies 5% interest rate hike report in Tokyo - Reuters", "Reuters", "https://reuters.com", "2026-12-18", "https://reuters.com/1"),
        ],
    )
    assert res_conf.status == STATUS_CONFLICTING
    assert res_conf.supporting_count == 1
    assert res_conf.contradicting_count == 1

    # 4. UNVERIFIED (0 matching sources)
    claims_unv = extract_key_claims("Local town opens underwater tramway in 2026")
    res_unv = evaluate_news_candidates(raw_text="Local town opens underwater tramway in 2026", claims=claims_unv, candidates=[])
    assert res_unv.status == STATUS_UNVERIFIED
    assert "does not prove a claim is fake" in res_unv.short_explanation.lower()


def test_exact_event_matching_and_verdict_scenarios() -> None:
    claim_text = (
        "Pakistani troops opened fire first along the Punjab border in 2026, killing 2 civilians."
    )
    claims = extract_key_claims(claim_text)

    hindu_hit = SearchHit(
        title="BSF reports Pakistani troops opened fire first along Punjab border in 2026 - The Hindu",
        publisher="The Hindu",
        publisher_url="https://thehindu.com",
        published_date="Fri, 18 Dec 2026 08:00:00 GMT",
        link="https://thehindu.com/punjab-2026",
    )
    bbc_2026_hit = SearchHit(
        title="India-Pakistan clash: Pakistani Rangers opened fire first in 2026 Punjab border incident - BBC News",
        publisher="BBC News",
        publisher_url="https://bbc.com",
        published_date="Fri, 18 Dec 2026 09:00:00 GMT",
        link="https://bbc.com/punjab-2026",
    )
    toi_hit = SearchHit(
        title="Punjab border firing 2026: Pakistani forces fired first, officials say - The Times of India",
        publisher="The Times of India",
        publisher_url="https://timesofindia.indiatimes.com",
        published_date="Fri, 18 Dec 2026 10:00:00 GMT",
        link="https://timesofindia.indiatimes.com/punjab-2026",
    )
    bbc_old_kashmir_hit = SearchHit(
        title="Pakistan denies opening fire along Kashmir LoC in 2025 border clash - BBC News",
        publisher="BBC News",
        publisher_url="https://bbc.com",
        published_date="Thu, 08 May 2025 11:00:00 GMT",
        link="https://bbc.com/kashmir-2025",
    )
    ndtv_contradiction_hit = SearchHit(
        title="Punjab border incident 2026: Inquiry finds Indian forces opened fire first, not Pakistan - NDTV",
        publisher="NDTV",
        publisher_url="https://ndtv.com",
        published_date="Fri, 18 Dec 2026 12:00:00 GMT",
        link="https://ndtv.com/punjab-2026-probe",
    )

    # Case A: 3 relevant independent supporting sources -> REAL
    res_3_support = evaluate_news_candidates(
        raw_text=claim_text,
        claims=claims,
        candidates=[hindu_hit, bbc_2026_hit, toi_hit],
    )
    assert res_3_support.status == STATUS_REAL
    assert res_3_support.supporting_count == 3
    assert res_3_support.contradicting_count == 0
    assert "Confirmed by 3 trusted news publishers" in res_3_support.short_explanation

    # Case B: 3 supporting sources + 1 unrelated old 2025 Kashmir article -> still REAL
    # (Also ensures old 2025 BBC Kashmir report does NOT block 2026 BBC Punjab report!)
    res_with_old = evaluate_news_candidates(
        raw_text=claim_text,
        claims=claims,
        candidates=[bbc_old_kashmir_hit, hindu_hit, bbc_2026_hit, toi_hit],
    )
    assert res_with_old.status == STATUS_REAL
    assert res_with_old.supporting_count == 3
    assert res_with_old.contradicting_count == 0
    assert res_with_old.irrelevant_count >= 1
    assert all(s.headline != "Pakistan denies opening fire along Kashmir LoC in 2025 border clash" for s in res_with_old.matching_sources)

    # Case C: 3 supporting sources + strong direct contradiction on SAME 2026 Punjab event -> CONFLICTING REPORTS
    res_conflict = evaluate_news_candidates(
        raw_text=claim_text,
        claims=claims,
        candidates=[hindu_hit, bbc_2026_hit, toi_hit, ndtv_contradiction_hit],
    )
    assert res_conflict.status == STATUS_CONFLICTING
    assert res_conflict.supporting_count == 3
    assert res_conflict.contradicting_count == 1
    assert any(s.source_name == "NDTV" and s.classification_label == LABEL_CONTRADICTS for s in res_conflict.matching_sources)

    # Case D: 3 relevant independent contradicting sources (0 supporting) -> FAKE
    res_3_contra = evaluate_news_candidates(
        raw_text=claim_text,
        claims=claims,
        candidates=[
            ndtv_contradiction_hit,
            SearchHit(
                title="2026 Punjab border incident: Claim that Pakistan opened fire first is false - Alt News",
                publisher="Alt News",
                publisher_url="https://altnews.in",
                published_date="Fri, 18 Dec 2026 13:00:00 GMT",
                link="https://altnews.in/punjab-2026",
            ),
            SearchHit(
                title="Investigation refutes report that Pakistan fired first in 2026 Punjab border incident - The Indian Express",
                publisher="The Indian Express",
                publisher_url="https://indianexpress.com",
                published_date="Fri, 18 Dec 2026 14:00:00 GMT",
                link="https://indianexpress.com/punjab-2026",
            ),
        ],
    )
    assert res_3_contra.status == STATUS_FAKE
    assert res_3_contra.contradicting_count == 3
    assert res_3_contra.supporting_count == 0

    # Case E: 5 keyword-matching but unrelated articles -> UNVERIFIED
    keyword_unrelated = [
        SearchHit("India and Pakistan border firing history along Kashmir LoC in 2025 - BBC News", "BBC News", "https://bbc.com", "2025-05-08", "https://bbc.com/u1"),
        SearchHit("India Pakistan hold diplomatic border security talks in Islamabad - Reuters", "Reuters", "https://reuters.com", "2026-12-18", "https://reuters.com/u2"),
        SearchHit("Border guards review civilian safety and firing protocol in Gujarat - The Hindu", "The Hindu", "https://thehindu.com", "2026-12-18", "https://thehindu.com/u3"),
        SearchHit("Civilian casualty report rises after 2024 Manipur border incident - NDTV", "NDTV", "https://ndtv.com", "2024-07-10", "https://ndtv.com/u4"),
        SearchHit("Troops monitor ceasefire across international borders amid tension - Associated Press", "Associated Press", "https://apnews.com", "2026-12-18", "https://apnews.com/u5"),
    ]
    res_5_unrelated = evaluate_news_candidates(
        raw_text=claim_text,
        claims=claims,
        candidates=keyword_unrelated,
    )
    assert res_5_unrelated.status == STATUS_UNVERIFIED
    assert res_5_unrelated.supporting_count == 0
    assert res_5_unrelated.contradicting_count == 0

    # Case F: Duplicate / syndicated wire reports -> count only once (1 unique trusted source -> REAL)
    syndicated_hits = [
        SearchHit("Pakistani troops opened fire first along Punjab border in 2026 (PTI) - NDTV", "NDTV", "https://ndtv.com", "2026-12-18", "https://ndtv.com/s1"),
        SearchHit("Pakistani troops opened fire first along Punjab border in 2026 (PTI) - The Hindu", "The Hindu", "https://thehindu.com", "2026-12-18", "https://thehindu.com/s2"),
        SearchHit("Pakistani troops opened fire first along Punjab border in 2026 (PTI) - Hindustan Times", "Hindustan Times", "https://hindustantimes.com", "2026-12-18", "https://hindustantimes.com/s3"),
    ]
    res_synd = evaluate_news_candidates(
        raw_text=claim_text,
        claims=claims,
        candidates=syndicated_hits,
    )
    assert res_synd.supporting_count == 1
    assert res_synd.syndicated_collapsed_count == 2
    assert res_synd.status == STATUS_REAL

    # Case G: Even 1 genuine trusted source (e.g., Deccan Herald alone on Uddhav Thackeray & NCP-SP) -> REAL
    uddhav_headline = "Sena (UBT) workers do not want alliance with NCP (SP) to continue: Uddhav Thackeray"
    uddhav_claims = extract_key_claims(uddhav_headline, explicit_headline=uddhav_headline)
    res_dh = evaluate_news_candidates(
        raw_text=uddhav_headline,
        claims=uddhav_claims,
        candidates=[
            SearchHit(
                title="Sena (UBT) workers don't want alliance with NCP (SP) to continue: Uddhav Thackeray - Deccan Herald",
                publisher="Deccan Herald",
                publisher_url="https://www.deccanherald.com",
                published_date="Sat, 19 Dec 2026 10:26:57 GMT",
                link="https://www.deccanherald.com/india/maharashtra/uddhav-thackeray-ncp-sp-1",
            ),
            # Opinion piece must be excluded
            SearchHit(
                title="Opinion: Why alliance politics in Maharashtra is shifting - The Hindu",
                publisher="The Hindu",
                publisher_url="https://www.thehindu.com",
                published_date="Sat, 19 Dec 2026 11:00:00 GMT",
                link="https://www.thehindu.com/opinion/maharashtra-alliance",
            ),
            # Spoofed domain claiming a trusted name must be rejected
            SearchHit(
                title="Sena (UBT) workers don't want alliance with NCP (SP) to continue: Uddhav Thackeray - BBC News",
                publisher="BBC News",
                publisher_url="https://bbc-fake-news.example.com",
                published_date="Sat, 19 Dec 2026 11:30:00 GMT",
                link="https://bbc-fake-news.example.com/uddhav",
            ),
        ],
    )
    assert res_dh.status == STATUS_REAL
    assert res_dh.supporting_count == 1
    assert [s.source_name for s in res_dh.matching_sources] == ["Deccan Herald"]

    # Case H: Fabricated headline with only tangential topic article -> UNVERIFIED
    fab_headline = "NASA confirms discovery of alien city beneath Antarctica in 2026"
    fab_claims = extract_key_claims(fab_headline, explicit_headline=fab_headline)
    res_fab_unv = evaluate_news_candidates(
        raw_text=fab_headline,
        claims=fab_claims,
        candidates=[
            SearchHit(
                title="NASA confirms faster melting of ice shelves beneath Antarctica in 2026 - BBC News",
                publisher="BBC News",
                publisher_url="https://www.bbc.com",
                published_date="Sat, 19 Dec 2026 10:00:00 GMT",
                link="https://www.bbc.com/science/antarctica-ice-2026",
            )
        ],
    )
    assert res_fab_unv.status == STATUS_UNVERIFIED
    assert res_fab_unv.supporting_count == 0
    assert LABEL_SUPPORTS in {c.label for c in res_dh.classified_candidates}
    assert {LABEL_IRRELEVANT, LABEL_INSUFFICIENT} & {c.label for c in res_with_old.classified_candidates}


# ---------------------------------------------------------------------------
# 4. End-to-End URL Pipeline, Blocked Handling, Extraction & SSRF Tests
# ---------------------------------------------------------------------------

def test_verify_news_url_success_and_blocked_fallback() -> None:
    bbc_html = """
    <html><head>
      <link rel="canonical" href="https://www.bbc.com/news/articles/cm879zv1v791o" />
      <meta property="og:type" content="article" />
      <meta property="og:title" content="Global climate summit reaches new finance deal" />
      <meta property="og:site_name" content="BBC News" />
      <meta property="article:published_time" content="2026-12-18T10:00:00Z" />
    </head><body><article>
      <h1>Global climate summit reaches new finance deal</h1>
      <p>Delegates from more than 190 countries agreed on a new climate finance framework on Thursday after two weeks of negotiations.</p>
      <p>Ministers confirmed measurable emissions targets and clean grid investment rules starting next year.</p>
    </article></body></html>
    """
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    ok_resp.iter_content.return_value = [bbc_html.encode("utf-8")]

    mock_batch = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit("Global climate summit reaches new finance deal - BBC News", "BBC News", "https://bbc.com", "2026-12-18", "https://bbc.com/a"),
            SearchHit("Climate summit nations agree new finance framework - Reuters", "Reuters", "https://reuters.com", "2026-12-18", "https://reuters.com/a"),
            SearchHit("190 countries back climate finance deal at global summit - Associated Press", "Associated Press", "https://apnews.com", "2026-12-18", "https://apnews.com/a"),
            SearchHit("Delegates reach global climate finance deal after marathon talks - The Guardian", "The Guardian", "https://theguardian.com", "2026-12-18", "https://theguardian.com/a"),
        ],
    )
    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=ok_resp):
            with patch("src.verify.search_news", return_value=mock_batch):
                res = verify_news_url("https://www.bbc.com/news/articles/cm879zv1v791o", resolve_links=False)

    assert res.status == STATUS_REAL
    assert res.extracted_article is not None
    assert res.extracted_article.is_success
    assert {s.source_name for s in res.matching_sources} == {"Reuters", "Associated Press", "The Guardian"}

    # Blocked HTTP 403 with NO search corroboration must return verification_completed=False (never FAKE)
    resp_403 = MagicMock()
    resp_403.status_code = 403
    resp_403.headers = {"Content-Type": "text/html"}
    resp_403.iter_content.return_value = [b"Forbidden"]
    empty_search = SearchBatchResult(provider_name=PROVIDER_GOOGLE_NEWS_RSS, hits=[])
    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=resp_403):
            with patch("src.verify.search_news", return_value=empty_search):
                blocked_res = verify_news_url("https://timesofindia.indiatimes.com/india/blocked-story-2026-12-18/")

    assert blocked_res.verification_completed is False
    assert blocked_res.status == STATUS_UNVERIFIED
    assert blocked_res.extracted_article is not None
    assert not blocked_res.extracted_article.is_success
    assert blocked_res.extracted_article.fetch_status == "paywalled_or_blocked"
    assert blocked_res.extracted_article.http_status == 403
    assert blocked_res.extracted_article.status_message == (
        "We couldn't access this article automatically. Please paste the article text below."
    )

    # Blocked HTTP 403 on valid NDTV URL with independent coverage -> auto-verifies as REAL without manual paste
    ndtv_search_hits = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit(
                "Uddhav Thackeray hints at ending alliance with NCP-SP - NDTV",
                "NDTV",
                "https://www.ndtv.com",
                "Sun, 20 Dec 2026 03:57:42 GMT",
                "https://www.ndtv.com/india-news/uddhav-1",
            ),
            SearchHit(
                "Sena (UBT) workers don't want alliance with NCP (SP) to continue: Uddhav Thackeray - Deccan Herald",
                "Deccan Herald",
                "https://www.deccanherald.com",
                "Sat, 19 Dec 2026 10:26:57 GMT",
                "https://www.deccanherald.com/india/uddhav-1",
            ),
            SearchHit(
                "Uddhav signals Shiv Sena (UBT) may part ways with Pawar's NCP (SP) - The Indian Express",
                "The Indian Express",
                "https://indianexpress.com",
                "Sat, 19 Dec 2026 12:07:14 GMT",
                "https://indianexpress.com/india/uddhav-1",
            ),
        ],
    )
    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=resp_403):
            with patch("src.verify.search_news", return_value=ndtv_search_hits):
                ndtv_auto_res = verify_news_url(
                    "https://www.ndtv.com/india-news/uddhav-thackeray-hints-at-ending-alliance-with-ncp-sp-1212126",
                    resolve_links=False,
                )

    assert ndtv_auto_res.verification_completed is True
    assert ndtv_auto_res.status == STATUS_REAL
    assert ndtv_auto_res.supporting_count >= 1
    assert any(s.source_name == "Deccan Herald" for s in ndtv_auto_res.matching_sources)
    assert all(s.source_name != "NDTV" for s in ndtv_auto_res.matching_sources)

    # Empty text must never run search
    with patch("src.verify.search_news") as mock_search_empty:
        empty_res = verify_news_text("   ")
        mock_search_empty.assert_not_called()
    assert empty_res.verification_completed is False

    # Search failure must never report verification_completed=True
    with patch("src.verify.search_news", side_effect=SearchProviderError("Search API down")):
        err_res = verify_news_text("Parliament approves clean energy grid bill in London")
    assert err_res.verification_completed is False
    assert err_res.search_error is not None


def test_publisher_bs4_fallback_and_url_slug_extraction() -> None:
    ndtv_html = """
    <html><head>
      <meta property="og:title" content="ISRO tests reusable launch vehicle in Karnataka" />
      <meta property="og:site_name" content="NDTV" />
      <meta name="description" content="ISRO conducted a successful landing test for its reusable launch vehicle in Chitradurga, Karnataka." />
      <meta property="article:published_time" content="2026-12-20T08:00:00Z" />
    </head><body>
      <div id="ins_storybody">
        <p>The Indian Space Research Organisation completed an autonomous landing test of its Pushpak reusable launch vehicle on Sunday morning.</p>
        <p>Engineers confirmed all navigation and telemetry parameters operated nominally at the Chitradurga aeronautical test range.</p>
      </div>
    </body></html>
    """
    with patch("src.url_extractor.trafilatura.bare_extraction", return_value=None):
        ext = extract_article_from_html(
            ndtv_html,
            input_url="https://www.ndtv.com/india-news/isro-tests-reusable-launch-vehicle-123456",
            resolved_url="https://www.ndtv.com/india-news/isro-tests-reusable-launch-vehicle-123456",
            final_url="https://www.ndtv.com/india-news/isro-tests-reusable-launch-vehicle-123456",
        )
    assert ext.is_success
    assert ext.publisher == "NDTV"
    assert "Pushpak reusable launch vehicle" in ext.article_text

    assert (
        extract_headline_from_url(
            "https://www.ndtv.com/india-news/what-is-chilla-i-kalan-kashmirs-harshest-40-day-winter-period-explained-12490373"
        )
        == "what is chilla i kalan kashmirs harshest 40 day winter period explained"
    )
    assert (
        extract_headline_from_url(
            "https://timesofindia.indiatimes.com/india/india-rejects-claims/articleshow/110000000.cms"
        )
        == "india rejects claims"
    )
    assert extract_headline_from_url("https://www.bbc.com/news/articles/cwx2e25pp62vo") == ""


@pytest.mark.parametrize("bad_url", ["", "ftp://example.com", "http://127.0.0.1/admin", "http://localhost/x"])
def test_ssrf_and_invalid_urls_blocked(bad_url: str) -> None:
    with pytest.raises((InvalidURLError, SSRFBlockedError)):
        validate_public_url(bad_url)


def test_listing_url_detected() -> None:
    is_listing, _ = classify_listing_url("https://www.bbc.com/news/world")
    assert is_listing is True


def test_oversized_response_rejected() -> None:
    public_addr = [(2, 1, 6, "", ("142.250.190.78", 443))]
    big_resp = MagicMock()
    big_resp.status_code = 200
    big_resp.headers = {"Content-Type": "text/html", "Content-Length": str(20 * 1024 * 1024)}
    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=big_resp):
            with pytest.raises(ResponseTooLargeError):
                safe_fetch_bytes("https://news.google.com/rss/search?q=test")


# ---------------------------------------------------------------------------
# 5. End-to-End Streamlit AppTest User Journey
# ---------------------------------------------------------------------------

def test_streamlit_landing_url_verification_and_fallback_journey() -> None:
    from streamlit.testing.v1 import AppTest

    project_root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Clean landing page: 1 URL input + 1 Verify News button, zero ML widgets
    assert len(at.text_input) == 1
    assert [b.label for b in at.button] == ["Verify News"]
    assert len(at.selectbox) == 0
    assert len(at.slider) == 0

    # Empty URL warning
    at.button[0].click().run()
    assert any("Please paste a news article URL" in w.value for w in at.warning)

    # Blocked URL triggers fallback paste-text flow
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    resp_403 = MagicMock()
    resp_403.status_code = 403
    resp_403.headers = {"Content-Type": "text/html"}
    resp_403.iter_content.return_value = [b"Forbidden"]

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=resp_403):
            with patch("src.verify.search_news", return_value=SearchBatchResult(PROVIDER_GOOGLE_NEWS_RSS, [])):
                at.text_input[0].set_value("https://timesofindia.indiatimes.com/india/some-story-2026-12-18/").run()
                at.button[0].click().run()

    assert not at.exception
    assert at.session_state["show_text_fallback"] is True
    assert at.session_state["verification_result"].verification_completed is False
    assert at.status[0].label == "Article extraction failed"
    assert at.status[0].state == "error"
    assert any(
        w.value == "We couldn't access this article automatically. Please paste the article text below."
        for w in at.warning
    )
    assert len(at.text_area) == 1
    # Must NOT render a verdict card when extraction failed
    assert not any("verification result" in m.value.lower() for m in at.markdown)

    # Fallback pasted text verified as REAL via mocked search_news
    mock_batch = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit("Parliament passes clean energy bill in London - BBC News", "BBC News", "https://bbc.com", "2026-12-18", "https://bbc.com/1"),
            SearchHit("Lawmakers pass clean energy legislation in London - Reuters", "Reuters", "https://reuters.com", "2026-12-18", "https://reuters.com/1"),
            SearchHit("UK Parliament backs clean energy bill in London vote - The Guardian", "The Guardian", "https://theguardian.com", "2026-12-18", "https://theguardian.com/1"),
        ],
    )
    with patch("src.verify.search_news", return_value=mock_batch):
        at.text_area[0].set_value("Parliament passes clean energy bill in London today.").run()
        verify_pasted_btn = next(b for b in at.button if b.label == "Verify Pasted Text")
        verify_pasted_btn.click().run()

    assert not at.exception
    assert at.status[0].label == "Verification complete"
    assert at.status[0].state == "complete"
    assert at.session_state["verification_result"].verification_completed is True
    assert at.session_state["verification_result"].status == STATUS_REAL
    assert at.session_state["verification_result"].supporting_count == 3
    assert "Confirmed by 3 trusted news publishers" in at.session_state["verification_result"].short_explanation
    assert any("verification result" in m.value.lower() for m in at.markdown)


# ---------------------------------------------------------------------------
# 6. Headline Verification Mode: Backend Parity, Edge Cases & UI Journey
# ---------------------------------------------------------------------------

def test_verify_news_headline_scenarios_and_parity() -> None:
    # Empty or too-short headline never calls search_news
    with patch("src.verify.search_news") as mock_search:
        res_empty = verify_news_headline("   ")
        res_short = verify_news_headline("Breaking")
        mock_search.assert_not_called()
    assert res_empty.verification_completed is False
    assert res_short.verification_completed is False
    assert res_empty.status == STATUS_UNVERIFIED

    # Search provider failure / rate limit fails cleanly without VERIFICATION_COMPLETED
    with patch("src.verify.search_news", side_effect=SearchProviderError("HTTP 429 rate limited")):
        res_err = verify_news_headline("Parliament approves clean energy grid bill in London")
    assert res_err.verification_completed is False
    assert res_err.search_error is not None
    assert "429" in res_err.search_error

    # Headline returning 0 credible matches -> UNVERIFIED
    empty_batch = SearchBatchResult(provider_name=PROVIDER_GOOGLE_NEWS_RSS, hits=[])
    with patch("src.verify.search_news", return_value=empty_batch):
        res_none = verify_news_headline("Local town opens underwater tramway in 2026", resolve_links=False)
    assert res_none.verification_completed is True
    assert res_none.status == STATUS_UNVERIFIED
    assert res_none.supporting_count == 0

    # Parity test: verify_news_url and verify_news_headline produce identical VerificationResult schema & verdict
    headline = "Global climate summit reaches new finance deal in 2026"
    shared_hits = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit("Global climate summit reaches new finance deal in 2026 - Reuters", "Reuters", "https://reuters.com", "2026-12-18", "https://reuters.com/c1"),
            SearchHit("190 nations agree global climate finance deal in 2026 - Associated Press", "Associated Press", "https://apnews.com", "2026-12-18", "https://apnews.com/c2"),
            SearchHit("Global climate finance deal approved at 2026 summit - The Guardian", "The Guardian", "https://theguardian.com", "2026-12-18", "https://theguardian.com/c3"),
            SearchHit("Climate summit deal signed in 2025 Madrid talks - Al Jazeera", "Al Jazeera", "https://aljazeera.com", "2025-11-10", "https://aljazeera.com/old"),
        ],
    )
    bbc_html = """
    <html><head>
      <link rel="canonical" href="https://www.bbc.com/news/articles/climate2026" />
      <meta property="og:type" content="article" />
      <meta property="og:title" content="Global climate summit reaches new finance deal in 2026" />
      <meta property="og:site_name" content="BBC News" />
      <meta property="article:published_time" content="2026-12-18T10:00:00Z" />
    </head><body><article>
      <h1>Global climate summit reaches new finance deal in 2026</h1>
      <p>Global climate summit reaches new finance deal in 2026 after delegates from 190 nations backed emissions investment targets.</p>
      <p>Clean grid financing rules take effect next year following final talks.</p>
    </article></body></html>
    """
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    ok_resp.iter_content.return_value = [bbc_html.encode("utf-8")]

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=ok_resp):
            with patch("src.verify.search_news", return_value=shared_hits):
                url_res = verify_news_url("https://www.bbc.com/news/articles/climate2026", resolve_links=False)

    with patch("src.verify.search_news", return_value=shared_hits):
        headline_res = verify_news_headline(headline, resolve_links=False)

    assert type(url_res) is VerificationResult
    assert type(headline_res) is VerificationResult
    assert set(url_res.__dataclass_fields__.keys()) == set(headline_res.__dataclass_fields__.keys())
    assert url_res.status == headline_res.status == STATUS_REAL
    assert url_res.supporting_count == headline_res.supporting_count == 3
    assert url_res.contradicting_count == headline_res.contradicting_count == 0
    assert "Confirmed by 3 trusted news publishers" in headline_res.short_explanation


def test_streamlit_headline_verification_journey() -> None:
    from streamlit.testing.v1 import AppTest

    project_root = Path(__file__).resolve().parent.parent
    at = AppTest.from_file(str(project_root / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception

    # Segmented control offers both URL and Headline modes
    mode_ctrl = at.segmented_control(key="verification_mode")
    assert mode_ctrl.options == ["Verify Using News URL", "Verify Using News Headline"]

    # Switch to Headline mode
    mode_ctrl.set_value("Verify Using News Headline").run()
    assert not at.exception
    assert at.text_input[0].label == "Enter news headline"
    assert [b.label for b in at.button] == ["Search & Verify News"]

    # Empty headline warning
    at.button[0].click().run()
    assert any("Please enter a news headline" in w.value for w in at.warning)

    # Search error must NEVER show "Verification complete"
    with patch("src.verify.search_news", side_effect=SearchProviderError("Search service unreachable")):
        at.text_input[0].set_value("Pakistani troops opened fire first along Punjab border in 2026").run()
        at.button[0].click().run()
    assert not at.exception
    assert at.status[0].label == "Verification could not be completed"
    assert at.status[0].state == "error"
    assert at.session_state["verification_result"].verification_completed is False
    assert any("search failed" in err.value.lower() for err in at.error)

    # Valid headline search returns REAL with shared result UI
    mock_batch = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit("BSF reports Pakistani troops opened fire first along Punjab border in 2026 - The Hindu", "The Hindu", "https://thehindu.com", "2026-12-18", "https://thehindu.com/1"),
            SearchHit("Pakistani Rangers opened fire first in 2026 Punjab border incident - BBC News", "BBC News", "https://bbc.com", "2026-12-18", "https://bbc.com/1"),
            SearchHit("Punjab border firing 2026: Pakistani forces fired first, officials say - The Times of India", "The Times of India", "https://timesofindia.indiatimes.com", "2026-12-18", "https://timesofindia.indiatimes.com/1"),
            SearchHit("Pakistan denies firing along Kashmir LoC in 2025 clash - BBC News", "BBC News", "https://bbc.com", "2025-05-08", "https://bbc.com/old"),
        ],
    )
    with patch("src.verify.search_news", return_value=mock_batch):
        at.text_input[0].set_value("Pakistani troops opened fire first along Punjab border in 2026").run()
        at.button[0].click().run()

    assert not at.exception
    assert at.status[0].label == "Verification complete"
    assert at.status[0].state == "complete"
    res = at.session_state["verification_result"]
    assert res.verification_completed is True
    assert res.status == STATUS_REAL
    assert res.supporting_count == 3
    assert res.contradicting_count == 0
    assert any("verification result" in m.value.lower() for m in at.markdown)
    assert any("verified using these news sources" in m.value.lower() for m in at.markdown)


# ---------------------------------------------------------------------------
# 7. Semantic Claim Polarity, Negation & Fact-Check Debunk Regression Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "debunk_headline",
    [
        "PIB debunks claim that Pakistani hackers crippled 70% of India's power grid - Hindustan Times",
        "False claim circulates that Pakistani hackers crippled 70% of India's power grid - Alt News",
        "Fake news alert: Claim that 70% of India's power grid was crippled is untrue - NDTV",
        "No evidence that Pakistani hackers crippled 70% of India's power grid - Reuters",
        "Misleading post claims Pakistani hackers crippled 70% of India's power grid - BBC News",
        "Fact check: Claim that 70% of India's power grid was crippled by hackers is fabricated - BOOM Live",
        "Government rejects the claim that hackers crippled 70% of India's power grid as baseless misinformation - The Hindu",
        "Viral claim that 70% of India's power grid was crippled is not true - India Today",
    ],
)
def test_debunk_and_fact_check_cues_return_fake_in_headline_and_url_modes(debunk_headline: str) -> None:
    claim = "Pakistani hackers crippled 70% of India's power grid"
    pub_name = debunk_headline.rsplit(" - ", 1)[-1]
    domain_map = {
        "Hindustan Times": "https://www.hindustantimes.com",
        "Alt News": "https://www.altnews.in",
        "NDTV": "https://www.ndtv.com",
        "Reuters": "https://www.reuters.com",
        "BBC News": "https://www.bbc.com",
        "BOOM Live": "https://www.boomlive.in",
        "The Hindu": "https://www.thehindu.com",
        "India Today": "https://www.indiatoday.in",
    }
    pub_url = domain_map[pub_name]
    mock_batch = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit(
                title=debunk_headline,
                publisher=pub_name,
                publisher_url=pub_url,
                published_date="Sun, 20 Dec 2026 09:00:00 GMT",
                link=f"{pub_url}/power-grid-factcheck",
            ),
            # Unrelated cybersecurity story sharing keywords must NOT become supporting evidence
            SearchHit(
                title="India strengthens power grid cybersecurity guidelines after global hacker warnings - The Indian Express",
                publisher="The Indian Express",
                publisher_url="https://indianexpress.com",
                published_date="Sun, 20 Dec 2026 08:00:00 GMT",
                link="https://indianexpress.com/india/power-grid-guidelines",
            ),
        ],
    )

    # Headline mode
    with patch("src.verify.search_news", return_value=mock_batch):
        hl_res = verify_news_headline(claim, resolve_links=False)

    assert hl_res.status == STATUS_FAKE
    assert hl_res.supporting_count == 0
    assert hl_res.contradicting_count == 1
    assert hl_res.matching_sources[0].source_name == pub_name
    assert hl_res.matching_sources[0].stance == "Contradicts"
    assert hl_res.matching_sources[0].classification_label == LABEL_CONTRADICTS

    # URL mode with accessible Times of India article advancing the affirmative claim
    toi_html = """
    <html><head>
      <link rel="canonical" href="https://timesofindia.indiatimes.com/india/pakistani-hackers-crippled-70-of-indias-power-grid/articleshow/99988877.cms" />
      <meta property="og:type" content="article" />
      <meta property="og:title" content="Pakistani hackers crippled 70% of India's power grid" />
      <meta property="og:site_name" content="The Times of India" />
    </head><body><article>
      <h1>Pakistani hackers crippled 70% of India's power grid</h1>
      <p>Reports claimed that Pakistani hackers crippled 70% of India's power grid during a major cyber operation, disrupting electricity supply.</p>
      <p>Even though some viral posts mentioned online speculation, the report stated massive outage figures.</p>
    </article></body></html>
    """
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    ok_resp.iter_content.return_value = [toi_html.encode("utf-8")]

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=ok_resp):
            with patch("src.verify.search_news", return_value=mock_batch):
                url_res = verify_news_url(
                    "https://timesofindia.indiatimes.com/india/pakistani-hackers-crippled-70-of-indias-power-grid/articleshow/99988877.cms",
                    resolve_links=False,
                )

    assert url_res.status == STATUS_FAKE
    assert url_res.supporting_count == 0
    assert url_res.contradicting_count == 1
    assert url_res.matching_sources[0].stance == "Contradicts"


def test_page_excerpt_recheck_catches_hidden_debunk_in_description() -> None:
    """When headline looks neutral/ambiguous, full page description/text flips stance to CONTRADICTS -> FAKE."""
    claim = "Pakistani hackers crippled 70% of India's power grid"
    mock_batch = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit(
                title="Pakistani hackers crippled 70% of India's power grid? Here is what PIB said - Hindustan Times",
                publisher="Hindustan Times",
                publisher_url="https://www.hindustantimes.com",
                published_date="Sun, 20 Dec 2026 09:00:00 GMT",
                link="https://www.hindustantimes.com/india-news/power-grid-pib-check-101.html",
            )
        ],
    )
    ht_html = """
    <html><head>
      <meta property="og:title" content="Pakistani hackers crippled 70% of India's power grid? Here is what PIB said" />
      <meta name="description" content="PIB debunks the claim as fake news and misinformation with no evidence of any 70% power grid outage." />
      <meta property="og:type" content="article" />
      <meta property="og:site_name" content="Hindustan Times" />
    </head><body><article>
      <p>The government's Press Information Bureau called the viral claim completely false and baseless, stating India's power grid operated normally.</p>
    </article></body></html>
    """
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    ok_resp.iter_content.return_value = [ht_html.encode("utf-8")]

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=ok_resp):
            with patch("src.verify.search_news", return_value=mock_batch):
                res = verify_news_headline(claim, resolve_links=True)

    assert res.status == STATUS_FAKE
    assert res.supporting_count == 0
    assert res.contradicting_count == 1
    assert res.matching_sources[0].stance == "Contradicts"


def test_background_body_negation_does_not_create_false_conflict() -> None:
    """Conversational negations ('was not', 'never') in body prose must NOT override supporting headlines as CONFLICTING."""
    claim = "Congress overrides veto on Epstein files release law"
    mock_batch = SearchBatchResult(
        provider_name=PROVIDER_GOOGLE_NEWS_RSS,
        hits=[
            SearchHit(
                title="Congress overrides veto to enact Epstein files release law - Deutsche Welle",
                publisher="Deutsche Welle",
                publisher_url="https://www.dw.com",
                published_date="Sun, 20 Dec 2026 09:00:00 GMT",
                link="https://www.dw.com/en/epstein-files-law-1",
            )
        ],
    )
    dw_html = """
    <html><head>
      <meta property="og:title" content="Congress overrides veto to enact Epstein files release law" />
      <meta name="description" content="Lawmakers enacted the measure after overriding the presidential veto." />
      <meta property="og:type" content="article" />
      <meta property="og:site_name" content="Deutsche Welle" />
    </head><body><article>
      <p>The bill was not expected to pass unanimously earlier this year, and officials said certain sealed names were never publicly released previously.</p>
    </article></body></html>
    """
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.headers = {"Content-Type": "text/html; charset=utf-8"}
    ok_resp.iter_content.return_value = [dw_html.encode("utf-8")]

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=ok_resp):
            with patch("src.verify.search_news", return_value=mock_batch):
                res = verify_news_headline(claim, resolve_links=True)

    assert res.status == STATUS_REAL
    assert res.supporting_count == 1
    assert res.contradicting_count == 0


@pytest.mark.parametrize(
    ("wrapper_headline", "expected_claim"),
    [
        (
            "Claim that 70% of India’s power grid hit by Pakistan cyberattack is fake: PIB",
            "70% of India’s power grid hit by Pakistan cyberattack",
        ),
        (
            "PIB debunks claim that Pakistani hackers crippled 70% of India's power grid",
            "Pakistani hackers crippled 70% of India's power grid",
        ),
        (
            "Fact check: Claim that nationwide blackout hit Mumbai is false",
            "nationwide blackout hit Mumbai",
        ),
        (
            "New Rs 1,000 note with temple design? PIB Fact Check debunks viral claim",
            "New Rs 1,000 note with temple design",
        ),
        (
            "New Rs 1,000 Note With Temple Image Goes Viral, PIB Fact Check Reveals The Truth",
            "New Rs 1,000 Note With Temple Image",
        ),
    ],
)
def test_meta_debunk_wrapper_headlines_unwrap_to_underlying_claim(
    wrapper_headline: str, expected_claim: str
) -> None:
    claims = extract_key_claims(wrapper_headline, explicit_headline=wrapper_headline)
    assert claims.headline == expected_claim


def test_blocked_meta_debunk_url_unwraps_claim_and_returns_fake() -> None:
    """When a publisher URL (e.g. TOI) returns 403 and its recovered headline
    explicitly says a viral claim 'is fake', the verifier must unwrap the
    underlying claim so retrieved debunking reports (HT, Financial Express,
    News18) classify as CONTRADICTS and return FAKE, never REAL."""
    toi_url = (
        "https://timesofindia.indiatimes.com/india/"
        "claim-that-70-of-indias-power-grid-hit-by-pakistan-cyberattack-is-fake-pib/"
        "articleshow/121046592.cms"
    )
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]
    blocked_resp = MagicMock()
    blocked_resp.status_code = 403
    blocked_resp.headers = {"Content-Type": "text/html"}

    recovered_hit = SearchHit(
        title="Claim that 70% of India’s power grid hit by Pakistan cyberattack is fake: PIB - Times of India",
        publisher="Times of India",
        publisher_url="https://timesofindia.indiatimes.com",
        published_date="Sat, 10 May 2025 07:00:00 GMT",
        link=toi_url,
    )
    search_hits = [
        recovered_hit,
        SearchHit(
            title="PIB debunks claim that Pakistani hackers crippled 70% of India’s power grid | Trending - Hindustan Times",
            publisher="Hindustan Times",
            publisher_url="https://www.hindustantimes.com",
            published_date="Wed, 14 May 2025 07:00:00 GMT",
            link="https://www.hindustantimes.com/trending/pib-debunks-claim-power-grid.html",
        ),
        SearchHit(
            title="Fact Check: Did Pak launch a cyber attack on India’s electricity grid? - The Financial Express",
            publisher="The Financial Express",
            publisher_url="https://www.financialexpress.com",
            published_date="Sat, 10 May 2025 07:00:00 GMT",
            link="https://www.financialexpress.com/india-news/fact-check-cyber-attack.html",
        ),
        SearchHit(
            title="‘Hacking Through Fake News’ Alert Issued Amid Viral Video On ‘Pak Taking Over India’s Power System’ - News18",
            publisher="News18",
            publisher_url="https://www.news18.com",
            published_date="Tue, 13 May 2025 07:00:00 GMT",
            link="https://www.news18.com/viral/hack-through-fake-news-power.html",
        ),
    ]
    batch = SearchBatchResult(provider_name=PROVIDER_GOOGLE_NEWS_RSS, hits=search_hits)

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", return_value=blocked_resp):
            with patch("src.verify.search_news", return_value=batch):
                res = verify_news_url(toi_url, resolve_links=False)

    assert res.status == STATUS_FAKE
    assert res.supporting_count == 0
    assert res.contradicting_count == 3
    assert all(src.classification_label == LABEL_CONTRADICTS for src in res.matching_sources)
    assert any(src.source_name == "Hindustan Times" for src in res.matching_sources)


def test_question_fact_check_url_and_economic_times_debunks_return_fake() -> None:
    """
    Regression test for question-framed fact-check URLs (e.g., TOI
    '.../new-rs-1000-note-with-temple-design-pib-fact-check-debunks-viral-claim/...'):
    - Retrieved Economic Times reports ('no RBI announcement' / debunk in body)
      must classify as CONTRADICTS (never SUPPORTS).
    - Different currency denomination hits (Rs 10 note) must be IRRELEVANT.
    - Final verdict must be FAKE with supporting_count == 0.
    """
    toi_url = (
        "https://timesofindia.indiatimes.com/india/"
        "new-rs-1000-note-with-temple-design-pib-fact-check-debunks-viral-claim/"
        "articleshow/135230520.cms"
    )
    et_url = (
        "https://m.economictimes.com/news/india/"
        "new-rs-1000-note-with-temple-image-in-india-govt-clarifies-on-viral-claim/"
        "articleshow/135227291.cms"
    )
    et_html = """
    <html><head>
      <link rel="canonical" href="https://m.economictimes.com/news/india/new-rs-1000-note-with-temple-image-in-india-govt-clarifies-on-viral-claim/articleshow/135227291.cms" />
      <meta property="og:type" content="article" />
      <meta property="og:title" content="New Rs 1,000 note with temple image in India? Govt clarifies on viral claim" />
      <meta name="description" content="PIB Fact Check has clarified that no announcement from the Reserve Bank of India supports this claim." />
    </head><body><article>
      <h1>New Rs 1,000 note with temple image in India? Govt clarifies on viral claim</h1>
      <p>The Press Information Bureau's (PIB) Fact Check unit on Tuesday debunked the claims, clarifying that the Reserve Bank of India (RBI) has made no announcement regarding the issuance of a new Rs 1,000 note.</p>
      <p>However, PIB Fact Check said the claim was fake and that the RBI had made no announcement about issuing a new Rs 1,000 currency note.</p>
    </article></body></html>
    """
    public_addr = [(2, 1, 6, "", ("151.101.0.81", 443))]

    def _mock_get(url: str, *args, **kwargs):
        resp = MagicMock()
        if "timesofindia.indiatimes.com" in url:
            resp.status_code = 403
            resp.headers = {"Content-Type": "text/html"}
            return resp
        resp.status_code = 200
        resp.url = et_url
        resp.headers = {"Content-Type": "text/html; charset=utf-8"}
        resp.iter_content.return_value = [et_html.encode("utf-8")]
        return resp

    search_hits = [
        SearchHit(
            title="New Rs 1,000 note with temple design? PIB Fact Check debunks viral claim - The Times of India",
            publisher="The Times of India",
            publisher_url="https://timesofindia.indiatimes.com",
            published_date="Tue, 27 Oct 2026 07:00:00 GMT",
            link=toi_url,
        ),
        SearchHit(
            title="New Rs 1,000 note with temple image in India? Govt clarifies on viral claim - The Economic Times",
            publisher="The Economic Times",
            publisher_url="https://m.economictimes.com",
            published_date="Tue, 27 Oct 2026 07:00:00 GMT",
            link=et_url,
        ),
        # Different denomination (Rs 10 vs Rs 1,000) must be excluded as IRRELEVANT
        SearchHit(
            title="New chocolate-coloured Rs 10 notes from RBI set to feature image of Odisha's Konark Sun Temple - Firstpost",
            publisher="Firstpost",
            publisher_url="https://www.firstpost.com",
            published_date="Thu, 04 Jan 2018 08:00:00 GMT",
            link="https://www.firstpost.com/business/new-chocolate-coloured-rs-10-notes.html",
        ),
    ]
    batch = SearchBatchResult(provider_name=PROVIDER_GOOGLE_NEWS_RSS, hits=search_hits)

    with patch("src.url_extractor.socket.getaddrinfo", return_value=public_addr):
        with patch("src.url_extractor.requests.get", side_effect=_mock_get):
            with patch("src.verify.search_news", return_value=batch):
                res = verify_news_url(toi_url, resolve_links=True)

    assert res.extracted_claims.headline == "New Rs 1,000 note with temple design"
    assert res.status == STATUS_FAKE
    assert res.supporting_count == 0
    assert res.contradicting_count == 1
    assert res.matching_sources[0].source_name == "The Economic Times"
    assert res.matching_sources[0].classification_label == LABEL_CONTRADICTS

    # Also verify general RBI warning headline without explicit body access still returns CONTRADICTS/FAKE
    claims = extract_key_claims("New Rs 1,000 note with temple design? PIB Fact Check debunks viral claim")
    res_warning = evaluate_news_candidates(
        raw_text="New Rs 1,000 note with temple design",
        claims=claims,
        candidates=[
            SearchHit(
                title="PIB Fact check warns against fake claims on new currency notes, says no RBI announcement - The Economic Times",
                publisher="The Economic Times",
                publisher_url="https://bfsi.economictimes.indiatimes.com",
                published_date="Fri, 11 Dec 2026 08:00:00 GMT",
                link="https://bfsi.economictimes.indiatimes.com/articles/pib-fact-check/136648588",
            )
        ],
        resolve_links=False,
    )
    assert res_warning.status == STATUS_FAKE
    assert res_warning.supporting_count == 0
    assert res_warning.contradicting_count == 1
    assert res_warning.matching_sources[0].classification_label == LABEL_CONTRADICTS


def test_evidence_strength_verdict_10_vs_2_and_substantial_conflict() -> None:
    """
    Verdict logic must weigh evidence strength & consensus rather than returning
    CONFLICTING REPORTS whenever at least 1 supporting & 1 contradicting exist:
    - 10 independent direct supporting vs 2 contradicting -> REAL
    - 10 independent contradicting vs 2 weak supporting -> FAKE
    - 3 strong supporting vs 3 strong contradicting -> CONFLICTING REPORTS
    - Inconclusive/irrelevant -> NOT VERIFIED
    """
    claim = "Chandrayaan-3 successfully lands on the Moon"
    claims = extract_key_claims(claim)

    supp_cases = [
        ("BBC News", "https://www.bbc.com", "Chandrayaan-3: India makes historic landing near Moon's south pole"),
        ("Reuters", "https://www.reuters.com", "Indian spacecraft Chandrayaan-3 lands safely on the Moon south pole"),
        ("Associated Press", "https://apnews.com", "India celebrates as Chandrayaan-3 rover lands near Moon south polar region"),
        ("Al Jazeera", "https://www.aljazeera.com", "Chandrayaan-3 lands on Moon, marking milestone for Indian space agency"),
        ("CNN", "https://www.cnn.com", "Historic moment as Chandrayaan-3 mission lands successfully on the Moon"),
        ("The Wall Street Journal", "https://www.wsj.com", "India is on the Moon after Chandrayaan-3 spacecraft completes landing"),
        ("PBS News", "https://www.pbs.org", "India becomes fourth nation to achieve successful Moon landing with Chandrayaan-3"),
        ("CNBC", "https://www.cnbc.com", "Chandrayaan-3 lander completes Moon landing on low-cost ISRO mission"),
        ("The Washington Post", "https://www.washingtonpost.com", "What to know about India's Chandrayaan-3 Moon landing on south pole"),
        ("The New York Times", "https://www.nytimes.com", "India Moon landing: Chandrayaan-3 lands successfully in southern polar region"),
    ]
    ten_supporting = [
        SearchHit(
            title=f"{headline} - {name}",
            publisher=name,
            publisher_url=url,
            published_date="Wed, 23 Aug 2023 09:00:00 GMT",
            link=f"{url}/chandrayaan-3-{idx}",
        )
        for idx, (name, url, headline) in enumerate(supp_cases)
    ]
    two_contradicting = [
        SearchHit(
            title="Chandrayaan-3 lander did not touch down cleanly on Moon surface - Firstpost",
            publisher="Firstpost",
            publisher_url="https://www.firstpost.com",
            published_date="Wed, 23 Aug 2023 11:00:00 GMT",
            link="https://www.firstpost.com/c1",
        ),
        SearchHit(
            title="Critics say Chandrayaan-3 failed landing on Moon - News18",
            publisher="News18",
            publisher_url="https://www.news18.com",
            published_date="Wed, 23 Aug 2023 12:00:00 GMT",
            link="https://www.news18.com/c2",
        ),
    ]

    res_10_vs_2 = evaluate_news_candidates(
        raw_text=claim,
        claims=claims,
        candidates=ten_supporting + two_contradicting,
        resolve_links=False,
    )
    assert res_10_vs_2.status == STATUS_REAL
    assert res_10_vs_2.supporting_count == 10
    assert res_10_vs_2.contradicting_count == 2
    assert res_10_vs_2.supporting_strength > res_10_vs_2.contradicting_strength * 2.5

    # Flip: 10 direct contradicting debunks vs 2 affirming -> FAKE
    debunk_templates = [
        "Fact check: Claim that Chandrayaan-3 lands on Moon is false",
        "PIB debunks viral report of Chandrayaan-3 landing on Moon",
        "No evidence Chandrayaan-3 landed on the Moon surface",
        "Fake news alert: Chandrayaan-3 Moon landing never happened",
        "Misleading claim circulates that Chandrayaan-3 landed on Moon",
        "Investigation refutes viral story of Chandrayaan-3 Moon touchdown",
        "ISRO clarifies claim of Chandrayaan-3 landing on Moon is untrue",
        "Fact-checkers bust fabricated report of Chandrayaan-3 lunar landing",
        "Government rejects claim that Chandrayaan-3 reached the Moon",
        "Hoax alert: Viral post about Chandrayaan-3 landing on Moon is baseless",
    ]
    ten_contradicting = [
        SearchHit(
            title=f"{debunk_templates[idx]} - {name}",
            publisher=name,
            publisher_url=url,
            published_date="Wed, 23 Aug 2023 09:00:00 GMT",
            link=f"{url}/debunk-{idx}",
        )
        for idx, (name, url, _hl) in enumerate(supp_cases)
    ]
    two_affirming = [
        SearchHit(
            title="Chandrayaan-3 lands on the Moon - Firstpost",
            publisher="Firstpost",
            publisher_url="https://www.firstpost.com",
            published_date="Wed, 23 Aug 2023 08:00:00 GMT",
            link="https://www.firstpost.com/a1",
        ),
        SearchHit(
            title="Chandrayaan-3 successfully lands on the Moon - News18",
            publisher="News18",
            publisher_url="https://www.news18.com",
            published_date="Wed, 23 Aug 2023 08:30:00 GMT",
            link="https://www.news18.com/a2",
        ),
    ]
    res_contra_dom = evaluate_news_candidates(
        raw_text=claim,
        claims=claims,
        candidates=ten_contradicting + two_affirming,
        resolve_links=False,
    )
    assert res_contra_dom.status == STATUS_FAKE
    assert res_contra_dom.contradicting_count == 10
    assert res_contra_dom.supporting_count == 2

    # Substantial balanced disagreement (3 strong vs 3 strong) -> CONFLICTING REPORTS
    res_balanced = evaluate_news_candidates(
        raw_text=claim,
        claims=claims,
        candidates=ten_supporting[:3]
        + [
            SearchHit(
                title="Chandrayaan-3 did not land on the Moon, control lost - NDTV",
                publisher="NDTV",
                publisher_url="https://www.ndtv.com",
                published_date="Wed, 23 Aug 2023 11:00:00 GMT",
                link="https://www.ndtv.com/c1",
            ),
            SearchHit(
                title="False claim that Chandrayaan-3 landed on the Moon - The Hindu",
                publisher="The Hindu",
                publisher_url="https://www.thehindu.com",
                published_date="Wed, 23 Aug 2023 12:00:00 GMT",
                link="https://www.thehindu.com/c2",
            ),
            SearchHit(
                title="ISRO denies Chandrayaan-3 landed on the Moon - Mint",
                publisher="Mint",
                publisher_url="https://www.livemint.com",
                published_date="Wed, 23 Aug 2023 13:00:00 GMT",
                link="https://www.livemint.com/c3",
            ),
        ],
        resolve_links=False,
    )
    assert res_balanced.status == STATUS_CONFLICTING
    assert res_balanced.supporting_count == 3
    assert res_balanced.contradicting_count == 3
    assert STATUS_UNVERIFIED == "NOT VERIFIED"


def test_chandrayaan3_excludes_tangential_side_factchecks_and_returns_real() -> None:
    """
    Tangential fact-checks (AI visuals, China landing claims, ISRO chief RSS visit
    'after Chandrayaan-3 landing') do not contradict whether Chandrayaan-3 landed on
    the Moon and must be excluded as IRRELEVANT so confirmed reporting returns REAL.
    """
    claim = "Chandrayaan-3 successfully lands on the Moon"
    claims = extract_key_claims(claim)
    candidates = [
        SearchHit(
            title="Fact-check: AI-generated visuals claim to show moon as captured by Chandrayaan-3 - Moneycontrol",
            publisher="Moneycontrol",
            publisher_url="https://www.moneycontrol.com",
            published_date="Wed, 23 Aug 2023 07:00:00 GMT",
            link="https://www.moneycontrol.com/news/fc-ai-visuals",
        ),
        SearchHit(
            title="Claims Of China Being The First Country To Land On The South Pole Of The Moon Is False - BOOM Live",
            publisher="BOOM Live",
            publisher_url="https://www.boomlive.in",
            published_date="Tue, 29 Aug 2023 07:00:00 GMT",
            link="https://www.boomlive.in/china-false",
        ),
        SearchHit(
            title="FACT CHECK: Did ISRO chief visit RSS office after Chandrayaan-3 landing? - The Times of India",
            publisher="The Times of India",
            publisher_url="https://timesofindia.indiatimes.com",
            published_date="Mon, 04 Sep 2023 07:00:00 GMT",
            link="https://timesofindia.indiatimes.com/fc-rss-visit",
        ),
        SearchHit(
            title="‘India Is on the Moon’: Chandrayaan-3 Spacecraft Lands on Lunar South Pole - The Wall Street Journal",
            publisher="The Wall Street Journal",
            publisher_url="https://www.wsj.com",
            published_date="Wed, 23 Aug 2023 07:00:00 GMT",
            link="https://www.wsj.com/chandrayaan-3",
        ),
        SearchHit(
            title="Chandrayaan-3 landing: India becomes fourth country to land spacecraft on the moon - CNN",
            publisher="CNN",
            publisher_url="https://www.cnn.com",
            published_date="Wed, 23 Aug 2023 07:00:00 GMT",
            link="https://www.cnn.com/chandrayaan-3",
        ),
        # Duplicate wire copy should collapse cleanly into excluded_count
        SearchHit(
            title="Chandrayaan-3 landing: India becomes fourth country to land spacecraft on the moon (PTI) - NDTV",
            publisher="NDTV",
            publisher_url="https://www.ndtv.com",
            published_date="Wed, 23 Aug 2023 08:00:00 GMT",
            link="https://www.ndtv.com/chandrayaan-3-pti",
        ),
    ]

    res = evaluate_news_candidates(raw_text=claim, claims=claims, candidates=candidates, resolve_links=False)
    assert res.status == STATUS_REAL
    assert res.supporting_count == 2
    assert res.contradicting_count == 0
    assert res.syndicated_collapsed_count == 1
    assert res.excluded_count >= 4
    assert all(s.classification_label == LABEL_SUPPORTS for s in res.matching_sources)



