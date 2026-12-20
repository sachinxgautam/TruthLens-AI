"""
TruthLens AI — Public News Verification Platform (Streamlit Web App)

Experience:
    Paste News Link -> Verify News -> See REAL / FAKE / CONFLICTING REPORTS / UNVERIFIED
    with actual credible news source cards and evidence.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html

import streamlit as st

from src.verify import (
    STATUS_CONFLICTING,
    STATUS_FAKE,
    STATUS_REAL,
    STATUS_UNVERIFIED,
    MatchedSource,
    VerificationResult,
    verify_news_headline,
    verify_news_text,
    verify_news_url,
)

MODE_URL = "Verify Using News URL"
MODE_HEADLINE = "Verify Using News Headline"

st.set_page_config(
    page_title="TruthLens AI — Verify Before You Believe",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed",
)

SAAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #070b14;
    color: #f1f5f9;
}

.block-container {
    max-width: 880px;
    padding-top: 4.2rem !important;
    padding-bottom: 3rem;
}

/* Header & Brand */
.brand-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.65rem;
    margin-bottom: 1.15rem;
}

.brand-name {
    font-size: 1.15rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #f8fafc;
}

.brand-tag {
    font-size: 0.72rem;
    font-weight: 600;
    color: #22d3ee;
    background: rgba(6, 182, 212, 0.12);
    border: 1px solid rgba(6, 182, 212, 0.30);
    padding: 0.15rem 0.55rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

.landing-hero {
    text-align: center;
    margin-bottom: 1.65rem;
}

.landing-title {
    font-size: 2.6rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.12;
    color: #f8fafc;
    margin: 0 0 0.7rem 0;
}

.landing-accent {
    color: #22d3ee;
}

.landing-subtitle {
    color: #94a3b8;
    font-size: 1.03rem;
    line-height: 1.55;
    max-width: 620px;
    margin: 0 auto;
}

/* Subtle Loading Pulse */
.loading-bar {
    height: 3px;
    width: 100%;
    background: rgba(30, 41, 59, 0.9);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.6rem 0;
}

/* Verdict Banner */
.verdict-card {
    background: #0f172a;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 1.5rem 1.7rem;
    margin-top: 1.25rem;
    margin-bottom: 1.1rem;
    transition: border-color 0.2s ease;
}

.verdict-real {
    border-left: 5px solid #22c55e;
    background: linear-gradient(180deg, rgba(34, 197, 94, 0.10) 0%, #0f172a 100%);
}

.verdict-fake {
    border-left: 5px solid #f43f5e;
    background: linear-gradient(180deg, rgba(244, 63, 94, 0.11) 0%, #0f172a 100%);
}

.verdict-conflict {
    border-left: 5px solid #f59e0b;
    background: linear-gradient(180deg, rgba(245, 158, 11, 0.10) 0%, #0f172a 100%);
}

.verdict-neutral {
    border-left: 5px solid #64748b;
    background: linear-gradient(180deg, rgba(100, 116, 139, 0.10) 0%, #0f172a 100%);
}

.verdict-kicker {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94a3b8;
    margin-bottom: 0.3rem;
}

.verdict-heading {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 0.55rem 0;
}

.verdict-explanation {
    font-size: 0.98rem;
    color: #e2e8f0;
    line-height: 1.55;
    margin: 0;
}

/* Evidence Summary Chips */
.ev-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.4rem;
}

.ev-box {
    background: #0f172a;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.9rem 1.05rem;
}

.ev-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94a3b8;
    margin-bottom: 0.25rem;
}

.ev-value {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
}

.ev-detail {
    font-size: 0.86rem;
    color: #cbd5e1;
    line-height: 1.45;
}

/* Source Evidence Cards */
.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0.4rem 0 0.85rem 0;
}

.source-card {
    background: #0f172a;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.8rem;
    transition: border-color 0.2s ease, transform 0.15s ease;
}

.source-card:hover {
    border-color: rgba(34, 211, 238, 0.45);
}

.source-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}

.source-pub {
    font-size: 0.86rem;
    font-weight: 700;
    color: #22d3ee;
}

.stance-pill {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 0.18rem 0.58rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.stance-supports {
    background: rgba(34, 197, 94, 0.14);
    color: #86efac;
    border: 1px solid rgba(34, 197, 94, 0.38);
}

.stance-contradicts {
    background: rgba(244, 63, 94, 0.15);
    color: #fda4af;
    border: 1px solid rgba(244, 63, 94, 0.40);
}

.source-headline {
    font-size: 1rem;
    font-weight: 600;
    color: #f8fafc;
    line-height: 1.4;
    margin-bottom: 0.4rem;
}

.source-summary {
    font-size: 0.88rem;
    color: #94a3b8;
    line-height: 1.48;
    margin-bottom: 0.55rem;
}

.source-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-size: 0.8rem;
    color: #64748b;
}

.source-link {
    color: #22d3ee !important;
    text-decoration: none;
    font-weight: 600;
}

.source-link:hover {
    text-decoration: underline;
}

/* Primary button styling */
div.stButton > button[kind="primary"] {
    background-color: #06b6d4;
    border-color: #06b6d4;
    color: #04101a;
    font-weight: 700;
    border-radius: 10px;
    padding: 0.62rem 1.25rem;
}

div.stButton > button[kind="primary"]:hover {
    background-color: #22d3ee;
    border-color: #22d3ee;
    color: #04101a;
}

@media (max-width: 768px) {
    .landing-title { font-size: 1.95rem; }
    .ev-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .block-container { padding-top: 3.8rem !important; }
}
</style>
"""
st.markdown(SAAS_CSS, unsafe_allow_html=True)

BRAND_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M16 2.5L27 7V15.2C27 22.1 22.3 28.2 16 30C9.7 28.2 5 22.1 5 15.2V7L16 2.5Z" '
    'fill="#0F172A" stroke="#22D3EE" stroke-width="2"/>'
    '<circle cx="15.2" cy="15" r="4.5" stroke="#22D3EE" stroke-width="2"/>'
    '<path d="M18.6 18.4L21.5 21.3" stroke="#22D3EE" stroke-width="2" stroke-linecap="round"/>'
    '</svg>'
)


def render_landing_header() -> None:
    st.markdown(
        f'<div class="brand-row">'
        f'{BRAND_SVG}'
        f'<span class="brand-name">TruthLens AI</span>'
        f'<span class="brand-tag">Source-Verified</span>'
        f'</div>'
        f'<div class="landing-hero">'
        f'<h1 class="landing-title">Verify Before You <span class="landing-accent">Believe.</span></h1>'
        f'<p class="landing-subtitle">'
        f'Paste a news article URL or enter a news headline to cross-check claims against '
        f'independent reporting from credible news publishers.'
        f'</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_source_card(src: MatchedSource) -> None:
    stance_cls = "stance-contradicts" if src.is_conflict else "stance-supports"
    stance_txt = "Contradicts" if src.is_conflict else "Supports"
    safe_url = html.escape(src.url) if src.url.startswith(("http://", "https://")) else "#"
    link_html = (
        f'<a class="source-link" href="{safe_url}" target="_blank" rel="noopener noreferrer">'
        f'Read Original Article &nearr;</a>'
        if safe_url != "#"
        else "<span>Link unavailable</span>"
    )
    st.markdown(
        f'<div class="source-card">'
        f'<div class="source-top">'
        f'<span class="source-pub">{html.escape(src.source_name)}</span>'
        f'<span class="stance-pill {stance_cls}">{stance_txt}</span>'
        f'</div>'
        f'<div class="source-headline">{html.escape(src.headline)}</div>'
        f'<div class="source-summary">{html.escape(src.summary)}</div>'
        f'<div class="source-footer">'
        f'<span>Published: {html.escape(src.published_date)}</span>'
        f'{link_html}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_verification_results(result: VerificationResult) -> None:
    if result.search_error:
        st.error(
            f"Verification could not be completed because news search failed: {result.search_error}"
        )
        return

    if not getattr(result, "verification_completed", True):
        # Extraction failed (already handled by the fallback notice + text box) or text too short
        if result.extracted_article is None:
            st.warning(result.short_explanation)
        return

    # Show unobtrusive note if page was blocked/unreadable and verified via URL/headline search
    if (
        result.extracted_article is not None
        and not result.extracted_article.is_success
        and getattr(result, "verification_completed", True)
    ):
        st.info(
            "Direct page access was restricted by the publisher, so TruthLens AI automatically "
            "verified this story against trusted independent news sources."
        )

    # Top prominent verdict banner
    if result.status == STATUS_REAL:
        v_cls, v_color = "verdict-real", "#22c55e"
    elif result.status == STATUS_FAKE:
        v_cls, v_color = "verdict-fake", "#f43f5e"
    elif result.status == STATUS_CONFLICTING:
        v_cls, v_color = "verdict-conflict", "#f59e0b"
    else:
        v_cls, v_color = "verdict-neutral", "#cbd5e1"

    st.markdown(
        f'<div class="verdict-card {v_cls}">'
        f'<div class="verdict-kicker">Verification Result</div>'
        f'<div class="verdict-heading" style="color:{v_color};">{html.escape(result.status)}</div>'
        f'<p class="verdict-explanation">{html.escape(result.short_explanation)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Evidence Breakdown Metrics
    excluded_total = getattr(result, "excluded_count", 0) or (
        result.irrelevant_count + result.insufficient_count + result.syndicated_collapsed_count
    )
    st.markdown(
        f'<div class="ev-grid">'
        f'<div class="ev-box">'
        f'<div class="ev-label">Total Sources Found</div>'
        f'<div class="ev-value" style="color:#e2e8f0;">{result.total_candidates_checked}</div>'
        f'</div>'
        f'<div class="ev-box">'
        f'<div class="ev-label">Independent Supporting</div>'
        f'<div class="ev-value" style="color:#22c55e;">{result.supporting_count}</div>'
        f'</div>'
        f'<div class="ev-box">'
        f'<div class="ev-label">Independent Contradicting</div>'
        f'<div class="ev-value" style="color:#f43f5e;">{result.contradicting_count}</div>'
        f'</div>'
        f'<div class="ev-box">'
        f'<div class="ev-label">Excluded (Irrelevant / Duplicates)</div>'
        f'<div class="ev-value" style="color:#94a3b8;">{excluded_total}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Evidence Cards Section
    st.markdown(
        '<div class="section-title">Verified Using These News Sources</div>',
        unsafe_allow_html=True,
    )
    if not result.matching_sources:
        st.info(
            "No trusted news publisher provided sufficient reporting to confirm or disprove this claim."
        )
    else:
        for src in result.matching_sources:
            _render_source_card(src)


def _update_status_from_result(status_box, res: VerificationResult, *, extraction_failed: bool = False) -> None:
    if extraction_failed:
        status_box.update(
            label="Article extraction failed",
            state="error",
            expanded=False,
        )
    elif res.search_error or not res.verification_completed:
        status_box.update(
            label="Verification could not be completed",
            state="error",
            expanded=False,
        )
    else:
        status_box.update(
            label="Verification complete",
            state="complete",
            expanded=False,
        )


def _render_url_mode() -> None:
    news_url = st.text_input(
        "News Article URL",
        key="news_url_input",
        label_visibility="collapsed",
        placeholder="Paste a news article URL (e.g., https://www.bbc.com/news/articles/...)",
    )

    verify_clicked = st.button("Verify News", key="verify_url_btn", type="primary", width="stretch")

    if verify_clicked:
        if not news_url.strip():
            st.warning("Please paste a news article URL before clicking Verify News.")
        else:
            with st.status("Verifying article across independent news sources...", expanded=True) as status_box:
                st.write("Extracting article headline, publisher, and key claims...")
                res = verify_news_url(news_url.strip(), resolve_links=True)
                st.session_state["verification_result"] = res
                extraction_failed_unverified = bool(
                    res.extracted_article is not None
                    and not res.extracted_article.is_success
                    and not res.verification_completed
                )
                allow_manual_fallback = bool(
                    extraction_failed_unverified
                    and res.extracted_article is not None
                    and res.extracted_article.fetch_status not in {"ssrf_blocked", "invalid_url"}
                )
                st.session_state["show_text_fallback"] = allow_manual_fallback
                _update_status_from_result(
                    status_box, res, extraction_failed=extraction_failed_unverified
                )

    # Graceful fallback when URL extraction fails (HTTP 403, paywall, timeout, listing, empty)
    if st.session_state.get("show_text_fallback"):
        last_res: VerificationResult | None = st.session_state.get("verification_result")
        if last_res and last_res.extracted_article:
            reason = last_res.extracted_article.status_message
            if "paste the article text" not in reason.lower():
                reason = f"{reason} Please paste the article text below."
        else:
            reason = "We couldn't access this article automatically. Please paste the article text below."

        st.warning(reason)
        pasted_text = st.text_area(
            "Paste Article Text",
            key="fallback_article_text",
            height=180,
            placeholder="Paste the article headline and body text here...",
        )
        if st.button("Verify Pasted Text", key="verify_pasted_btn", type="primary", width="stretch"):
            if not pasted_text.strip():
                st.warning("Please paste the article text before verifying.")
            else:
                with st.status("Searching credible independent publishers...", expanded=False) as status_box:
                    res = verify_news_text(pasted_text.strip(), resolve_links=True)
                    st.session_state["verification_result"] = res
                    _update_status_from_result(status_box, res)


def _render_headline_mode() -> None:
    headline_input = st.text_input(
        "Enter news headline",
        key="news_headline_input",
        placeholder="Enter news headline (e.g., Parliament approves clean energy grid bill in London)",
    )

    search_clicked = st.button(
        "Search & Verify News",
        key="verify_headline_btn",
        type="primary",
        width="stretch",
    )

    if search_clicked:
        if not headline_input.strip():
            st.warning("Please enter a news headline before clicking Search & Verify News.")
        else:
            st.session_state["show_text_fallback"] = False
            with st.status("Searching credible independent publishers...", expanded=True) as status_box:
                st.write("Searching independent news coverage and comparing the central claim...")
                res = verify_news_headline(headline_input.strip(), resolve_links=True)
                st.session_state["verification_result"] = res
                _update_status_from_result(status_box, res)


def main() -> None:
    render_landing_header()

    selected_mode = st.segmented_control(
        "Verification Method",
        options=[MODE_URL, MODE_HEADLINE],
        default=MODE_URL,
        required=True,
        key="verification_mode",
        label_visibility="collapsed",
        width="stretch",
    )
    active_mode = selected_mode or MODE_URL

    if st.session_state.get("active_mode_tracker") not in (None, active_mode):
        st.session_state.pop("verification_result", None)
        st.session_state["show_text_fallback"] = False
    st.session_state["active_mode_tracker"] = active_mode

    if active_mode == MODE_HEADLINE:
        _render_headline_mode()
    else:
        _render_url_mode()

    if "verification_result" in st.session_state:
        render_verification_results(st.session_state["verification_result"])


if __name__ == "__main__":
    main()
