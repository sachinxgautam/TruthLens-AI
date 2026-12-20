"use strict";

(() => {
  const tabUrl = document.getElementById("tab-url");
  const tabHeadline = document.getElementById("tab-headline");
  const urlPanel = document.getElementById("url-panel");
  const headlinePanel = document.getElementById("headline-panel");

  const verifyForm = document.getElementById("verify-form");
  const urlInput = document.getElementById("news-url-input");
  const headlineInput = document.getElementById("news-headline-input");
  const verifyUrlBtn = document.getElementById("verify-url-btn");
  const verifyHeadlineBtn = document.getElementById("verify-headline-btn");

  const loadingPanel = document.getElementById("loading-panel");
  const loadingText = document.getElementById("loading-text");
  const statusBanner = document.getElementById("status-banner");

  const fallbackPanel = document.getElementById("manual-fallback-panel");
  const fallbackWarning = document.getElementById("fallback-warning");
  const fallbackForm = document.getElementById("fallback-form");
  const fallbackTextarea = document.getElementById("fallback-article-text");
  const verifyPastedBtn = document.getElementById("verify-pasted-btn");

  const resultsSection = document.getElementById("results-section");
  const restrictedNotice = document.getElementById("restricted-notice");
  const verdictCard = document.getElementById("verdict-card");
  const verdictHeading = document.getElementById("verdict-heading");
  const verdictExplanation = document.getElementById("verdict-explanation");
  const countTotal = document.getElementById("count-total");
  const countSupporting = document.getElementById("count-supporting");
  const countContradicting = document.getElementById("count-contradicting");
  const countExcluded = document.getElementById("count-excluded");
  const noSourcesNote = document.getElementById("no-sources-note");
  const sourcesList = document.getElementById("sources-list");

  let activeMode = "url";
  let isSubmitting = false;

  function showAlert(text, variant = "warning") {
    statusBanner.className = `alert-banner alert-${variant}`;
    statusBanner.textContent = text;
    statusBanner.classList.remove("is-hidden");
  }

  function clearAlertsAndResults() {
    statusBanner.classList.add("is-hidden");
    statusBanner.textContent = "";
    fallbackPanel.classList.add("is-hidden");
    resultsSection.classList.add("is-hidden");
    restrictedNotice.classList.add("is-hidden");
    noSourcesNote.classList.add("is-hidden");
    sourcesList.replaceChildren();
  }

  function setLoading(loading, message = "Searching credible independent publishers...") {
    isSubmitting = loading;
    verifyUrlBtn.disabled = loading;
    verifyHeadlineBtn.disabled = loading;
    verifyPastedBtn.disabled = loading;
    loadingText.textContent = message;
    if (loading) {
      loadingPanel.classList.remove("is-hidden");
    } else {
      loadingPanel.classList.add("is-hidden");
    }
  }

  function setMode(nextMode) {
    if (isSubmitting || activeMode === nextMode) return;
    activeMode = nextMode;
    const isUrl = nextMode === "url";

    tabUrl.classList.toggle("is-active", isUrl);
    tabUrl.setAttribute("aria-selected", String(isUrl));
    tabHeadline.classList.toggle("is-active", !isUrl);
    tabHeadline.setAttribute("aria-selected", String(!isUrl));

    urlPanel.classList.toggle("is-hidden", !isUrl);
    headlinePanel.classList.toggle("is-hidden", isUrl);
    clearAlertsAndResults();
  }

  function createSourceCard(src) {
    const card = document.createElement("article");
    card.className = "source-card";

    const top = document.createElement("div");
    top.className = "source-top";

    const pub = document.createElement("span");
    pub.className = "source-pub";
    pub.textContent = src.source_name || "Trusted Publisher";

    const pill = document.createElement("span");
    pill.className = src.is_conflict
      ? "stance-pill stance-contradicts"
      : "stance-pill stance-supports";
    pill.textContent = src.is_conflict ? "Contradicts" : "Supports";

    top.append(pub, pill);

    const hl = document.createElement("div");
    hl.className = "source-headline";
    hl.textContent = src.headline || "";

    const summary = document.createElement("div");
    summary.className = "source-summary";
    summary.textContent = src.summary || "";

    const footer = document.createElement("div");
    footer.className = "source-footer";

    const pubDate = document.createElement("span");
    pubDate.textContent = `Published: ${src.published_date || "Date unavailable"}`;
    footer.appendChild(pubDate);

    if (typeof src.url === "string" && /^https?:\/\//i.test(src.url)) {
      const link = document.createElement("a");
      link.className = "source-link";
      link.href = src.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Read Original Article \u2197";
      footer.appendChild(link);
    } else {
      const unavail = document.createElement("span");
      unavail.textContent = "Link unavailable";
      footer.appendChild(unavail);
    }

    card.append(top, hl, summary, footer);
    return card;
  }

  function renderResults(data) {
    if (data.search_error) {
      showAlert(
        `Verification could not be completed because news search failed: ${data.search_error}`,
        "error"
      );
      return;
    }

    if (data.allow_manual_fallback) {
      fallbackWarning.textContent =
        data.fallback_message ||
        "We couldn't access this article automatically. Please paste the article text below.";
      fallbackPanel.classList.remove("is-hidden");
      return;
    }

    if (!data.verification_completed) {
      showAlert(
        data.short_explanation || "Verification could not be completed for this input.",
        "warning"
      );
      return;
    }

    restrictedNotice.classList.toggle("is-hidden", !data.auto_verified_restricted);

    verdictCard.className = "verdict-card";
    verdictHeading.className = "verdict-heading";
    if (data.status === "REAL") {
      verdictCard.classList.add("verdict-real");
      verdictHeading.classList.add("heading-real");
    } else if (data.status === "FAKE") {
      verdictCard.classList.add("verdict-fake");
      verdictHeading.classList.add("heading-fake");
    } else if (data.status === "CONFLICTING REPORTS") {
      verdictCard.classList.add("verdict-conflict");
      verdictHeading.classList.add("heading-conflict");
    } else {
      verdictCard.classList.add("verdict-neutral");
      verdictHeading.classList.add("heading-neutral");
    }

    verdictHeading.textContent = data.status || "NOT VERIFIED";
    verdictExplanation.textContent = data.short_explanation || "";

    const counts = data.counts || {};
    countTotal.textContent = String(counts.total_found ?? 0);
    countSupporting.textContent = String(counts.supporting ?? 0);
    countContradicting.textContent = String(counts.contradicting ?? 0);
    countExcluded.textContent = String(counts.excluded ?? 0);

    sourcesList.replaceChildren();
    const sources = Array.isArray(data.sources) ? data.sources : [];
    if (sources.length === 0) {
      noSourcesNote.classList.remove("is-hidden");
    } else {
      noSourcesNote.classList.add("is-hidden");
      for (const src of sources) {
        sourcesList.appendChild(createSourceCard(src));
      }
    }

    resultsSection.classList.remove("is-hidden");
  }

  async function runVerification(mode, rawInput, loadingMessage) {
    if (isSubmitting) return;
    clearAlertsAndResults();

    const trimmed = (rawInput || "").trim();
    if (!trimmed) {
      const msg =
        mode === "url"
          ? "Please paste a news article URL before clicking Verify News."
          : mode === "headline"
          ? "Please enter a news headline before clicking Search & Verify News."
          : "Please paste the article text before verifying.";
      showAlert(msg, "warning");
      return;
    }

    setLoading(true, loadingMessage);
    try {
      const response = await fetch("/api/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode, input: trimmed }),
      });

      let data = {};
      try {
        data = await response.json();
      } catch (_) {
        data = { error: "Received an invalid response from the verification server." };
      }

      if (!response.ok) {
        showAlert(data.error || `Request failed (HTTP ${response.status}).`, "error");
        return;
      }

      renderResults(data);
    } catch (_) {
      showAlert(
        "Unable to reach the TruthLens verification service. Check your connection and try again.",
        "error"
      );
    } finally {
      setLoading(false);
    }
  }

  tabUrl.addEventListener("click", () => setMode("url"));
  tabHeadline.addEventListener("click", () => setMode("headline"));

  verifyForm.addEventListener("submit", (evt) => {
    evt.preventDefault();
    if (activeMode === "url") {
      runVerification(
        "url",
        urlInput.value,
        "Extracting article claims and verifying across trusted news sources..."
      );
    } else {
      runVerification(
        "headline",
        headlineInput.value,
        "Searching credible independent publishers..."
      );
    }
  });

  fallbackForm.addEventListener("submit", (evt) => {
    evt.preventDefault();
    runVerification(
      "text",
      fallbackTextarea.value,
      "Cross-checking pasted article text against trusted news sources..."
    );
  });
})();
