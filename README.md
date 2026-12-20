# 🛡️ TruthLens AI — Evidence-Based News Verification Platform

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Vercel Ready](https://img.shields.io/badge/Deploy-Vercel%20Full--Stack-000000?logo=vercel&logoColor=white)](https://vercel.com/)
[![Streamlit](https://img.shields.io/badge/Local%20UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Offline%20ML-Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)

**TruthLens AI** is an evidence-first news verification platform that cross-checks submitted news article URLs and headlines against independent, credible news reporting and official fact-checks. Rather than issuing opaque black-box guesses, TruthLens AI surfaces the matching supporting or contradicting articles, dates, stances, and clickable links behind every verdict.

> **Core Principle:** *"Do not just tell users whether news is real or fake. Show them the actual credible news sources and evidence behind the result."*

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement & Motivation](#-problem-statement--motivation)
3. [How TruthLens AI Works](#-how-truthlens-ai-works)
4. [Key Features](#-key-features)
5. [URL-Based & Headline-Based Verification](#-url-based--headline-based-verification)
6. [Verdict Logic Explained](#-verdict-logic-explained)
7. [Source Credibility & Evidence Approach](#-source-credibility--evidence-approach)
8. [Technology Stack & Architecture](#-technology-stack--architecture)
9. [Project Folder Structure](#-project-folder-structure)
10. [Installation & Local Setup](#-installation--local-setup)
11. [Environment Variables](#-environment-variables)
12. [Running the Application](#-running-the-application)
13. [Running Tests](#-running-tests)
14. [API Documentation](#-api-documentation)
15. [Screenshots](#-screenshots)
16. [Deployment Guide (Vercel & Streamlit)](#-deployment-guide-vercel--streamlit)
17. [Limitations & Responsible-Use Disclaimer](#-limitations--responsible-use-disclaimer)
18. [Contributing](#-contributing)
19. [License](#-license)

---

## 🔍 Project Overview

Misleading claims, recycled old news, doctored headlines, and fabricated breaking alerts spread quickly across messaging apps and social feeds. **TruthLens AI** solves the "single-source trap" by verifying claims directly against independent journalism and fact-checking records.

TruthLens AI provides two synchronized interfaces powered by the same Python verification backend (`src/verify.py`, `src/url_extractor.py`, `src/search_service.py`):
- **Vercel Production Web App (`public/` + `api/`):** A fast, responsive dark-theme SaaS frontend backed by Vercel Python Serverless Functions (`POST /api/verify`, `GET /api/health`).
- **Streamlit Interface (`app.py`):** A Python-native interactive dashboard for local use or Streamlit hosting.

*(The repository also retains legacy offline ISOT/LIAR NLP training and LIME explainability scripts in `src/` and `reports/` strictly separated from the public evidence-verification workflow.)*

---

## 🎯 Problem Statement & Motivation

Conventional fake-news detectors rely purely on stylistic text classification (for example, n-grams or sentiment cues), which fails when:
- A fabricated claim is written in calm, formal journalistic prose.
- A factual breaking news story uses urgent phrasing.
- A debunking or fact-check article repeats the hoax headline (*"PIB debunks claim that..."*) and confuses keyword-only matchers into marking the hoax as `REAL`.

TruthLens AI addresses this by separating the **central factual claim** from wrapper framing, filtering candidates by event date, location, currency denomination, and entity alignment, analyzing **semantic polarity** (`SUPPORTS` vs. `CONTRADICTS`), collapsing duplicate wire copies, and weighing independent evidence strength before returning a verdict.

---

## ⚙️ How TruthLens AI Works

```mermaid
flowchart TD
    A["User Submits News URL or Headline"] --> B{"Input Mode"}
    B -- "News URL" --> C["SSRF-Safe Fetch + Google News Decode + Trafilatura / BS4 Extraction"]
    B -- "News Headline / Pasted Text" --> D["Sanitize Input & Unwrap Meta-Debunk Frames"]
    C -- "Extracted Text" --> D
    C -- "Blocked / 403" --> E["Recover Indexed Headline or Request Manual Text"]
    E --> D
    D --> F["Extract Central Claim, Entities, Dates, Numbers & Queries"]
    F --> G["Search Authorized Providers (Google CSE / SerpAPI / Google News RSS)"]
    G --> H["Stage 1 Relevance Gate: Publisher Allowlist, Year, Location, Denomination"]
    H --> I["Stage 2 Semantic Polarity: SUPPORTS / CONTRADICTS / INSUFFICIENT / IRRELEVANT"]
    I --> J["Stage 3 Independence: Deduplicate Wire Copies & Inspect Page Body Excerpts"]
    J --> K["Evidence Strength Decision: REAL / FAKE / CONFLICTING REPORTS / NOT VERIFIED"]
    K --> L["Display Verdict, 4 Metrics & Clickable Source Cards"]
```

---

## ✨ Key Features

| Feature | Description |
| :--- | :--- |
| **Dual Verification Modes** | Verify directly via **News Article URL** or **News Headline**, with seamless pasted-text fallback when publishers block scraping. |
| **Meta-Debunk Unwrapping** | Separates viral claims wrapped in fact-check headlines (e.g., *"Claim X is fake: PIB"*, *"X? PIB Fact Check debunks..."*) so debunks classify accurately as `CONTRADICTS`. |
| **Full-Body Stance Re-Check** | Resolves Google News redirects and inspects article body excerpts so fact-checks hidden behind ambiguous titles (*"Govt clarifies on viral claim"*) are detected accurately. |
| **Anti-Syndication & Independence** | Collapses duplicate/wire reprints (`PTI`, `ANI`, `IANS`, `Reuters`, `AP`, `AFP`) and excludes the submitted article's own publisher from counting as independent proof. |
| **Multilingual & Typo Resilience** | Supports English and Hindi Devanagari headlines (`hl=hi` RSS routing + Hindi debunk cues) and tolerates minor spelling typos (`Chandrayan` → `Chandrayaan`). |
| **Satire & Listing Guardrails** | Flags known satire publications, rejects homepage/category URLs, and blocks SSRF, script injection, and oversized payloads. |

---

## 🔗 URL-Based & Headline-Based Verification

### URL-Based News Verification
1. Validates HTTP/HTTPS URL syntax, blocks private/loopback/link-local IPs (`SSRF` protection), and rejects homepage or category listing pages.
2. Decodes Google News redirector links (`news.google.com`) to original publisher URLs.
3. Fetches and extracts the headline, publication date, canonical URL, and body using `requests`, `trafilatura`, and publisher-specific BeautifulSoup selectors.
4. When a publisher blocks direct extraction (such as HTTP `403`), TruthLens AI searches indexed metadata cleanly or invites the user to paste the article text directly.

### Headline-Based News Verification
1. Sanitizes user input (`<script>` tags, control chars, length limits).
2. Unwraps any meta-debunk framing to isolate the core event, numbers/denominations, locations, and entities.
3. Executes targeted English/India/Hindi queries across authorized search providers and evaluates every candidate through the exact same pipeline as URL mode.

---

## ⚖️ Verdict Logic Explained

| Verdict | Criteria |
| :--- | :--- |
| **`REAL`** | Strong, direct confirmation from credible independent reporting with no equally strong contradictory evidence (overwhelming multi-source consensus outweighs minor or indirect dissenting reports). |
| **`FAKE`** | Strong, direct evidence disproving or fact-checking the exact central claim (with no equally strong supporting evidence), or confirmed satire/parody domains. |
| **`CONFLICTING REPORTS`** | Credible, independent sources present substantial, comparable, direct evidence that genuinely disagrees on the exact same central claim. |
| **`NOT VERIFIED`** | Evidence is insufficient, off-topic, or no matching coverage was found. **Absence of search results never marks news `FAKE`.** |

Verdicts are **never** assigned simply because `supporting >= 1 and contradicting >= 1`, nor purely from raw source counts or publisher domain reputation alone. Each matched source is weighted by claim alignment directness, explicit debunk presence, body verification depth, and non-syndicated originality.

---

## 🏛️ Source Credibility & Evidence Approach

- **4-Way Candidate Classification:** Every retrieved article is classified as `SUPPORTS`, `CONTRADICTS`, `IRRELEVANT`, or `INSUFFICIENT`. Only `SUPPORTS` and `CONTRADICTS` sources enter verdict scoring.
- **Content Over Domain Fame:** Domain allowlisting (`src/verify.py`) screens out spoofed/unknown rumor blogs, while strict content gates prevent reputable publishers from ever self-corroborating or proving unrelated claims via keyword overlap alone.
- **Transparent Breakdown:** Every verification displays **Total Sources Found**, **Independent Supporting**, **Independent Contradicting**, **Excluded (Irrelevant / Duplicates)**, a verdict explanation, and clickable source links.

---

## 🛠️ Technology Stack & Architecture

- **Backend & Verification Engine:** Python 3.13, `requests`, `beautifulsoup4`, `trafilatura`, `googlenewsdecoder`, `defusedxml`, `python-dateutil`, `lxml`
- **Production Serverless Web Stack:** Vercel Python Serverless Functions (`api/verify.py`, `api/health.py`), Vanilla HTML5 / CSS3 / ES6+ (`public/`)
- **Local Dashboard Stack:** Streamlit (`app.py`)
- **Automated Testing:** `pytest` (unit, security, input-category A–V, HTTP router, and Streamlit `AppTest`)
- **Legacy Offline Research Pipeline:** `pandas`, `numpy`, `scikit-learn`, `nltk`, `lime`, `joblib`, `matplotlib`, `seaborn`

---

## 📂 Project Folder Structure

```text
TruthLens-AI/
├── api/
│   ├── health.py                    # GET /api/health Vercel serverless handler
│   └── verify.py                    # POST /api/verify validation, rate limit, JSON DTO
├── public/
│   ├── index.html                   # Vercel SaaS frontend (landing & results UI)
│   ├── styles.css                   # Responsive dark-navy & cyan stylesheet
│   └── app.js                       # XSS-safe DOM controller (textContent only)
├── src/
│   ├── verify.py                    # Claim extraction, stance polarity, verdict engine
│   ├── search_service.py            # Authorized search (Google CSE / SerpAPI / RSS)
│   ├── url_extractor.py             # SSRF-safe HTTP fetch, decoder & content extraction
│   ├── data_loader.py               # Legacy offline ISOT/LIAR dataset utilities
│   ├── download_datasets.py         # Offline dataset download helper
│   ├── preprocessing.py             # Legacy NLP preprocessing utilities
│   ├── train.py                     # Legacy offline TF-IDF + LR/NB training
│   ├── evaluate.py                  # Legacy offline evaluation metrics
│   ├── explain.py                   # Legacy LIME explainability helpers
│   └── predict.py                   # Legacy offline classifier inference
├── tests/
│   ├── test_comprehensive_qa_security_and_api.py  # Input categories A-V, SSRF/XSS, HTTP API
│   ├── test_url_and_verify.py                     # Search, verdicts, extraction & AppTest
│   └── test_pipeline.py                           # Legacy offline ML pipeline unit tests
├── notebooks/
│   └── 01_eda_and_experiments.ipynb # Exploratory ML notebook
├── reports/                         # Saved legacy offline ML evaluation outputs & charts
├── screenshots/                     # UI screenshot placeholders
├── .streamlit/config.toml           # Streamlit dark theme configuration
├── .env.example                     # Safe environment variable template
├── .gitignore                       # Ignores .env, .venv, datasets, models/*.joblib, .vercel
├── app.py                           # Streamlit web application
├── run_web.py                       # Local production server mirroring Vercel routing
├── vercel.json                      # Vercel functions, security CSP headers & rewrites
├── requirements.txt                 # Lightweight runtime (~55 MB unzipped for Vercel)
├── requirements-ml.txt              # Streamlit, pytest & legacy ML dependencies
├── CONTRIBUTING.md                  # Contribution & security guidelines
├── LICENSE                          # MIT License
└── README.md
```

---

## 💻 Installation & Local Setup

```powershell
git clone https://github.com/sachinxgautam/TruthLens-AI.git
cd TruthLens-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Option A: Lightweight Vercel-compatible Web App + API
pip install -r requirements.txt

# Option B: Full local environment (Streamlit UI + Pytest + Offline ML)
pip install -r requirements-ml.txt
```

---

## 🔐 Environment Variables

Copy [`.env.example`](.env.example) to `.env` for local configuration (`.env` is excluded by [`.gitignore`](.gitignore)) or configure variables in your deployment provider:

| Variable | Required? | Description |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Optional | Google Custom Search JSON API key (server-side only). |
| `GOOGLE_CSE_ID` | Optional | Google Programmable Search Engine CX ID. |
| `SERPAPI_API_KEY` | Optional | SerpAPI Google News key (used if Google CSE is unset). |
| `ALLOWED_ORIGINS` | Optional | Comma-separated allowed CORS origins (defaults to same-origin only). |

When no API keys are provided, TruthLens AI defaults to the **official public Google News RSS feed** (`https://news.google.com/rss/search`) without requiring credentials. API keys are never sent to frontend JavaScript and are scrubbed from exception text.

---

## ▶️ Running the Application

**1. Run the Vercel-compatible Web App locally (`public/` + `api/`):**
```powershell
python run_web.py
```
Open `http://localhost:8000` in your browser.

**2. Run the Streamlit Dashboard locally:**
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🧪 Running Tests

Install dev/test dependencies via `requirements-ml.txt`, then run:

```powershell
pytest -v
```

Syntax and configuration validation checks:
```powershell
node --check public/app.js
python -m py_compile app.py run_web.py api/verify.py api/health.py src/verify.py src/search_service.py src/url_extractor.py
python -c "import json; json.load(open('vercel.json')); print('vercel.json OK')"
```

---

## 📡 API Documentation

### `GET /api/health`
Returns service health and the currently active authorized search provider name (never leaks API secrets).

```json
{
  "status": "ok",
  "service": "TruthLens AI",
  "search_provider": "Google News RSS (Official Public Feed)"
}
```

### `POST /api/verify`
Verifies a news article URL, headline, or pasted article text.

**Request Body:**
```json
{
  "mode": "headline",
  "input": "Chandrayaan-3 successfully lands on the Moon"
}
```
- `mode`: `"url"` | `"headline"` | `"text"`
- `input`: Non-empty string (`<= 2,048` chars for URLs, `<= 600` for headlines, `<= 50,000` for pasted text).

**Example Response (`200 OK`):**
```json
{
  "mode": "headline",
  "status": "REAL",
  "short_explanation": "Confirmed by 6 trusted news publishers (...) reporting the same central claim, with no contradicting evidence.",
  "verification_completed": true,
  "extraction_failed": false,
  "allow_manual_fallback": false,
  "auto_verified_restricted": false,
  "search_provider": "Google News RSS (Official Public Feed)",
  "counts": {
    "total_found": 66,
    "supporting": 6,
    "contradicting": 0,
    "excluded": 59,
    "irrelevant": 59,
    "insufficient": 0,
    "duplicates_collapsed": 0
  },
  "sources": [
    {
      "source_name": "Al Jazeera",
      "headline": "How did the world react to India’s ‘historic’ moon landing?",
      "published_date": "Wed, 23 Aug 2023 07:00:00 GMT",
      "url": "https://www.aljazeera.com/news/2023/8/23/how-did-the-world-react-to-indias-historic-moon-landing",
      "summary": "Confirms reporting involving Moon and aligns with the submitted central claim.",
      "stance": "Supports",
      "classification_label": "SUPPORTS",
      "is_conflict": false,
      "is_direct_debunk": false
    }
  ]
}
```

**Error Responses:** `400` (invalid input/JSON), `405` (wrong HTTP method), `413` (>128 KB payload), `415` (non-JSON Content-Type), `429` (rate limit exceeded).

---

## 📸 Screenshots

> Replace the placeholders below with final screenshots of your deployed production UI inside `screenshots/`:

- **Landing & URL Verification (`FAKE` Verdict):** `screenshots/landing-url-fake-placeholder.png` *(placeholder — capture and add your screenshot)*
- **Headline Verification (`REAL` Verdict):** `screenshots/headline-real-placeholder.png` *(placeholder — capture and add your screenshot)*
- **Mobile Responsive View:** `screenshots/mobile-responsive-placeholder.png` *(placeholder — capture and add your screenshot)*

---

## 🚀 Deployment Guide (Vercel & Streamlit)

### Vercel Full-Stack Deployment (Recommended)
1. Import the repository at [vercel.com/new](https://vercel.com/new).
2. Keep **Root Directory** at `./` and **Framework Preset** as `Other`. Vercel automatically uses [vercel.json](vercel.json) to serve `public/`, deploy `api/verify.py` + `api/health.py`, and install the lightweight [requirements.txt](requirements.txt).
3. Configure optional search keys under **Settings → Environment Variables** (or leave empty to use Google News RSS).
4. Deploy and check `/api/health` + both UI verification modes.

### Streamlit Deployment (Optional Alternative)
Streamlit requires a persistent WebSocket host (not Vercel serverless). To host [app.py](app.py) on Streamlit Community Cloud, Render, or Railway, point the platform's requirements file to [`requirements-ml.txt`](requirements-ml.txt) and start command to `streamlit run app.py`.

---

## ⚠️ Limitations & Responsible-Use Disclaimer

- **Does Not Guarantee Factual Truth:** TruthLens AI compares claims against accessible news coverage retrieved from authorized search providers. Verdicts (`REAL`, `FAKE`, `CONFLICTING REPORTS`, `NOT VERIFIED`) summarize available published evidence at the time of verification and are **not infallible fact-checking guarantees**. Users should read the linked primary sources directly before acting on sensitive claims.
- **Anti-Bot & Paywall Restrictions:** Some publishers restrict automated HTTP fetching (`HTTP 401/403`); in those cases TruthLens AI falls back to search verification or prompts the user to paste the article text manually.
- **Snippet & Indexing Latency:** Extremely recent breaking events or niche local claims may temporarily return `NOT VERIFIED` until credible outlets index coverage.
- **Rate Limits:** Public Google News RSS feeds and serverless in-memory rate limiters may throttle high burst traffic.

---

## 🤝 Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for full details.
