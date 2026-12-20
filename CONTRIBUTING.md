# Contributing to TruthLens AI

Thank you for your interest in improving **TruthLens AI**! Contributions that strengthen claim extraction accuracy, security, test coverage, and documentation are welcome.

## Development Setup

1. Clone the repository and create a Python virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements-ml.txt
   ```
2. Copy `.env.example` to `.env` if you want to configure optional Google Custom Search or SerpAPI credentials. Leaving them blank uses the zero-key Google News RSS provider.
3. Run the automated test suite before making changes:
   ```powershell
   pytest -v
   ```

## Guidelines

- **Evidence-First Integrity:** Never fabricate news sources, synthetic metrics, URLs, or publisher matches. Publisher domains must never be treated as standalone proof of factual truth.
- **Security First:** Preserve SSRF checks (`src/url_extractor.py`), error-message key scrubbing (`src/search_service.py`), XSS-safe DOM updates (`public/app.js`), and input validation (`api/verify.py`). Never commit `.env` files, API keys, raw datasets, or large `.joblib` binaries.
- **Testing:** Add unit or integration tests in `tests/` for every bug fix or new verification capability, and confirm `pytest -v` passes cleanly before opening a pull request.
- **Code Quality:** Keep modules focused and readable with clear docstrings and explicit error handling.

## Reporting Security Issues

If you discover a vulnerability (such as SSRF bypass, XSS, or secret exposure), avoid posting exploit details in public issues; report it privately to the repository maintainer with reproduction steps.
