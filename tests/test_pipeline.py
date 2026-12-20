"""Unit and integration tests for TruthLens AI core modules."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.data_loader import audit_isot_dataset, load_isot_dataset, load_liar_dataset
from src.evaluate import compute_classification_metrics, perform_error_analysis
from src.explain import (
    explain_prediction_lime,
    extract_global_feature_importance,
    make_lime_predict_fn,
)
from src.predict import TruthLensPredictor
from src.preprocessing import (
    clean_text,
    normalize_for_dedup,
    prepare_dataframe,
    strip_source_and_location_tags,
)


def test_strip_source_and_location_tags_removes_reuters_dateline() -> None:
    text = "WASHINGTON (Reuters) - Lawmakers voted on the budget bill Tuesday."
    stripped = strip_source_and_location_tags(text)
    assert "reuters" not in stripped.lower()
    assert "lawmakers voted" in stripped.lower()


def test_prepare_dataframe_strips_body_dateline_after_title() -> None:
    df = pd.DataFrame(
        {
            "title": ["Senate passes infrastructure bill"],
            "text": ["WASHINGTON (Reuters) - Lawmakers approved the measure on Tuesday."],
            "label": [1],
        }
    )
    cleaned, _ = prepare_dataframe(df, deduplicate=True)
    assert "reuters" not in cleaned.loc[0, "clean_text"]
    assert "washington" not in cleaned.loc[0, "clean_text"]
    assert "lawmaker" in cleaned.loc[0, "clean_text"]


def test_clean_text_handles_missing_urls_and_punctuation() -> None:
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    raw = "BREAKING!! Check https://example.com/news <p>Economy grows fast!</p> (AP)"
    cleaned = clean_text(raw, remove_sources=True, remove_stopwords=True, lemmatize=False)
    assert "https" not in cleaned
    assert "breaking" in cleaned
    assert "economy" in cleaned


def test_prepare_dataframe_deduplicates_before_split() -> None:
    df = pd.DataFrame(
        {
            "title": ["Title One", "Title One", "Title Two", None],
            "text": [
                "WASHINGTON (Reuters) - Senate passed bill today.",
                "WASHINGTON (Reuters) - Senate passed bill today!",
                "SHOCKING claim about secret moon base revealed.",
                None,
            ],
            "label": [1, 1, 0, 0],
        }
    )
    cleaned, stats = prepare_dataframe(df, deduplicate=True)
    assert stats["initial_rows"] == 4
    assert stats["missing_or_empty_dropped"] == 1
    assert stats["duplicates_removed"] == 1
    assert stats["final_rows"] == 2
    assert not any("reuters" in t for t in cleaned["clean_text"])


def test_normalize_for_dedup_canonicalizes_punctuation() -> None:
    a = normalize_for_dedup("Hello, World! https://x.com")
    b = normalize_for_dedup("  hello world ")
    assert a == b


def test_load_isot_and_liar_raise_helpful_errors_when_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_isot_dataset(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_liar_dataset(data_dir=tmp_path)


def test_audit_isot_dataset_detects_reuters_leakage() -> None:
    df = pd.DataFrame(
        {
            "title": ["Real headline", "Fake headline"],
            "text": [
                "WASHINGTON (Reuters) - Officials spoke today about trade.",
                "Unbelievable secret conspiracy exposed!!",
            ],
            "subject": ["politicsNews", "News"],
            "date": ["2017-01-01", "2017-01-02"],
            "label": [1, 0],
            "class_name": ["REAL", "FAKE"],
        }
    )
    summary = audit_isot_dataset(df)
    assert summary["source_leakage_audit"]["reuters_mentions_real_pct"] == 100.0
    assert summary["source_leakage_audit"]["reuters_mentions_fake_pct"] == 0.0


def test_evaluate_explain_and_predictor_roundtrip(tmp_path: Path) -> None:
    texts = [
        "senate committee approved infrastructure bill budget vote",
        "federal reserve announced interest rate policy update",
        "parliament passed trade agreement after debate",
        "shocking miracle cure doctors hate secret conspiracy",
        "unbelievable alien coverup leaked hidden truth",
        "click now outrageous scandal exposed overnight",
    ]
    labels = np.array([1, 1, 1, 0, 0, 0])

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(random_state=42, max_iter=500).fit(X, labels)

    probs = clf.predict_proba(X)[:, 1]
    preds = clf.predict(X)
    metrics = compute_classification_metrics(labels, preds, probs)
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["roc_auc"] is not None

    # Global feature importance
    imp = extract_global_feature_importance(vec, clf, top_n=3)
    assert len(imp["top_real_terms"]) == 3
    assert len(imp["top_fake_terms"]) == 3

    # LIME explanation
    pred_fn = make_lime_predict_fn(vec, clf)
    lime_out = explain_prediction_lime(
        "Senate committee approved budget vote today.",
        pred_fn,
        num_features=4,
        num_samples=60,
    )
    assert "real_supporting_words" in lime_out
    assert "fake_supporting_words" in lime_out
    assert "statistical associations" in lime_out["disclaimer"].lower()

    # Error analysis artifact saving
    test_df = pd.DataFrame({"title": ["T"] * 6, "subject": ["S"] * 6, "label": labels, "raw_text": texts})
    err_summary = perform_error_analysis(test_df, np.array([0, 1, 1, 1, 0, 0]), probs, tmp_path)
    assert err_summary["total_errors"] == 2
    assert (tmp_path / "error_analysis.json").is_file()

    # Predictor load + predict roundtrip
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    joblib.dump(vec, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(clf, models_dir / "logistic_regression.joblib")
    (models_dir / "metadata.json").write_text(json.dumps({"dataset": "unit-test"}), encoding="utf-8")

    predictor = TruthLensPredictor(models_dir=models_dir)
    res = predictor.predict(
        "Senate committee approved budget vote.",
        include_lime=True,
        num_features=4,
        num_samples=50,
    )
    assert res.predicted_label in {"REAL", "FAKE"}
    assert 0.5 <= res.confidence <= 1.0
    assert res.explanation is not None
