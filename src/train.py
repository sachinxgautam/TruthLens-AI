"""
End-to-end training, evaluation, explainability, error analysis, and
cross-dataset generalization pipeline for TruthLens AI.

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.data_loader import (
    audit_isot_dataset,
    load_isot_dataset,
    load_liar_dataset,
)
from src.evaluate import (
    compute_classification_metrics,
    perform_error_analysis,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curves,
)
from src.explain import plot_global_feature_importance
from src.preprocessing import clean_text, get_stopwords, prepare_dataframe

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("truthlens.train")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RANDOM_SEED = 42


def _save_eda_charts(raw_df: pd.DataFrame, eda_summary: dict[str, Any], reports_dir: Path) -> None:
    """Generate exploratory data analysis plots for ISOT."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Class & Subject Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    counts = raw_df["class_name"].value_counts()
    axes[0].bar(counts.index, counts.values, color=["#22c55e", "#f43f5e"], alpha=0.9)
    axes[0].set_title("ISOT Raw Class Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Article Count")
    for idx, val in enumerate(counts.values):
        axes[0].text(idx, val + 250, f"{val:,}", ha="center", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    if "subject" in raw_df.columns:
        subj_counts = raw_df.groupby(["subject", "class_name"]).size().unstack(fill_value=0)
        subj_counts.plot(kind="barh", stacked=True, ax=axes[1], color=["#f43f5e", "#22c55e"], alpha=0.9)
        axes[1].set_title("ISOT Subject Distribution by Class", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Article Count")
        axes[1].grid(axis="x", alpha=0.25)
    plt.tight_layout()
    fig.savefig(reports_dir / "eda_class_distribution.png", dpi=180)
    plt.close(fig)

    # 2. Article Word Count Distribution (clipped at 99th percentile for readability)
    combined = (raw_df["title"].fillna("") + " " + raw_df["text"].fillna("")).str.split().str.len()
    plot_df = pd.DataFrame({"word_count": combined, "class_name": raw_df["class_name"]})
    cap = float(plot_df["word_count"].quantile(0.98))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(
        data=plot_df[plot_df["word_count"] <= cap],
        x="word_count",
        hue="class_name",
        bins=45,
        kde=True,
        palette={"REAL": "#22c55e", "FAKE": "#f43f5e"},
        alpha=0.45,
        ax=ax,
    )
    ax.set_title("ISOT Article Length Distribution (Word Count, <=98th pct)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Words per Article")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(reports_dir / "eda_article_length.png", dpi=180)
    plt.close(fig)

    # 3. Source Leakage Audit Bar Chart (Reuters mentions & datelines)
    leak = eda_summary["source_leakage_audit"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    categories = ["Mentions 'Reuters'\nAnywhere", "Starts with '(Reuters)'\nDateline"]
    real_vals = [leak["reuters_mentions_real_pct"], leak["reuters_dateline_real_pct"]]
    fake_vals = [leak["reuters_mentions_fake_pct"], leak["reuters_dateline_fake_pct"]]
    x = np.arange(len(categories))
    width = 0.34
    b1 = ax.bar(x - width / 2, real_vals, width, label="REAL (True.csv)", color="#22c55e")
    b2 = ax.bar(x + width / 2, fake_vals, width, label="FAKE (Fake.csv)", color="#f43f5e")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage of Articles (%)")
    ax.set_title("Source Leakage Audit in Raw ISOT Dataset", fontsize=12, fontweight="bold")
    ax.bar_label(b1, fmt="%.1f%%", padding=3)
    ax.bar_label(b2, fmt="%.1f%%", padding=3)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(reports_dir / "eda_source_leakage.png", dpi=180)
    plt.close(fig)


def _evaluate_cross_dataset_liar(
    vectorizer: TfidfVectorizer,
    lr_model: LogisticRegression,
    nb_model: MultinomialNB,
    stopwords_set: set[str],
    reports_dir: Path,
) -> dict[str, Any]:
    """
    Evaluate ISOT-trained models on the LIAR dataset (strict and inclusive mappings).
    """
    results: dict[str, Any] = {"available": False}
    try:
        liar_strict = load_liar_dataset(splits=("test",), include_half_true=False)
        liar_inclusive = load_liar_dataset(splits=("test",), include_half_true=True)
    except FileNotFoundError as exc:
        logger.warning("LIAR dataset unavailable; skipping cross-dataset test: %s", exc)
        results["error"] = str(exc)
        return results

    results["available"] = True
    results["evaluations"] = {}

    for setting_name, df_liar in [
        ("liar_test_strict_excl_half_true", liar_strict),
        ("liar_test_inclusive_half_true_as_fake", liar_inclusive),
    ]:
        cleaned = df_liar["text"].map(
            lambda t: clean_text(
                t,
                remove_sources=True,
                remove_stopwords=True,
                lemmatize=True,
                stopword_set=stopwords_set,
            )
        )
        valid_mask = cleaned.str.len() > 0
        df_valid = df_liar[valid_mask].reset_index(drop=True)
        X_liar = vectorizer.transform(cleaned[valid_mask])
        y_liar = df_valid["label"].values

        lr_pred = lr_model.predict(X_liar)
        lr_prob = lr_model.predict_proba(X_liar)[:, 1]
        nb_pred = nb_model.predict(X_liar)
        nb_prob = nb_model.predict_proba(X_liar)[:, 1]

        lr_metrics = compute_classification_metrics(y_liar, lr_pred, lr_prob)
        nb_metrics = compute_classification_metrics(y_liar, nb_pred, nb_prob)

        results["evaluations"][setting_name] = {
            "num_samples": int(len(df_valid)),
            "class_balance": {
                "REAL (1)": int((y_liar == 1).sum()),
                "FAKE (0)": int((y_liar == 0).sum()),
            },
            "avg_word_count": round(float(df_valid["text"].str.split().str.len().mean()), 2),
            "logistic_regression": lr_metrics,
            "multinomial_nb": nb_metrics,
        }

        if setting_name == "liar_test_strict_excl_half_true":
            plot_confusion_matrix(
                lr_metrics["confusion_matrix"],
                "Cross-Dataset Confusion Matrix\n(Trained on ISOT -> Tested on LIAR Test Strict)",
                reports_dir / "cross_dataset_liar_cm.png",
            )

    (reports_dir / "cross_dataset_liar.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def _export_real_test_samples(test_df: pd.DataFrame, reports_dir: Path) -> None:
    """
    Save 4 real, non-leaking hold-out test articles for Streamlit demo buttons.
    These come strictly from the ISOT hold-out test split (never fabricated).
    """
    samples = []
    real_candidates = test_df[(test_df["label"] == 1) & (test_df["raw_text"].str.len().between(350, 2200))]
    fake_candidates = test_df[(test_df["label"] == 0) & (test_df["raw_text"].str.len().between(350, 2200))]

    for label_name, pool, count in [("REAL", real_candidates, 2), ("FAKE", fake_candidates, 2)]:
        if len(pool) > 0:
            picked = pool.sample(n=min(count, len(pool)), random_state=RANDOM_SEED)
            for idx, (_, row) in enumerate(picked.iterrows(), start=1):
                samples.append(
                    {
                        "name": f"ISOT Test Sample — {label_name} #{idx} ({row.get('subject', 'News')})",
                        "dataset_label": label_name,
                        "subject": str(row.get("subject", "Unknown")),
                        "text": str(row["raw_text"])[:1800],
                    }
                )

    (reports_dir / "sample_articles.json").write_text(
        json.dumps(samples, indent=2), encoding="utf-8"
    )


def run_training_pipeline(
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Execute full ML pipeline from raw data loading to artifact saving."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Step 1/7: Loading ISOT Fake News Dataset...")
    raw_df = load_isot_dataset()
    eda_summary = audit_isot_dataset(raw_df)
    (reports_dir / "isot_eda_summary.json").write_text(
        json.dumps(eda_summary, indent=2, default=str), encoding="utf-8"
    )
    _save_eda_charts(raw_df, eda_summary, reports_dir)
    logger.info(
        "ISOT raw rows=%d | duplicates=%d | Reuters mentions in REAL=%.1f%% vs FAKE=%.1f%%",
        eda_summary["total_rows"],
        eda_summary["duplicate_articles_normalized"],
        eda_summary["source_leakage_audit"]["reuters_mentions_real_pct"],
        eda_summary["source_leakage_audit"]["reuters_mentions_fake_pct"],
    )

    logger.info("Step 2/7: Deduplicating and preprocessing (removing source & location tags)...")
    clean_df, prep_stats = prepare_dataframe(
        raw_df,
        title_col="title",
        text_col="text",
        label_col="label",
        remove_sources=True,
        remove_stopwords=True,
        lemmatize=True,
        deduplicate=True,
    )
    logger.info("Preprocessing stats: %s", prep_stats)

    logger.info("Step 3/7: Performing stratified 80/20 train/test split (seed=%d)...", RANDOM_SEED)
    train_df, test_df = train_test_split(
        clean_df,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=clean_df["label"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Explicit leakage assertion: 0 shared normalized documents between train and test
    overlap = set(train_df["dedup_key"]) & set(test_df["dedup_key"])
    if overlap:
        raise RuntimeError(f"Data leakage detected! {len(overlap)} overlapping documents in train/test.")

    logger.info("Step 4/7: Fitting TF-IDF vectorizer strictly on training split...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=30000,
        min_df=3,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_df["clean_text"])
    y_train = train_df["label"].values
    X_test = vectorizer.transform(test_df["clean_text"])
    y_test = test_df["label"].values

    logger.info("TF-IDF vocabulary size: %d | Train shape: %s | Test shape: %s", len(vectorizer.vocabulary_), X_train.shape, X_test.shape)

    logger.info("Step 5/7: Training Logistic Regression & Multinomial Naive Bayes...")
    lr_model = LogisticRegression(
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_SEED,
    )
    lr_model.fit(X_train, y_train)

    nb_model = MultinomialNB(alpha=0.5)
    nb_model.fit(X_train, y_train)

    # 5-fold CV on training split only (for variance estimate without touching test set)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    lr_cv_f1 = cross_val_score(
        LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )
    nb_cv_f1 = cross_val_score(
        MultinomialNB(alpha=0.5),
        X_train,
        y_train,
        cv=cv,
        scoring="f1",
    )

    logger.info("Step 6/7: Evaluating models on ISOT hold-out test set...")
    lr_pred = lr_model.predict(X_test)
    lr_prob = lr_model.predict_proba(X_test)[:, 1]
    nb_pred = nb_model.predict(X_test)
    nb_prob = nb_model.predict_proba(X_test)[:, 1]

    lr_metrics = compute_classification_metrics(y_test, lr_pred, lr_prob)
    nb_metrics = compute_classification_metrics(y_test, nb_pred, nb_prob)

    lr_metrics["cv_5fold_f1_mean"] = round(float(lr_cv_f1.mean()), 4)
    lr_metrics["cv_5fold_f1_std"] = round(float(lr_cv_f1.std()), 4)
    nb_metrics["cv_5fold_f1_mean"] = round(float(nb_cv_f1.mean()), 4)
    nb_metrics["cv_5fold_f1_std"] = round(float(nb_cv_f1.std()), 4)

    plot_confusion_matrix(
        lr_metrics["confusion_matrix"],
        "Logistic Regression — Confusion Matrix (ISOT Test)",
        reports_dir / "confusion_matrix_lr.png",
    )
    plot_confusion_matrix(
        nb_metrics["confusion_matrix"],
        "Multinomial Naive Bayes — Confusion Matrix (ISOT Test)",
        reports_dir / "confusion_matrix_nb.png",
    )
    plot_roc_curves(
        {
            "Logistic Regression": (y_test, lr_prob),
            "Multinomial Naive Bayes": (y_test, nb_prob),
        },
        reports_dir / "roc_curves.png",
    )
    plot_model_comparison(
        {
            "Logistic Regression": lr_metrics,
            "Multinomial Naive Bayes": nb_metrics,
        },
        reports_dir / "model_comparison.png",
    )
    global_importance = plot_global_feature_importance(
        vectorizer, lr_model, reports_dir / "global_feature_importance.png", top_n=18
    )

    # Source-leakage ablation on exact same train/test indices (for research comparison)
    stops_no_wire = get_stopwords(include_wire_stopwords=False)
    stops = get_stopwords(include_wire_stopwords=True)
    raw_train_clean_with_sources = train_df["raw_text"].map(
        lambda t: clean_text(t, remove_sources=False, remove_stopwords=True, lemmatize=True, stopword_set=stops_no_wire)
    )
    raw_test_clean_with_sources = test_df["raw_text"].map(
        lambda t: clean_text(t, remove_sources=False, remove_stopwords=True, lemmatize=True, stopword_set=stops_no_wire)
    )
    vec_leaky = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, min_df=3, max_df=0.95, sublinear_tf=True)
    X_train_leaky = vec_leaky.fit_transform(raw_train_clean_with_sources)
    X_test_leaky = vec_leaky.transform(raw_test_clean_with_sources)
    lr_leaky = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED).fit(X_train_leaky, y_train)
    leaky_acc = round(float((lr_leaky.predict(X_test_leaky) == y_test).mean()), 4)
    reuters_weight = None
    if "reuters" in vec_leaky.vocabulary_:
        reuters_weight = round(float(lr_leaky.coef_[0][vec_leaky.vocabulary_["reuters"]]), 4)

    logger.info("Step 7/7: Running error analysis, LIAR cross-dataset evaluation, and saving artifacts...")
    error_summary = perform_error_analysis(test_df, lr_pred, lr_prob, reports_dir)
    liar_results = _evaluate_cross_dataset_liar(vectorizer, lr_model, nb_model, stops, reports_dir)
    _export_real_test_samples(test_df, reports_dir)

    # Save trained artifacts
    joblib.dump(vectorizer, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib")
    joblib.dump(nb_model, models_dir / "multinomial_nb.joblib")

    metadata = {
        "project": "TruthLens AI",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "dataset": "ISOT Fake News Dataset (deduplicated & source-tag stripped)",
        "preprocessing_stats": prep_stats,
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "tfidf_vocabulary_size": int(len(vectorizer.vocabulary_)),
        "tfidf_params": {
            "ngram_range": [1, 2],
            "max_features": 30000,
            "min_df": 3,
            "max_df": 0.95,
            "sublinear_tf": True,
        },
        "models": {
            "Logistic Regression": lr_metrics,
            "Multinomial Naive Bayes": nb_metrics,
        },
        "source_leakage_ablation": {
            "lr_accuracy_without_source_removal": leaky_acc,
            "lr_accuracy_with_source_removal": lr_metrics["accuracy"],
            "reuters_coef_when_uncleaned": reuters_weight,
            "reuters_in_cleaned_vocab": "reuters" in vectorizer.vocabulary_,
        },
        "cross_dataset_liar_available": liar_results.get("available", False),
    }

    (models_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (reports_dir / "evaluation_summary.json").write_text(
        json.dumps(
            {
                "metadata": metadata,
                "global_feature_importance_top5": {
                    "real": global_importance["top_real_terms"][:5],
                    "fake": global_importance["top_fake_terms"][:5],
                },
                "error_analysis_overview": {
                    k: v for k, v in error_summary.items() if k != "high_confidence_examples"
                },
                "cross_dataset_liar": liar_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    logger.info("Training pipeline complete! Models saved to %s, reports to %s", models_dir, reports_dir)
    return metadata


if __name__ == "__main__":
    run_training_pipeline()
