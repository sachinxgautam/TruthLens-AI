"""
Explainability module for TruthLens AI.

Provides:
1. Local word-level explanations using LIME (Local Interpretable Model-agnostic Explanations).
2. Global feature-importance extraction and visualization using Logistic Regression
   TF-IDF coefficients.

Important Epistemic Disclaimer:
-------------------------------
Highlighted tokens and global weights reflect *statistical associations* learned
from the training corpus (ISOT), NOT evidence of factual truth or verification.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lime.lime_text import LimeTextExplainer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

STATISTICAL_EXPLANATION_DISCLAIMER = (
    "Influential words reflect statistical associations in the training dataset "
    "(writing style, phrasing, and vocabulary patterns), NOT evidence of factual truth."
)


def make_lime_predict_fn(
    vectorizer: TfidfVectorizer,
    model: Any,
    *,
    remove_sources: bool = True,
    stopword_set: set[str] | None = None,
) -> Callable[[Sequence[str]], np.ndarray]:
    """
    Create a probability-prediction wrapper compatible with ``LimeTextExplainer``.

    LIME perturbs the *raw* input article so explanations reference readable words
    from the original text, while each perturbed sample passes through the exact
    same ``clean_text`` normalization used during training.
    """

    def _predict_proba(raw_texts: Sequence[str]) -> np.ndarray:
        cleaned = [
            clean_text(
                t,
                remove_sources=remove_sources,
                remove_stopwords=True,
                lemmatize=True,
                stopword_set=stopword_set,
            )
            for t in raw_texts
        ]
        features = vectorizer.transform(cleaned)
        return model.predict_proba(features)

    return _predict_proba


def explain_prediction_lime(
    raw_text: str,
    predict_proba_fn: Callable[[Sequence[str]], np.ndarray],
    *,
    num_features: int = 12,
    num_samples: int = 800,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Generate a LIME word-level explanation for a single article.

    Returns structured lists of words supporting ``REAL`` (class 1) and
    ``FAKE`` (class 0), along with LIME HTML and statistical disclaimer.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("Cannot explain an empty text input.")

    explainer = LimeTextExplainer(
        class_names=["FAKE", "REAL"],
        random_state=random_state,
    )
    explanation = explainer.explain_instance(
        raw_text,
        predict_proba_fn,
        num_features=num_features,
        num_samples=num_samples,
        labels=(1,),
    )

    # Weights for label=1 (REAL): > 0 pushes toward REAL, < 0 pushes toward FAKE
    feature_weights: list[tuple[str, float]] = explanation.as_list(label=1)

    real_words = [
        {"word": str(word), "weight": round(float(weight), 5)}
        for word, weight in feature_weights
        if weight > 0
    ]
    fake_words = [
        {"word": str(word), "weight": round(float(abs(weight)), 5), "signed_weight": round(float(weight), 5)}
        for word, weight in feature_weights
        if weight < 0
    ]

    real_words.sort(key=lambda item: item["weight"], reverse=True)
    fake_words.sort(key=lambda item: item["weight"], reverse=True)

    return {
        "real_supporting_words": real_words,
        "fake_supporting_words": fake_words,
        "raw_feature_weights": [
            {"word": str(w), "weight_toward_real": round(float(wt), 5)}
            for w, wt in feature_weights
        ],
        "lime_html": explanation.as_html(),
        "disclaimer": STATISTICAL_EXPLANATION_DISCLAIMER,
    }


def extract_global_feature_importance(
    vectorizer: TfidfVectorizer,
    lr_model: LogisticRegression,
    *,
    top_n: int = 20,
) -> dict[str, list[dict[str, float | str]]]:
    """
    Extract top global n-gram weights from a fitted Logistic Regression model.
    """
    feature_names = vectorizer.get_feature_names_out()
    coefs = lr_model.coef_[0]

    top_real_idx = np.argsort(coefs)[-top_n:][::-1]
    top_fake_idx = np.argsort(coefs)[:top_n]

    top_real = [
        {"term": str(feature_names[i]), "coefficient": round(float(coefs[i]), 4)}
        for i in top_real_idx
    ]
    top_fake = [
        {"term": str(feature_names[i]), "coefficient": round(float(coefs[i]), 4)}
        for i in top_fake_idx
    ]
    return {"top_real_terms": top_real, "top_fake_terms": top_fake}


def plot_global_feature_importance(
    vectorizer: TfidfVectorizer,
    lr_model: LogisticRegression,
    output_path: Path,
    *,
    top_n: int = 18,
) -> dict[str, list[dict[str, float | str]]]:
    """
    Generate and save a global Logistic Regression feature-importance bar chart.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    importance = extract_global_feature_importance(vectorizer, lr_model, top_n=top_n)

    real_terms = list(reversed(importance["top_real_terms"]))
    fake_terms = list(reversed(importance["top_fake_terms"]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.patch.set_facecolor("#0f172a")

    # Left panel: FAKE-associated terms (most negative coefficients)
    ax0 = axes[0]
    ax0.set_facecolor("#1e293b")
    ax0.barh(
        [t["term"] for t in fake_terms],
        [abs(float(t["coefficient"])) for t in fake_terms],
        color="#f43f5e",
        alpha=0.9,
    )
    ax0.set_title("Top Terms Associated with FAKE Class\n(|Negative LR Coefficient|)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax0.set_xlabel("Magnitude of Negative Coefficient", color="#cbd5e1")
    ax0.tick_params(colors="#e2e8f0")
    ax0.grid(axis="x", alpha=0.25, color="#475569")

    # Right panel: REAL-associated terms (most positive coefficients)
    ax1 = axes[1]
    ax1.set_facecolor("#1e293b")
    ax1.barh(
        [t["term"] for t in real_terms],
        [float(t["coefficient"]) for t in real_terms],
        color="#22c55e",
        alpha=0.9,
    )
    ax1.set_title("Top Terms Associated with REAL Class\n(Positive LR Coefficient)", fontsize=11, fontweight="bold", color="#f8fafc")
    ax1.set_xlabel("Positive Coefficient", color="#cbd5e1")
    ax1.tick_params(colors="#e2e8f0")
    ax1.grid(axis="x", alpha=0.25, color="#475569")

    fig.suptitle(
        "TruthLens AI — Global TF-IDF + Logistic Regression Statistical Associations\n"
        "(Note: Statistical patterns in ISOT corpus, not factual verification)",
        fontsize=13,
        fontweight="bold",
        color="#f8fafc",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=180)
    plt.close(fig)

    json_path = output_path.with_suffix(".json")
    json_path.write_text(json.dumps(importance, indent=2), encoding="utf-8")
    return importance
