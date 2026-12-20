"""
Model evaluation, visualization, error analysis, and cross-dataset testing.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

# Consistent dark-slate portfolio chart styling
plt.rcParams.update(
    {
        "figure.facecolor": "#0f172a",
        "axes.facecolor": "#1e293b",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "grid.color": "#334155",
        "savefig.facecolor": "#0f172a",
        "savefig.edgecolor": "#0f172a",
    }
)


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Compute core binary classification metrics and confusion matrix."""
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["FAKE (0)", "REAL (1)"],
            output_dict=True,
            zero_division=0,
        ),
        "classification_report_text": classification_report(
            y_true,
            y_pred,
            target_names=["FAKE (0)", "REAL (1)"],
            zero_division=0,
        ),
    }

    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    else:
        metrics["roc_auc"] = None

    return metrics


def plot_confusion_matrix(
    cm: list[list[int]] | np.ndarray,
    title: str,
    output_path: Path,
) -> Path:
    """Save a styled confusion matrix heatmap."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Predicted FAKE", "Predicted REAL"],
        yticklabels=["Actual FAKE", "Actual REAL"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_roc_curves(
    roc_inputs: dict[str, tuple[np.ndarray | pd.Series, np.ndarray]],
    output_path: Path,
    title: str = "ROC Curves — ISOT Hold-Out Test Set",
) -> Path:
    """Plot ROC curves for one or more models on the same axes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    colors = ["#38bdf8", "#a855f7", "#22c55e", "#f59e0b"]

    for idx, (name, (y_true, y_prob)) in enumerate(roc_inputs.items()):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        ax.plot(
            fpr,
            tpr,
            lw=2.2,
            color=colors[idx % len(colors)],
            label=f"{name} (AUC = {auc_val:.4f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", lw=1.2, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def plot_model_comparison(
    results_by_model: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Save grouped bar chart comparing model Accuracy, Precision, Recall, F1, ROC-AUC."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    rows = []
    for model_name, metrics in results_by_model.items():
        for k, lbl in zip(metric_keys, metric_labels):
            if metrics.get(k) is not None:
                rows.append({"Model": model_name, "Metric": lbl, "Score": metrics[k]})

    comp_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=comp_df,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#38bdf8", "#a855f7", "#22c55e"][: len(results_by_model)],
        ax=ax,
    )
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Model Performance Comparison (ISOT Test Set)", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.25)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, color="#e2e8f0", padding=2)
    ax.legend(frameon=True, facecolor="#0f172a", edgecolor="#334155")
    plt.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def _tag_error_characteristics(raw_text: str, subject: str = "") -> list[str]:
    """Heuristically tag plausible failure characteristics for qualitative error review."""
    tags: list[str] = []
    lower = raw_text.lower()
    word_count = len(raw_text.split())

    if word_count < 80:
        tags.append("short_or_headline_dominant")
    if any(k in lower for k in ["satire", "parody", "spoof", "the onion", "borowitz", "comedy"]):
        tags.append("satire_or_parody_cues")
    if any(
        k in lower
        for k in ["opinion", "editorial", "commentary", "i think", "in my view", "op-ed", "columnist"]
    ):
        tags.append("opinion_or_editorial_style")
    if any(k in lower for k in ["video", "watch:", "screenshot", "tweet", "facebook post"]):
        tags.append("social_or_multimedia_reference")
    if re.search(r"\b(19\d{2}|200\d|201[0-4])\b", lower):
        tags.append("older_news_or_historical_date")
    if sum(1 for c in raw_text if c in "!?") >= 3 or re.search(r"\b[A-Z]{4,}\b", raw_text):
        tags.append("emphatic_or_sensational_punctuation")
    if subject:
        tags.append(f"subject:{subject}")
    if not tags:
        tags.append("unusual_style_or_ambiguous_phrasing")
    return tags


def perform_error_analysis(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob_real: np.ndarray,
    output_dir: Path,
    max_examples: int = 25,
) -> dict[str, Any]:
    """
    Extract misclassified test examples and summarize failure modes.

    Saves full misclassified samples to JSON/CSV for transparent inspection.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    df_eval = test_df.copy().reset_index(drop=True)
    df_eval["y_true"] = df_eval["label"].astype(int)
    df_eval["y_pred"] = y_pred.astype(int)
    df_eval["prob_real"] = y_prob_real.astype(float)
    df_eval["prob_fake"] = 1.0 - df_eval["prob_real"]
    df_eval["error_type"] = np.where(
        (df_eval["y_true"] == 0) & (df_eval["y_pred"] == 1),
        "False Positive (Actual FAKE -> Pred REAL)",
        np.where(
            (df_eval["y_true"] == 1) & (df_eval["y_pred"] == 0),
            "False Negative (Actual REAL -> Pred FAKE)",
            "Correct",
        ),
    )

    errors_df = df_eval[df_eval["y_true"] != df_eval["y_pred"]].copy()
    errors_df["confidence"] = np.maximum(errors_df["prob_real"], errors_df["prob_fake"])
    errors_df = errors_df.sort_values("confidence", ascending=False).reset_index(drop=True)

    subject_col = "subject" if "subject" in errors_df.columns else None
    examples = []
    tag_counts: dict[str, int] = {}

    for idx, row in errors_df.head(max_examples).iterrows():
        raw_text = str(row.get("raw_text", ""))
        subj = str(row.get("subject", "")) if subject_col else ""
        tags = _tag_error_characteristics(raw_text, subj)
        for tag in tags:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

        examples.append(
            {
                "rank": int(idx + 1),
                "actual": "REAL" if int(row["y_true"]) == 1 else "FAKE",
                "predicted": "REAL" if int(row["y_pred"]) == 1 else "FAKE",
                "error_type": row["error_type"],
                "confidence": round(float(row["confidence"]), 4),
                "prob_real": round(float(row["prob_real"]), 4),
                "subject": subj or "N/A",
                "word_count": len(raw_text.split()),
                "tags": tags,
                "title": str(row.get("title", ""))[:200],
                "snippet": raw_text[:450].replace("\n", " "),
            }
        )

    summary = {
        "total_test_samples": int(len(df_eval)),
        "total_errors": int(len(errors_df)),
        "error_rate": round(float(len(errors_df) / max(len(df_eval), 1)), 4),
        "false_positives_fake_as_real": int(
            ((errors_df["y_true"] == 0) & (errors_df["y_pred"] == 1)).sum()
        ),
        "false_negatives_real_as_fake": int(
            ((errors_df["y_true"] == 1) & (errors_df["y_pred"] == 0)).sum()
        ),
        "top_error_tag_counts_in_sample": tag_counts,
        "high_confidence_examples": examples,
    }

    (output_dir / "error_analysis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    errors_df[
        [
            c
            for c in [
                "title",
                "subject",
                "y_true",
                "y_pred",
                "prob_real",
                "confidence",
                "error_type",
                "raw_text",
            ]
            if c in errors_df.columns
        ]
    ].head(100).to_csv(output_dir / "misclassified_examples.csv", index=False)

    return summary
