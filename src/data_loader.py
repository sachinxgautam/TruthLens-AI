"""
Dataset discovery, loading, validation, and exploratory audit utilities
for the ISOT Fake News Dataset and the LIAR Dataset.

TruthLens AI never fabricates or silently substitutes datasets. If expected
files are missing, explicit instructions are raised pointing to ``data/README.md``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

LIAR_COLUMNS = [
    "id",
    "label",
    "statement",
    "subject",
    "speaker",
    "speaker_job",
    "state_info",
    "party_affiliation",
    "barely_true_counts",
    "false_counts",
    "half_true_counts",
    "mostly_true_counts",
    "pants_on_fire_counts",
    "context",
]

# Standard binary mapping from LIAR 6-way ratings to ISOT-compatible labels.
# 1 = REAL-like (true, mostly-true), 0 = FAKE-like (false, pants-fire, barely-true).
LIAR_STRICT_BINARY_MAP = {
    "true": 1,
    "mostly-true": 1,
    "barely-true": 0,
    "false": 0,
    "pants-fire": 0,
}

LIAR_INCLUSIVE_BINARY_MAP = {
    **LIAR_STRICT_BINARY_MAP,
    "half-true": 0,
}


def find_isot_files(data_dir: Optional[Path] = None) -> tuple[Path, Path]:
    """Locate ``True.csv`` and ``Fake.csv`` in supported ``data/`` paths."""
    base = Path(data_dir) if data_dir else DATA_DIR
    candidates = [
        (base / "raw" / "isot" / "True.csv", base / "raw" / "isot" / "Fake.csv"),
        (base / "True.csv", base / "Fake.csv"),
        (base / "isot" / "True.csv", base / "isot" / "Fake.csv"),
    ]
    for true_path, fake_path in candidates:
        if true_path.is_file() and fake_path.is_file():
            return true_path, fake_path

    raise FileNotFoundError(
        "ISOT Fake News Dataset files ('True.csv' and 'Fake.csv') were not found.\n"
        f"Checked locations under: {base}\n"
        "Please place True.csv and Fake.csv in 'data/raw/isot/' or 'data/' "
        "following instructions in data/README.md."
    )


def load_isot_dataset(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load ISOT ``True.csv`` (label=1) and ``Fake.csv`` (label=0) into one DataFrame.

    Columns returned: ``title``, ``text``, ``subject``, ``date``, ``label``, ``class_name``.
    """
    true_path, fake_path = find_isot_files(data_dir)
    logger.info("Loading ISOT True.csv from %s", true_path)
    df_true = pd.read_csv(true_path)
    df_true["label"] = 1
    df_true["class_name"] = "REAL"

    logger.info("Loading ISOT Fake.csv from %s", fake_path)
    df_fake = pd.read_csv(fake_path)
    df_fake["label"] = 0
    df_fake["class_name"] = "FAKE"

    df = pd.concat([df_true, df_fake], ignore_index=True)
    return df


def find_liar_files(data_dir: Optional[Path] = None) -> dict[str, Path]:
    """Locate LIAR ``train.tsv``, ``valid.tsv``, and ``test.tsv``."""
    base = Path(data_dir) if data_dir else DATA_DIR
    candidate_dirs = [
        base / "raw" / "liar",
        base / "liar",
        base,
    ]
    for folder in candidate_dirs:
        train_p = folder / "train.tsv"
        valid_p = folder / "valid.tsv"
        test_p = folder / "test.tsv"
        if train_p.is_file() and valid_p.is_file() and test_p.is_file():
            return {"train": train_p, "valid": valid_p, "test": test_p}

    raise FileNotFoundError(
        "LIAR dataset files ('train.tsv', 'valid.tsv', 'test.tsv') were not found.\n"
        f"Checked locations under: {base}\n"
        "Please place them in 'data/raw/liar/' or 'data/' following data/README.md."
    )


def load_liar_dataset(
    data_dir: Optional[Path] = None,
    *,
    splits: tuple[str, ...] = ("test",),
    include_half_true: bool = False,
) -> pd.DataFrame:
    """
    Load LIAR TSV split(s) and map 6-way PolitiFact labels to binary labels.

    Parameters
    ----------
    splits : tuple[str, ...]
        Which LIAR splits to load (e.g. ``('test',)`` or ``('train', 'valid', 'test')``).
    include_half_true : bool
        If False (default), excludes ``half-true`` statements because they sit
        ambiguously between true and false. If True, maps ``half-true`` to ``0`` (FAKE).
    """
    files = find_liar_files(data_dir)
    frames = []
    for split in splits:
        if split not in files:
            raise ValueError(f"Unsupported LIAR split: {split}")
        part = pd.read_csv(
            files[split],
            sep="\t",
            header=None,
            names=LIAR_COLUMNS,
            quoting=3,
            on_bad_lines="warn",
        )
        part["split"] = split
        frames.append(part)

    df = pd.concat(frames, ignore_index=True)
    df["original_label"] = df["label"].astype(str).str.strip().str.lower()

    mapping = LIAR_INCLUSIVE_BINARY_MAP if include_half_true else LIAR_STRICT_BINARY_MAP
    df = df[df["original_label"].isin(mapping)].copy()
    df["label"] = df["original_label"].map(mapping).astype(int)
    df["class_name"] = df["label"].map({1: "REAL", 0: "FAKE"})
    df["text"] = df["statement"].fillna("").astype(str)
    return df.reset_index(drop=True)


def audit_isot_dataset(df: pd.DataFrame) -> dict:
    """
    Compute exploratory data analysis statistics and source-leakage diagnostics
    for the raw ISOT DataFrame.
    """
    combined = (
        df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)
    ).str.strip()

    word_counts = combined.str.split().str.len()
    reuters_mask = combined.str.contains(r"\breuters\b", case=False, regex=True)
    dateline_mask = df["text"].fillna("").astype(str).str.contains(
        r"^\s*[A-Z][A-Z\s.,/()-]{1,50}\(\s*Reuters\s*\)", regex=True
    )

    # Exact duplicate check on raw title + text
    norm = (
        combined.str.lower()
        .str.replace(r"[^a-z\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    dup_total = int(norm.duplicated().sum())

    summary = {
        "total_rows": int(len(df)),
        "class_distribution": {
            "REAL (1)": int((df["label"] == 1).sum()),
            "FAKE (0)": int((df["label"] == 0).sum()),
        },
        "missing_values": {col: int(df[col].isna().sum()) for col in df.columns},
        "empty_text_rows": int((df["text"].fillna("").astype(str).str.strip() == "").sum()),
        "duplicate_articles_normalized": dup_total,
        "subject_distribution": (
            {
                f"{cls} | {subj}": int(cnt)
                for (cls, subj), cnt in df.groupby(["class_name", "subject"]).size().items()
            }
            if "subject" in df.columns
            else {}
        ),
        "article_word_count": {
            "overall_mean": round(float(word_counts.mean()), 2),
            "overall_median": round(float(word_counts.median()), 2),
            "real_mean": round(float(word_counts[df["label"] == 1].mean()), 2),
            "fake_mean": round(float(word_counts[df["label"] == 0].mean()), 2),
            "real_median": round(float(word_counts[df["label"] == 1].median()), 2),
            "fake_median": round(float(word_counts[df["label"] == 0].median()), 2),
        },
        "source_leakage_audit": {
            "reuters_mentions_real_pct": round(
                float(reuters_mask[df["label"] == 1].mean() * 100), 2
            ),
            "reuters_mentions_fake_pct": round(
                float(reuters_mask[df["label"] == 0].mean() * 100), 2
            ),
            "reuters_dateline_real_pct": round(
                float(dateline_mask[df["label"] == 1].mean() * 100), 2
            ),
            "reuters_dateline_fake_pct": round(
                float(dateline_mask[df["label"] == 0].mean() * 100), 2
            ),
        },
    }
    return summary
