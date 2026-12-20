"""
Inference and single-article prediction API for TruthLens AI.

Loads saved TF-IDF vectorizer and classifiers from ``models/``, applies the
exact preprocessing pipeline used at training time, and optionally computes
LIME word-level explanations.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import joblib

from src.explain import explain_prediction_lime, make_lime_predict_fn
from src.preprocessing import clean_text, get_stopwords

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

CALIBRATION_DISCLAIMER = (
    "Predicted probabilities reflect how closely this text's linguistic and vocabulary "
    "patterns match REAL vs. FAKE examples in the ISOT training dataset. Model scores are "
    "uncalibrated statistical confidence values—NOT factual verification or a truth verdict."
)

SHORT_INPUT_WORD_THRESHOLD = 100
SHORT_INPUT_WARNING_TEMPLATE = (
    "Low-reliability warning: this input contains only {word_count} words "
    "(fewer than 100 words). TruthLens AI was trained on long-form ISOT articles "
    "(~418 words on average); short headlines or snippets carry significantly higher uncertainty."
)


@dataclass
class PredictionResult:
    """Structured output for a single article prediction."""

    predicted_label: str
    predicted_class_id: int
    prob_real: float
    prob_fake: float
    confidence: float
    model_name: str
    input_word_count: int
    is_short_input: bool
    short_input_warning: Optional[str]
    cleaned_token_count: int
    cleaned_preview: str
    calibration_disclaimer: str
    explanation: Optional[dict[str, Any]] = None


class TruthLensPredictor:
    """Stateful inference wrapper caching loaded vectorizer, models, and stopwords."""

    def __init__(self, models_dir: Optional[Path] = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else MODELS_DIR
        self._vectorizer = None
        self._models: dict[str, Any] = {}
        self._metadata: dict[str, Any] = {}
        self._stopwords: Optional[set[str]] = None
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        vec_path = self.models_dir / "tfidf_vectorizer.joblib"
        lr_path = self.models_dir / "logistic_regression.joblib"
        nb_path = self.models_dir / "multinomial_nb.joblib"
        meta_path = self.models_dir / "metadata.json"

        if not vec_path.is_file() or not lr_path.is_file():
            raise FileNotFoundError(
                f"Trained model artifacts not found in {self.models_dir}. "
                "Run `python -m src.train` first after placing the datasets."
            )

        self._vectorizer = joblib.load(vec_path)
        self._models["Logistic Regression"] = joblib.load(lr_path)
        if nb_path.is_file():
            self._models["Multinomial Naive Bayes"] = joblib.load(nb_path)

        if meta_path.is_file():
            self._metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        self._stopwords = get_stopwords()

    @property
    def available_models(self) -> list[str]:
        return list(self._models.keys())

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def predict(
        self,
        raw_text: str,
        *,
        model_name: str = "Logistic Regression",
        include_lime: bool = True,
        num_features: int = 12,
        num_samples: int = 600,
    ) -> PredictionResult:
        """Predict class and optionally generate a LIME explanation for raw article text."""
        if not raw_text or not str(raw_text).strip():
            raise ValueError("Please provide non-empty news article text to analyze.")

        if model_name not in self._models:
            raise ValueError(
                f"Unknown model '{model_name}'. Available: {self.available_models}"
            )

        cleaned = clean_text(
            raw_text,
            remove_sources=True,
            remove_stopwords=True,
            lemmatize=True,
            stopword_set=self._stopwords,
        )
        if not cleaned:
            raise ValueError(
                "After removing punctuation, URLs, and stopwords, no analyzable tokens remained. "
                "Please enter a longer English news snippet."
            )

        model = self._models[model_name]
        features = self._vectorizer.transform([cleaned])
        probs = model.predict_proba(features)[0]
        prob_fake = float(probs[0])
        prob_real = float(probs[1])
        pred_id = 1 if prob_real >= 0.5 else 0
        pred_label = "REAL" if pred_id == 1 else "FAKE"
        confidence = max(prob_real, prob_fake)

        explanation = None
        if include_lime:
            predict_fn = make_lime_predict_fn(
                self._vectorizer,
                model,
                remove_sources=True,
                stopword_set=self._stopwords,
            )
            explanation = explain_prediction_lime(
                raw_text,
                predict_fn,
                num_features=num_features,
                num_samples=num_samples,
            )

        tokens = cleaned.split()
        input_word_count = len(str(raw_text).split())
        is_short_input = input_word_count < SHORT_INPUT_WORD_THRESHOLD
        short_warning = (
            SHORT_INPUT_WARNING_TEMPLATE.format(word_count=input_word_count)
            if is_short_input
            else None
        )
        return PredictionResult(
            predicted_label=pred_label,
            predicted_class_id=pred_id,
            prob_real=round(prob_real, 4),
            prob_fake=round(prob_fake, 4),
            confidence=round(confidence, 4),
            model_name=model_name,
            input_word_count=input_word_count,
            is_short_input=is_short_input,
            short_input_warning=short_warning,
            cleaned_token_count=len(tokens),
            cleaned_preview=" ".join(tokens[:40]),
            calibration_disclaimer=CALIBRATION_DISCLAIMER,
            explanation=explanation,
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run single-article TruthLens AI prediction.")
    parser.add_argument("--text", required=True, help="News article text to analyze.")
    parser.add_argument(
        "--model",
        default="Logistic Regression",
        help="Classifier name ('Logistic Regression' or 'Multinomial Naive Bayes').",
    )
    parser.add_argument("--no-lime", action="store_true", help="Skip LIME explanation.")
    args = parser.parse_args()

    predictor = TruthLensPredictor()
    res = predictor.predict(args.text, model_name=args.model, include_lime=not args.no_lime)
    print(f"Model: {res.model_name}")
    print(f"Prediction: {res.predicted_label} (confidence={res.confidence:.2%})")
    print(f"P(REAL)={res.prob_real:.4f}, P(FAKE)={res.prob_fake:.4f}")
    print(f"Disclaimer: {res.calibration_disclaimer}")
    if res.explanation:
        print("Top REAL-supporting words:", res.explanation["real_supporting_words"][:5])
        print("Top FAKE-supporting words:", res.explanation["fake_supporting_words"][:5])


if __name__ == "__main__":
    main()
