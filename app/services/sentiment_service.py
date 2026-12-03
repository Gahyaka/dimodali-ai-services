import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import joblib

from app.core.config import settings

logger = logging.getLogger(__name__)

SentimentLabel = Literal["positif", "negatif"]
SENTIMENT_CLASSES: Tuple[SentimentLabel, ...] = ("positif", "negatif")

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")

_LABEL_ALIASES: Dict[str, SentimentLabel] = {
    "positif": "positif",
    "positive": "positif",
    "pos": "positif",
    "1": "positif",
    "negatif": "negatif",
    "negative": "negatif",
    "neg": "negatif",
    "0": "negatif",
}


def preprocess_sentiment_text(text: str) -> str:
    """Normalize Indonesian customer review text for TF-IDF sentiment inference."""
    normalized = _URL_PATTERN.sub(" ", text.lower().strip())
    normalized = _NON_ALNUM_PATTERN.sub(" ", normalized)
    return _WHITESPACE_PATTERN.sub(" ", normalized).strip()


def normalize_sentiment_label(raw_label: Any) -> SentimentLabel:
    """Map raw classifier class labels (e.g. 'positif', '1', '0') to canonical labels."""
    key = str(raw_label).strip().lower()
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    raise ValueError(f"Unsupported sentiment class label from model: {raw_label!r}")


class SentimentService:
    """Loads local TF-IDF + classifier artifacts and scores customer review sentiment."""

    def __init__(self, model_dir: Optional[Path] = None) -> None:
        self.vectorizer: Any = None
        self.classifier: Any = None
        self.is_ready: bool = False
        self._load_artifacts(model_dir=model_dir)

    def _load_artifacts(self, model_dir: Optional[Path] = None) -> None:
        target_dir = Path(model_dir) if model_dir is not None else settings.resolved_model_dir
        vec_path = target_dir / settings.SENTIMENT_VECTORIZER_FILENAME
        clf_path = target_dir / settings.SENTIMENT_CLASSIFIER_FILENAME

        self.vectorizer = None
        self.classifier = None
        self.is_ready = False

        if not (vec_path.exists() and clf_path.exists()):
            logger.warning(
                "Sentiment model artifacts not found in %s (%s, %s); running with sentiment_model_ready=False.",
                target_dir,
                vec_path.name,
                clf_path.name,
            )
            return

        try:
            self.vectorizer = joblib.load(vec_path)
            self.classifier = joblib.load(clf_path)
            self.is_ready = True
        except Exception as exc:  # pragma: no cover - defensive load guard
            self.vectorizer = None
            self.classifier = None
            self.is_ready = False
            logger.exception("Failed to load sentiment model artifacts from %s: %s", target_dir, exc)

    def reload(self, model_dir: Optional[Path] = None) -> bool:
        """Reload sentiment artifacts from disk and return readiness status."""
        self._load_artifacts(model_dir=model_dir)
        return self.is_ready

    def _extract_raw_probabilities(self, features: Any) -> Dict[SentimentLabel, float]:
        raw_probs: Dict[SentimentLabel, float] = {label: 0.0 for label in SENTIMENT_CLASSES}

        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(features)[0]
            for raw_cls, prob in zip(self.classifier.classes_, probs):
                canonical = normalize_sentiment_label(raw_cls)
                raw_probs[canonical] += float(prob)
            total = sum(raw_probs.values())
            if total > 0:
                return {label: val / total for label, val in raw_probs.items()}
            return raw_probs

        if hasattr(self.classifier, "decision_function"):
            # Fallback for margin-based models (e.g. LinearSVC) without predict_proba
            score = float(self.classifier.decision_function(features)[0])
            clamped = max(-60.0, min(60.0, score))
            pos_class_prob = 1.0 / (1.0 + math.exp(-clamped))
            classes = list(getattr(self.classifier, "classes_", ["negatif", "positif"]))
            positive_side_label = normalize_sentiment_label(classes[1])
            other_label: SentimentLabel = "negatif" if positive_side_label == "positif" else "positif"
            raw_probs[positive_side_label] = pos_class_prob
            raw_probs[other_label] = 1.0 - pos_class_prob
            return raw_probs

        predicted_label = normalize_sentiment_label(self.classifier.predict(features)[0])
        raw_probs[predicted_label] = 1.0
        return raw_probs

    def predict(self, text: str) -> Tuple[SentimentLabel, float, Dict[str, float]]:
        """Predict sentiment ('positif' | 'negatif'), full-precision confidence, and rounded class probabilities."""
        if not self.is_ready or self.vectorizer is None or self.classifier is None:
            raise RuntimeError("Sentiment model artifacts are not loaded.")

        clean_text = preprocess_sentiment_text(text)
        features = self.vectorizer.transform([clean_text])
        raw_probs = self._extract_raw_probabilities(features)

        best_sentiment = max(SENTIMENT_CLASSES, key=lambda label: raw_probs[label])
        confidence = raw_probs[best_sentiment]
        rounded_probs = {label: round(raw_probs[label], 4) for label in SENTIMENT_CLASSES}
        return best_sentiment, confidence, rounded_probs


sentiment_service = SentimentService()
