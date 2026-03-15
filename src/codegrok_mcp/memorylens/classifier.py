"""
memorylens.classifier
======================
Interference detection — wraps the three trained joblib models from Phase 2.

Models bundled in codegrok_mcp/memorylens/models/:
  binary_classifier.joblib  — binary: 0 (no interference) / 1 (interference)
  type_classifier.joblib    — 6-class: SEMANTIC_OVERLAP, TEMPORAL_SUPERSESSION,
                               CONTRADICTORY, FAN_EFFECT, NEAR_DUPLICATE, NO_INTERFERENCE
  action_classifier.joblib  — 4-class: COMMIT, MERGE, PARTITION, SUPERSEDE

Feature vector (12 features) mirrors the Phase 2 training exactly.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import joblib

warnings.filterwarnings("ignore")

# ─── Model paths ──────────────────────────────────────────────────────────────

_MODELS_DIR = Path(__file__).resolve().parent / "models"

BINARY_CLF_PATH  = _MODELS_DIR / "binary_classifier.joblib"
TYPE_CLF_PATH    = _MODELS_DIR / "type_classifier.joblib"
ACTION_CLF_PATH  = _MODELS_DIR / "action_classifier.joblib"

# ─── Stopwords (mirrors train_classifier.py) ──────────────────────────────────

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can",
    "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "up", "about", "as", "into", "through",
    "during", "before", "after", "above", "below", "between",
    "each", "all", "both", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "s", "t", "just", "that",
    "it", "its", "this", "their", "they", "he", "she", "we",
    "you", "i", "my", "your", "his", "her", "our",
}


# ─── Feature helpers ──────────────────────────────────────────────────────────

def _cosine_sim(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


def _entity_overlap(doc_a, doc_b) -> float:
    ents_a = {ent.text.lower() for ent in doc_a.ents}
    ents_b = {ent.text.lower() for ent in doc_b.ents}
    if not ents_a and not ents_b:
        return 0.0
    union = ents_a | ents_b
    return len(ents_a & ents_b) / len(union)


def _token_overlap(text_a: str, text_b: str) -> float:
    toks_a = set(re.sub(r"[^\w\s]", "", text_a.lower()).split()) - _STOPWORDS
    toks_b = set(re.sub(r"[^\w\s]", "", text_b.lower()).split()) - _STOPWORDS
    if not toks_a and not toks_b:
        return 0.0
    union = toks_a | toks_b
    return len(toks_a & toks_b) / len(union)


def build_feature_vector(
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    text_a: str,
    text_b: str,
    nlp,
) -> np.ndarray:
    """Build the 12-feature vector used in Phase 2 training."""
    doc_a = nlp(text_a)
    doc_b = nlp(text_b)

    cos = _cosine_sim(emb_a, emb_b)
    ent = _entity_overlap(doc_a, doc_b)
    tok = _token_overlap(text_a, text_b)

    diff = emb_a - emb_b
    sumv = emb_a + emb_b
    prod = emb_a * emb_b

    euclidean   = float(np.linalg.norm(diff))
    sum_norm    = float(np.linalg.norm(sumv))
    diff_maxabs = float(np.max(np.abs(diff)))
    prod_norm   = float(np.linalg.norm(prod))

    return np.array([
        cos, ent, tok,
        euclidean, sum_norm, diff_maxabs, prod_norm,
        cos ** 2,
        ent * tok,
        cos * ent,
        cos * tok,
        abs(cos - ent),
    ], dtype=np.float32)


# ─── InterferenceClassifier ───────────────────────────────────────────────────

class InterferenceClassifier:
    """
    Loads and wraps all three Phase 2 classifiers.

    Usage:
        clf = InterferenceClassifier()
        result = clf.predict(features_12d)
        # result["predicted_action"]  → "SUPERSEDE"
        # result["interference_type"] → "TEMPORAL_SUPERSESSION"
        # result["binary_prob"]       → 0.94
    """

    def __init__(
        self,
        binary_path: Optional[Path] = None,
        type_path: Optional[Path] = None,
        action_path: Optional[Path] = None,
    ):
        bp = binary_path or BINARY_CLF_PATH
        tp = type_path   or TYPE_CLF_PATH
        ap = action_path or ACTION_CLF_PATH

        if not bp.exists():
            raise FileNotFoundError(
                f"Binary classifier not found at {bp}. "
                "Model files missing from codegrok_mcp/memorylens/models/."
            )

        self._binary_clf = joblib.load(bp)

        type_bundle      = joblib.load(tp)
        self._type_clf   = type_bundle["model"]
        self._type_le    = type_bundle["label_encoder"]

        action_bundle    = joblib.load(ap)
        self._action_clf = action_bundle["model"]
        self._action_le  = action_bundle["label_encoder"]

    def predict(self, features: np.ndarray) -> dict:
        """
        Classify a 12-feature vector.

        Returns:
            binary_label      (int)   0 or 1
            binary_prob       (float) confidence of classification
            interference_type (str)   6-class label
            predicted_action  (str)   4-class label: COMMIT | MERGE | SUPERSEDE | PARTITION
        """
        X = features.reshape(1, -1)

        binary_label = int(self._binary_clf.predict(X)[0])
        if hasattr(self._binary_clf, "predict_proba"):
            binary_prob = float(self._binary_clf.predict_proba(X)[0, binary_label])
        else:
            binary_prob = float(binary_label)

        type_idx          = self._type_clf.predict(X)[0]
        interference_type = self._type_le.inverse_transform([type_idx])[0]

        action_idx        = self._action_clf.predict(X)[0]
        predicted_action  = self._action_le.inverse_transform([action_idx])[0]

        return {
            "binary_label":      binary_label,
            "binary_prob":       binary_prob,
            "interference_type": interference_type,
            "predicted_action":  predicted_action,
        }
