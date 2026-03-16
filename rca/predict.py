"""
predict.py
----------
Inference for both MLP (narrative) and LightGBM metadata classifier.
Falls back to metadata classifier when MLP confidence is low,
then to TF-IDF keywords if metadata is also unavailable.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rca.preprocess  import clean_single
from rca.embedder    import embed_single, embed_texts
from rca.train       import ComplaintMLP

MODELS_DIR   = Path("models")
WEIGHTS_PATH = MODELS_DIR / "mlp_weights.pt"
ENCODER_PATH = MODELS_DIR / "label_encoder.pkl"
CONFIG_PATH  = MODELS_DIR / "model_config.json"

META_MODEL   = MODELS_DIR / "meta_classifier.pkl"
META_ENCODER = MODELS_DIR / "meta_label_encoder.pkl"
META_COLS    = MODELS_DIR / "meta_columns.pkl"

CONFIDENCE_THRESHOLD = 0.35
TOP_K_KEYWORDS       = 5

_model        = None
_encoder      = None
_device       = None
_meta_clf     = None
_meta_encoder = None
_meta_cols    = None


def _load_model():
    global _model, _encoder, _device
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"No trained model found at {WEIGHTS_PATH}. Train first via /onboard.")
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    with open(ENCODER_PATH, "rb") as f:
        _encoder = pickle.load(f)
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _model  = ComplaintMLP(input_dim=768, num_classes=cfg["num_classes"],
                           dropout=cfg.get("dropout", 0.3)).to(_device)
    _model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=_device))
    _model.eval()
    print("[predict] MLP model loaded.")


def _load_meta():
    global _meta_clf, _meta_encoder, _meta_cols
    if not META_MODEL.exists():
        return False
    with open(META_MODEL,   "rb") as f: _meta_clf     = pickle.load(f)
    with open(META_ENCODER, "rb") as f: _meta_encoder = pickle.load(f)
    with open(META_COLS,    "rb") as f: _meta_cols    = pickle.load(f)
    print("[predict] Metadata classifier loaded.")
    return True


def _ensure_loaded():
    if _model is None:
        _load_model()
    if _meta_clf is None:
        _load_meta()


def extract_keywords(text: str, top_k: int = TOP_K_KEYWORDS) -> list[str]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(max_features=500, stop_words="english")
    tfidf_matrix = vec.fit_transform([text])
    scores = tfidf_matrix.toarray()[0]
    vocab  = vec.get_feature_names_out()
    top_idx = scores.argsort()[::-1][:top_k]
    return [vocab[i] for i in top_idx if scores[i] > 0]


def predict_meta(metadata: dict) -> dict[str, Any] | None:
    """
    Run metadata-based prediction using LightGBM.
    metadata: dict of {column_name: value} matching the training features.
    Returns prediction dict or None if metadata classifier not available.
    """
    if _meta_clf is None:
        return None

    feature_cols = _meta_cols["feature_cols"]
    oe           = _meta_cols["ordinal_encoder"]

    row = pd.DataFrame([{col: str(metadata.get(col, "Unknown")) for col in feature_cols}])
    X   = oe.transform(row)

    probs      = _meta_clf.predict_proba(X)[0]
    top_idx    = int(probs.argmax())
    confidence = float(probs[top_idx])
    label      = _meta_encoder.inverse_transform([top_idx])[0]

    return {
        "predicted_root_cause": label,
        "confidence_score":     round(confidence, 4),
        "low_confidence":       confidence < CONFIDENCE_THRESHOLD,
        "source":               "metadata_classifier",
    }


def predict_one(text: str, metadata: dict | None = None) -> dict[str, Any]:
    """
    Run prediction on a single raw complaint string.
    If MLP confidence < threshold and metadata is provided,
    falls back to the metadata classifier.
    """
    _ensure_loaded()

    cleaned = clean_single(text)
    emb     = embed_single(cleaned, auto_summarise=True)
    tensor  = torch.tensor(emb, dtype=torch.float32).unsqueeze(0).to(_device)

    with torch.no_grad():
        logits = _model(tensor)
        probs  = F.softmax(logits, dim=1).cpu().numpy()[0]

    top_idx    = int(probs.argmax())
    confidence = float(probs[top_idx])
    label      = _encoder.inverse_transform([top_idx])[0]
    low_conf   = confidence < CONFIDENCE_THRESHOLD

    # ── Metadata fallback ─────────────────────────────────────────────────────
    meta_result = None
    if low_conf and metadata and _meta_clf is not None:
        meta_result = predict_meta(metadata)
        if meta_result and not meta_result["low_confidence"]:
            return {
                "original_text":        text,
                "cleaned_text":         cleaned,
                "predicted_root_cause": meta_result["predicted_root_cause"],
                "top_predicted_label":  meta_result["predicted_root_cause"],
                "confidence_score":     meta_result["confidence_score"],
                "low_confidence":       False,
                "keywords":             [],
                "source":               "metadata_classifier",
            }

    keywords = extract_keywords(cleaned) if low_conf else []

    return {
        "original_text":        text,
        "cleaned_text":         cleaned,
        "predicted_root_cause": label if not low_conf else "Low Confidence",
        "top_predicted_label":  label,
        "confidence_score":     round(confidence, 4),
        "low_confidence":       low_conf,
        "keywords":             keywords,
        "source":               "mlp",
    }


def predict_dataframe(df: pd.DataFrame, text_col: str | None = None) -> pd.DataFrame:
    """Batch predict on a DataFrame."""
    _ensure_loaded()

    if text_col is None:
        for col in df.columns:
            if "narrative" in col.lower() or "complaint" in col.lower():
                text_col = col
                break
        else:
            raise ValueError(f"Cannot find complaint text column. Available: {list(df.columns)}")

    texts   = df[text_col].fillna("").astype(str).tolist()
    cleaned = [clean_single(t) for t in texts]

    print(f"[predict] Embedding {len(texts):,} complaints ...")
    embs = embed_texts(cleaned, auto_summarise=False, batch_size=64, show_progress=True)

    tensors = torch.tensor(embs, dtype=torch.float32).to(_device)
    with torch.no_grad():
        logits = _model(tensors)
        probs  = F.softmax(logits, dim=1).cpu().numpy()

    top_idx    = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    labels     = _encoder.inverse_transform(top_idx)
    low_conf   = confidence < CONFIDENCE_THRESHOLD

    result = df.copy()
    result["original_text"]        = texts
    result["cleaned_text"]         = cleaned
    result["predicted_root_cause"] = [
        lbl if not lc else "Low Confidence"
        for lbl, lc in zip(labels, low_conf)
    ]
    result["confidence_score"] = np.round(confidence, 4)
    result["source"]           = "mlp"
    result["keywords"]         = [
        ", ".join(extract_keywords(t)) if lc else ""
        for t, lc in zip(cleaned, low_conf)
    ]
    return result