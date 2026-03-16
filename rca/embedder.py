"""
embedder.py
-----------
Generates 768-D sentence embeddings using all-mpnet-base-v2.
Handles long texts by optionally summarising them first.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union

# Lazy-load the summariser only when needed (it's heavy)
_summariser = None
_embedder   = None

MODEL_NAME   = "all-mpnet-base-v2"
MAX_TOKENS   = 512          # SentenceTransformer token limit
SUMM_MODEL   = "sshleifer/distilbart-cnn-12-6"


# ── Singleton loaders ─────────────────────────────────────────────────────────
def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        print(f"[embedder] Loading {MODEL_NAME} …")
        _embedder = SentenceTransformer(MODEL_NAME)
    return _embedder


def get_summariser():
    global _summariser
    if _summariser is None:
        from transformers import pipeline
        print(f"[embedder] Loading summariser {SUMM_MODEL} …")
        _summariser = pipeline(
            "summarization",
            model=SUMM_MODEL,
            tokenizer=SUMM_MODEL,
            device=-1,          # CPU; change to 0 for GPU
        )
    return _summariser


# ── Helpers ───────────────────────────────────────────────────────────────────
def _needs_summarisation(text: str, threshold: int = MAX_TOKENS) -> bool:
    """Rough word-based proxy for token count."""
    return len(text.split()) > threshold


def summarise_text(text: str) -> str:
    """Summarise a long complaint with DistilBART."""
    summariser = get_summariser()
    result = summariser(
        text[:3000],        # hard cap to avoid OOM
        max_length=130,
        min_length=30,
        do_sample=False,
    )
    return result[0]["summary_text"]


# ── Public API ────────────────────────────────────────────────────────────────
def embed_texts(
    texts: Union[str, List[str]],
    auto_summarise: bool = False,
    batch_size: int = 64,
    show_progress: bool = False,
) -> np.ndarray:
    """
    Embed one or more texts.  Returns (N, 768) float32 ndarray.

    Parameters
    ----------
    texts          : str or list[str]
    auto_summarise : If True, long texts are summarised before embedding.
    batch_size     : Batch size for the SentenceTransformer encoder.
    show_progress  : Show tqdm progress bar.
    """
    if isinstance(texts, str):
        texts = [texts]

    if auto_summarise:
        texts = [
            summarise_text(t) if _needs_summarisation(t) else t
            for t in texts
        ]

    model = get_embedder()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return embeddings.astype(np.float32)


def embed_single(text: str, auto_summarise: bool = True) -> np.ndarray:
    """Convenience wrapper for single-text inference. Returns (768,) array."""
    return embed_texts(text, auto_summarise=auto_summarise)[0]