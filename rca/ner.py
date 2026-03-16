"""
ner.py
------
Named Entity Recognition using spaCy.
Extracts ORG, PERSON, DATE, MONEY, GPE, etc. from complaint text.
"""

from __future__ import annotations

import spacy
from typing import Dict, List

_nlp = None

ENTITY_TYPES = {"ORG", "PERSON", "DATE", "MONEY", "GPE", "PRODUCT", "LAW", "NORP"}


def _get_nlp():
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise OSError(
                "spaCy model 'en_core_web_sm' not found. "
                "Run: python -m spacy download en_core_web_sm"
            )
    return _nlp


def extract_entities(text: str) -> Dict[str, List[str]]:
    """
    Extract named entities from a complaint string.

    Returns
    -------
    dict  { entity_type: [entity_text, ...] }
        e.g. {"ORG": ["Bank of America"], "DATE": ["January 2023"], ...}
    """
    nlp = _get_nlp()
    doc = nlp(text[:10_000])     # cap to avoid slow NER on massive strings

    entities: Dict[str, List[str]] = {}
    for ent in doc.ents:
        if ent.label_ in ENTITY_TYPES:
            entities.setdefault(ent.label_, [])
            val = ent.text.strip()
            if val and val not in entities[ent.label_]:
                entities[ent.label_].append(val)

    return entities


def entities_to_string(entities: Dict[str, List[str]]) -> str:
    """Flatten entity dict to a readable string for CSV export."""
    parts = []
    for etype, vals in entities.items():
        parts.append(f"{etype}: {', '.join(vals)}")
    return " | ".join(parts) if parts else ""