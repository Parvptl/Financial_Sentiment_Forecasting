"""Target-entity marked text for DeBERTa (paper / model.py methodology)."""

from __future__ import annotations

from .entity_db import EntityDatabase


def create_target_text(headline: str, target_entity: str, entity_db: EntityDatabase) -> str:
    span = entity_db.find_span(headline, target_entity)
    if span:
        s, e = span
        return headline[:s] + "[TARGET] " + headline[s:e] + " [/TARGET]" + headline[e:]
    return "[TARGET] " + target_entity + " [/TARGET] : " + headline
