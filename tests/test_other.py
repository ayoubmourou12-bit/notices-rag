"""Tests de l'index BM25 (FR-06) et des métadonnées MongoDB (FR-07)."""
from src.ingestion.bm25 import tokenize
from src.ingestion.store_metadata import build_fields, first


def test_tokenize_drops_stopwords_and_single_characters():
    tokens = tokenize("Warfarin & the Risk of 5.1 Bleeding")
    assert "warfarin" in tokens
    assert "bleeding" in tokens
    assert "the" not in tokens
    assert "5" not in tokens


def test_first_handles_missing_values():
    assert first(None) is None
    assert first([]) is None
    assert first(["ELIQUIS"]) == "ELIQUIS"


def test_build_fields_matches_schema():
    meta = {
        "set_id": "s", "principe_actif": "APIXABAN", "classe": "anticoagulation",
        "version": "38", "effective_time": "20260424", "source_url": "u",
        "fabricant": "F", "sha256": "h",
    }
    fields = build_fields("apixaban", meta, {"brand_name": ["ELIQUIS"], "route": ["ORAL"], "unii": ["X"]})
    assert fields["version"] == 38  # nombre, pas texte
    assert fields["date_effet"] == "2026-04-24"
    assert fields["nom_commercial"] == "ELIQUIS"
    assert fields["forme"] is None  # on n'invente pas la forme pharmaceutique
    assert fields["langue"] == "en"