"""Tests de la recherche hybride, du reranking et de la génération citée (FR-10 à FR-14)."""
import json

from src.ingestion.bm25 import build as build_bm25
from src.retrieval import hybrid as hybrid_mod
from src.retrieval.generate import (
    REFUSAL_OUT_OF_SCOPE,
    generate_answer,
    validate_citations,
)
from src.retrieval.hybrid import (
    bm25_candidates,
    hybrid_search,
    matches_filters,
    rrf_fuse,
)
from src.retrieval.reranker import rerank


def _setup_temp_corpus(tmp_path, monkeypatch):
    chunks_dir = tmp_path / "chunks"
    index_dir = tmp_path / "index"
    chunks_dir.mkdir()
    rows = [
        {
            "chunk_id": "apixaban#warnings_and_cautions#01",
            "doc_id": "apixaban",
            "principe_actif": "APIXABAN",
            "classe": "anticoagulation",
            "section": "warnings_and_cautions",
            "text": "Apixaban can cause serious bleeding.",
        },
        {
            "chunk_id": "metformin-hydrochloride#contraindications#01",
            "doc_id": "metformin-hydrochloride",
            "principe_actif": "METFORMIN HYDROCHLORIDE",
            "classe": "diabete",
            "section": "contraindications",
            "text": "Metformin is contraindicated in severe renal impairment.",
        },
        {
            "chunk_id": "lisinopril#indications_and_usage#01",
            "doc_id": "lisinopril",
            "principe_actif": "LISINOPRIL",
            "classe": "hypertension",
            "section": "indications_and_usage",
            "text": "Lisinopril treats hypertension and heart failure.",
        },
        {
            "chunk_id": "simvastatin#dosage_and_administration#01",
            "doc_id": "simvastatin",
            "principe_actif": "SIMVASTATIN",
            "classe": "dyslipidemie",
            "section": "dosage_and_administration",
            "text": "Take simvastatin orally once daily in the evening.",
        },
    ]
    (chunks_dir / "section.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    monkeypatch.setattr("src.ingestion.bm25.CHUNKS", chunks_dir)
    monkeypatch.setattr("src.ingestion.bm25.OUT", index_dir)
    monkeypatch.setattr(hybrid_mod, "CHUNKS_DIR", chunks_dir)
    monkeypatch.setattr(hybrid_mod, "BM25_DIR", index_dir)
    monkeypatch.setattr(hybrid_mod, "_CHUNKS_CACHE", {})
    monkeypatch.setattr(hybrid_mod, "_BM25_CACHE", {})
    build_bm25("section")


def test_rrf_fuse_combines_multiple_rankings():
    vec = [("a#s#01", 0.9), ("b#s#01", 0.8)]
    bm25 = [("b#s#01", 12.0), ("c#s#01", 9.0)]
    fused = rrf_fuse([vec, bm25], k=60)
    assert fused[0][0] == "b#s#01"
    assert len(fused) == 3


def test_matches_filters_checks_metadata_fields():
    row = {"doc_id": "apixaban", "principe_actif": "APIXABAN", "section": "contraindications"}
    assert matches_filters(row, {"doc_id": "apixaban", "section": "contraindications"})
    assert not matches_filters(row, {"doc_id": "metformin-hydrochloride"})


def test_bm25_candidates_filters_by_doc_id(tmp_path, monkeypatch):
    _setup_temp_corpus(tmp_path, monkeypatch)
    hits = bm25_candidates("bleeding", strategy="section", k=5, filters={"doc_id": "apixaban"})
    assert hits
    assert all(cid.startswith("apixaban#") for cid, _ in hits)


def test_hybrid_search_runs_with_bm25_fallback(tmp_path, monkeypatch):
    _setup_temp_corpus(tmp_path, monkeypatch)
    passages = hybrid_search(
        "metformin renal impairment",
        strategy="section",
        use_vector=False,
        use_bm25=True,
    )
    assert passages
    assert any(p["doc_id"] == "metformin-hydrochloride" for p in passages)


def test_rerank_orders_by_custom_scorer():
    passages = [
        {"chunk_id": "a#s#01", "doc_id": "a", "text": "first"},
        {"chunk_id": "b#s#01", "doc_id": "b", "text": "second"},
    ]
    out = rerank("query", passages, top_k=1, scorer=lambda pairs: [0.2, 0.9])
    assert len(out) == 1
    assert out[0]["chunk_id"] == "b#s#01"
    assert out[0]["rerank_score"] == 0.9


def test_validate_citations_strips_unknown_chunk_ids():
    cleaned, valid, invalid = validate_citations(
        "Dose is 5 mg [apixaban#dosage_and_administration#01] and fake [fake#s#99].",
        {"apixaban#dosage_and_administration#01"},
    )
    assert valid == ["apixaban#dosage_and_administration#01"]
    assert invalid == ["fake#s#99"]
    assert "[fake#s#99]" not in cleaned


def test_generate_answer_refuses_below_relevance_threshold():
    low = [{"chunk_id": "a#s#01", "doc_id": "a", "text": "irrelevant", "rerank_score": 0.05, "score": 0.05}]
    res = generate_answer("question?", low)
    assert res["refused"] is True
    assert res["answer"] == REFUSAL_OUT_OF_SCOPE
    assert res["citations"] == []


def test_generate_answer_refuses_when_llm_invents_citations():
    passages = [{"chunk_id": "apixaban#boxed_warning#01", "doc_id": "apixaban", "text": "Warning", "rerank_score": 0.9, "score": 0.9}]
    res = generate_answer(
        "What is the warning?",
        passages,
        llm_fn=lambda msgs, cfg: "Answer [invented#doc#99]",
    )
    assert res["refused"] is True
    assert res["citations"] == []


def test_generate_answer_returns_verified_citations():
    passages = [{
        "chunk_id": "apixaban#boxed_warning#01",
        "doc_id": "apixaban",
        "principe_actif": "APIXABAN",
        "section": "boxed_warning",
        "text": "Premature discontinuation increases thrombotic risk.",
        "rerank_score": 0.92,
        "score": 0.92,
    }]
    res = generate_answer(
        "What is the boxed warning?",
        passages,
        llm_fn=lambda msgs, cfg: "Discontinuation increases risk [apixaban#boxed_warning#01].",
    )
    assert res["refused"] is False
    assert len(res["citations"]) == 1
    assert res["citations"][0]["chunk_id"] == "apixaban#boxed_warning#01"
    assert "avis médical" in res["disclaimer"]
