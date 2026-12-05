"""Tests de l'API FastAPI, évaluation, anti-fuite, dérive et eval gate MLOps."""
import json

import pytest
from airflow.dags.retrain_promote import promote_if_passed, should_trigger_retrain
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.evaluation.eval_rag import check_eval_gate
from src.evaluation.metrics import (
    bootstrap_ci,
    citation_validity_rate,
    mrr,
    recall_at_k,
    refusal_metrics,
)
from src.finetuning.build_dataset import build_examples, verify_no_leakage
from src.monitoring.drift import compute_drift


def test_api_endpoints_and_admin_auth(monkeypatch):
    stored_feedback = []
    reindexed = []
    app = create_app(
        agent_fn=lambda q, strategy=None, filters=None: {
            "trace_id": "trace-123",
            "answer": "Réponse [apixaban#boxed_warning#01]",
            "citations": [{"chunk_id": "apixaban#boxed_warning#01", "doc_id": "apixaban", "text": "Warn"}],
            "refused": False,
            "disclaimer": "Disclaimer",
            "steps": [{"step": 1, "tool": "search_docs"}],
        },
        feedback_fn=lambda doc: stored_feedback.append(doc),
        reindex_fn=lambda s, d: reindexed.append((s, d)),
        health_fn=lambda: ("ok", "ok"),
    )
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok", "qdrant": "ok", "mongodb": "ok"}
    assert "notices_rag_requests_total" in client.get("/metrics").text

    ask_resp = client.post("/ask", json={"question": "What is apixaban warning?"})
    assert ask_resp.status_code == 200
    assert ask_resp.json()["trace_id"] == "trace-123"

    fb_resp = client.post("/feedback", json={"trace_id": "trace-123", "rating": 1, "comment": "Clair"})
    assert fb_resp.status_code == 200
    assert "user_id" not in stored_feedback[0]

    monkeypatch.setenv("ADMIN_API_KEY", "secret-key")
    assert client.post("/admin/reindex", json={"strategy": "section"}).status_code == 403
    ok_admin = client.post(
        "/admin/reindex",
        json={"strategy": "section", "with_download": False},
        headers={"X-API-Key": "secret-key"},
    )
    assert ok_admin.status_code == 200
    assert reindexed == [("section", False)]


def test_evaluation_metrics():
    assert recall_at_k(["a", "b", "c"], ["b", "d"], k=3) == 0.5
    assert mrr(["a", "b", "c"], ["b"]) == 0.5
    assert citation_validity_rate(["a", "b"], {"a", "b", "c"}) == 1.0
    assert citation_validity_rate(["a", "fake"], {"a"}) == 0.5
    ref = refusal_metrics([(True, True), (True, False), (False, False), (False, False)])
    assert ref["refusal_precision"] == 0.5
    assert ref["over_refusal_rate"] == 0.0
    mean, lo, hi = bootstrap_ci([0.8, 0.9, 1.0])
    assert lo <= mean <= hi


def test_finetuning_anti_leakage_guard(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        verify_no_leakage(
            [{"chunk_id": "metformin-hydrochloride#contraindications#01", "question": "q"}],
            {"metformin-hydrochloride#contraindications#01"},
            set(),
        )
    golden_file = tmp_path / "golden_set.json"
    golden_file.write_text(
        json.dumps([
            {
                "id": "q-test",
                "type": "factuelle",
                "split": "test",
                "question": "Test question?",
                "sources_attendues": ["metformin-hydrochloride#contraindications#01"],
            }
        ]),
        encoding="utf-8",
    )
    chunks_file = tmp_path / "section.jsonl"
    chunks_file.write_text(
        "\n".join([
            json.dumps({
                "chunk_id": "metformin-hydrochloride#contraindications#01",
                "principe_actif": "METFORMIN HYDROCHLORIDE",
                "section": "contraindications",
                "text": "Contraindicated in severe renal impairment.",
            }),
            json.dumps({
                "chunk_id": "amlodipine-besylate#dosage_and_administration#01",
                "principe_actif": "AMLODIPINE BESYLATE",
                "section": "dosage_and_administration",
                "text": "Starting dose is 5 mg once daily.",
            }),
            json.dumps({
                "chunk_id": "ezetimibe#dosage_and_administration#01",
                "principe_actif": "EZETIMIBE",
                "section": "dosage_and_administration",
                "text": "Recommended dose is 10 mg once daily.",
            }),
        ]),
        encoding="utf-8",
    )
    out_dir = tmp_path / "ft_out"
    monkeypatch.setattr("src.finetuning.build_dataset.GOLDEN_PATH", golden_file)
    monkeypatch.setattr("src.finetuning.build_dataset.CHUNKS_PATH", chunks_file)
    monkeypatch.setattr("src.finetuning.build_dataset.OUT_DIR", out_dir)
    counts = build_examples()
    assert counts["train"] > 0 and counts["dev"] > 0
    test_chunks = {"metformin-hydrochloride#contraindications#01"}
    train_chunks = {
        json.loads(line)["chunk_id"]
        for line in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    }
    assert not (test_chunks & train_chunks)


def test_drift_detection_detects_shift():
    ref = [{"query_words": 6 + (i % 5), "top_score": 0.80 + (i % 5) * 0.02} for i in range(30)]
    same = [{"query_words": 6 + (i % 5), "top_score": 0.80 + (i % 5) * 0.02} for i in range(30)]
    shifted = [{"query_words": 35 + (i % 5), "top_score": 0.15 + (i % 5) * 0.02} for i in range(30)]
    assert compute_drift(ref, same)["drift_detected"] is False
    assert compute_drift(ref, shifted)["drift_detected"] is True


def test_eval_gate_promotion_and_blocking():
    class FakeRegistry:
        def __init__(self):
            self.calls = []

        def set_registered_model_alias(self, name, alias, version):
            self.calls.append((name, alias, version))

    prod = {"recall_at_5": 0.90, "mrr": 0.80, "faithfulness": 0.90, "valid_citations_rate": 1.0, "refusal_precision": 0.95}
    good = {"recall_at_5": 0.91, "mrr": 0.81, "faithfulness": 0.90, "valid_citations_rate": 1.0, "refusal_precision": 0.95}
    bad = {"recall_at_5": 0.70, "mrr": 0.60, "faithfulness": 0.80, "valid_citations_rate": 0.90, "refusal_precision": 0.80}

    reg = FakeRegistry()
    res_ok = promote_if_passed(good, prod, agent_pass_rate=0.90, registry_client=reg)
    assert res_ok["promoted"] is True
    assert res_ok["alias"] == "production"

    res_bad = promote_if_passed(bad, prod, agent_pass_rate=0.90, registry_client=reg)
    assert res_bad["promoted"] is False
    assert res_bad["alias"] == "staging"
    assert check_eval_gate(bad, prod)[0] is False

    trig, reasons = should_trigger_retrain(
        changed_docs=0, prod_score=0.90, current_score=0.85, feedback_ratings=[-1] * 10 + [1] * 15
    )
    assert trig is True
    assert len(reasons) >= 2
