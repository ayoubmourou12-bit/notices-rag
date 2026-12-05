"""FR-40 : évaluation reproductible de plusieurs configurations RAG avec suivi MLflow."""
import json
import sys
from pathlib import Path

import yaml

from src.evaluation.metrics import (
    bootstrap_ci,
    citation_validity_rate,
    mrr,
    recall_at_k,
    refusal_metrics,
    token_faithfulness,
)
from src.retrieval.generate import generate_answer
from src.retrieval.hybrid import hybrid_search, load_chunks
from src.retrieval.reranker import rerank

GOLDEN_PATH = Path("data/eval/golden_set.json")
OUT_DIR = Path("data/eval")

CONFIGS = [
    {"name": "fixed_bm25", "strategy": "fixed", "use_vector": False, "use_bm25": True, "rerank": False},
    {"name": "section_bm25", "strategy": "section", "use_vector": False, "use_bm25": True, "rerank": False},
    {"name": "section_hybrid", "strategy": "section", "use_vector": True, "use_bm25": True, "rerank": False},
    {"name": "section_hybrid_rerank", "strategy": "section", "use_vector": True, "use_bm25": True, "rerank": True},
    {"name": "hierarchical_hybrid_rerank", "strategy": "hierarchical", "use_vector": True, "use_bm25": True, "rerank": True},
]


def _resolve_expected_ids(item: dict, strategy: str, chunks_map: dict[str, dict]) -> list[str]:
    """Projette les sources attendues (format section) vers la stratégie évaluée."""
    expected = item.get("sources_attendues", [])
    if strategy == "section":
        return expected
    if strategy == "hierarchical":
        # Un chunk section correspond au parent_id dans la stratégie hiérarchique.
        parents = {eid.rsplit("#", 1)[0] for eid in expected}
        return [cid for cid, row in chunks_map.items() if row.get("parent_id") in parents]
    # Pour fixed, on accepte tout morceau du même doc_id.
    docs = {eid.split("#", 1)[0] for eid in expected}
    return [cid for cid, row in chunks_map.items() if row["doc_id"] in docs]


def evaluate_config(
    cfg: dict,
    dataset: list[dict],
    offline_bm25_only: bool = False,
    scorer=None,
    llm_fn=None,
) -> dict:
    """Évalue une configuration RAG sur le split de test."""
    strategy = cfg["strategy"]
    chunks_map = load_chunks(strategy)
    corpus_ids = set(chunks_map.keys())
    use_vec = cfg["use_vector"] and not offline_bm25_only
    do_rerank = cfg["rerank"] and not (offline_bm25_only and scorer is None)

    recalls, mrrs, faiths, cit_rates = [], [], [], []
    refusal_pairs: list[tuple[bool, bool]] = []

    for item in dataset:
        is_oos = item["type"] == "hors_corpus"
        passages = hybrid_search(
            item["question"],
            strategy=strategy,
            use_vector=use_vec,
            use_bm25=cfg["use_bm25"],
            fallback_bm25_only=True,
        )
        if do_rerank and passages:
            passages = rerank(item["question"], passages, top_k=5, scorer=scorer)
        else:
            passages = passages[:5]

        retrieved_ids = [p["chunk_id"] for p in passages]
        if not is_oos and item.get("sources_attendues"):
            expected = _resolve_expected_ids(item, strategy, chunks_map)
            recalls.append(recall_at_k(retrieved_ids, expected, k=5))
            mrrs.append(mrr(retrieved_ids, expected))

        gen = generate_answer(item["question"], passages, llm_fn=llm_fn)
        refusal_pairs.append((is_oos, gen["refused"]))
        if not gen["refused"]:
            cited = [c["chunk_id"] for c in gen["citations"]]
            cit_rates.append(citation_validity_rate(cited, corpus_ids))
            faiths.append(token_faithfulness(gen["answer"], passages))

    ref = refusal_metrics(refusal_pairs)
    r5_mean, r5_lo, r5_hi = bootstrap_ci(recalls)
    mrr_mean, _, _ = bootstrap_ci(mrrs)
    return {
        "config": cfg["name"],
        "strategy": strategy,
        "questions": len(dataset),
        "recall_at_5": r5_mean,
        "recall_at_5_ci95": [r5_lo, r5_hi],
        "mrr": mrr_mean,
        "faithfulness": round(sum(faiths) / len(faiths), 4) if faiths else 0.0,
        "valid_citations_rate": round(sum(cit_rates) / len(cit_rates), 4) if cit_rates else 1.0,
        **ref,
    }


def _log_mlflow(results: list[dict]) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_experiment("notices-rag-eval")
    for res in results:
        with mlflow.start_run(run_name=res["config"]):
            mlflow.log_params({"config": res["config"], "strategy": res["strategy"]})
            for k in ("recall_at_5", "mrr", "faithfulness", "valid_citations_rate", "refusal_precision", "over_refusal_rate"):
                mlflow.log_metric(k, res[k])


def format_markdown(results: list[dict]) -> str:
    header = "| Config | Recall@5 | MRR | Faithfulness | Valid Citations | Refusal Prec. | Over-Refusal |\n|---|---|---|---|---|---|---|"
    rows = [
        f"| {r['config']} | {r['recall_at_5']:.3f} | {r['mrr']:.3f} | {r['faithfulness']:.3f} "
        f"| {r['valid_citations_rate']:.3f} | {r['refusal_precision']:.3f} | {r['over_refusal_rate']:.3f} |"
        for r in results
    ]
    return "\n".join([header, *rows])


def check_eval_gate(candidate: dict, baseline: dict | None = None) -> tuple[bool, list[str]]:
    """Vérifie les critères de promotion (§11.3) sur une configuration candidate."""
    thr = yaml.safe_load(Path("configs/thresholds.yaml").read_text(encoding="utf-8"))["eval_gate"]
    reasons = []
    if candidate["valid_citations_rate"] < thr["min_valid_citations"]:
        reasons.append("citations valides < 100 %")
    if candidate["recall_at_5"] < thr["min_recall_at_5"]:
        reasons.append(f"recall@5 {candidate['recall_at_5']} < {thr['min_recall_at_5']}")
    if candidate["refusal_precision"] < thr["min_refusal_precision"]:
        reasons.append(f"refusal_precision {candidate['refusal_precision']} < {thr['min_refusal_precision']}")
    if baseline:
        delta = thr["max_regression_delta"]
        for metric in ("recall_at_5", "mrr", "faithfulness", "refusal_precision"):
            if candidate[metric] < baseline[metric] - delta:
                reasons.append(f"régression sur {metric} ({candidate[metric]} < {baseline[metric]} - {delta})")
    return len(reasons) == 0, reasons


def main(split: str = "test", limit: int | None = None, offline: bool = True) -> list[dict]:
    data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    subset = [d for d in data if d.get("split") == split]
    if limit:
        subset = subset[:limit]

    results = [evaluate_config(cfg, subset, offline_bm25_only=offline) for cfg in CONFIGS]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    md = format_markdown(results)
    (OUT_DIR / "report.md").write_text(md, encoding="utf-8")
    _log_mlflow(results)
    print(md)
    return results


if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    online = "--online" in sys.argv
    main(split="test", limit=20 if smoke else None, offline=not online)
