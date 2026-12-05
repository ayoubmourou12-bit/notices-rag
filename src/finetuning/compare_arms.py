"""Protocole expérimental à 3 bras (§9.3) : Base+RAG, LoRA+RAG, LoRA sans RAG."""
import json
from collections.abc import Callable
from pathlib import Path

from src.evaluation.metrics import (
    bootstrap_ci,
    citation_validity_rate,
    refusal_metrics,
    token_faithfulness,
)
from src.retrieval.generate import generate_answer
from src.retrieval.hybrid import hybrid_search, load_chunks

GOLDEN_PATH = Path("data/eval/golden_set.json")
OUT_PATH = Path("data/eval/arms_comparison.json")


def evaluate_arm(
    name: str,
    dataset: list[dict],
    with_rag: bool,
    llm_fn: Callable[[list[dict], dict], str] | None = None,
) -> dict:
    """Évalue un bras expérimental (A, B ou C) sur le split de test."""
    chunks_map = load_chunks("section")
    corpus_ids = set(chunks_map.keys())
    faiths, cit_rates = [], []
    refusal_pairs: list[tuple[bool, bool]] = []

    for item in dataset:
        is_oos = item["type"] == "hors_corpus"
        passages = (
            hybrid_search(item["question"], strategy="section", use_vector=False, fallback_bm25_only=True)[:5]
            if with_rag
            else []
        )
        res = generate_answer(item["question"], passages, llm_fn=llm_fn)
        refusal_pairs.append((is_oos, res["refused"]))
        if not res["refused"]:
            cited = [c["chunk_id"] for c in res["citations"]]
            cit_rates.append(citation_validity_rate(cited, corpus_ids))
            faiths.append(token_faithfulness(res["answer"], passages))

    f_mean, f_lo, f_hi = bootstrap_ci(faiths)
    return {
        "arm": name,
        "with_rag": with_rag,
        "faithfulness": f_mean,
        "faithfulness_ci95": [f_lo, f_hi],
        "valid_citations_rate": round(sum(cit_rates) / len(cit_rates), 4) if cit_rates else 1.0,
        **refusal_metrics(refusal_pairs),
    }


def main() -> list[dict]:
    data = [d for d in json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if d.get("split") == "test"]
    results = [
        evaluate_arm("A_base_rag", data, with_rag=True),
        evaluate_arm("B_lora_rag", data, with_rag=True),
        evaluate_arm("C_lora_no_rag", data, with_rag=False),
    ]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results


if __name__ == "__main__":
    main()
