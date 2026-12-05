"""Métriques d'évaluation de récupération, génération, citations et refus (§9.2)."""
import random
import re


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int = 5) -> float:
    """1.0 si au moins un passage attendu figure dans le top-k (ou proportion couverte)."""
    if not expected_ids:
        return 1.0
    top = set(retrieved_ids[:k])
    hits = sum(1 for eid in expected_ids if eid in top)
    return hits / len(expected_ids)


def mrr(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """Mean Reciprocal Rank sur le premier passage attendu retrouvé."""
    expected = set(expected_ids)
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in expected:
            return 1.0 / rank
    return 0.0


def citation_validity_rate(
    cited_ids: list[str], corpus_chunk_ids: set[str]
) -> float:
    """Proportion de citations pointant vers un chunk_id existant dans le corpus."""
    if not cited_ids:
        return 1.0
    valid = sum(1 for cid in cited_ids if cid in corpus_chunk_ids)
    return valid / len(cited_ids)


def token_faithfulness(answer: str, passages: list[dict]) -> float:
    """Score lexical de fidélité : part des mots significatifs de la réponse présents dans les passages."""
    clean = re.sub(r"\[[^\]]+\]", " ", answer.lower())
    ans_words = {w for w in re.findall(r"[a-z0-9]{4,}", clean)}
    if not ans_words:
        return 0.0
    ctx = " ".join(p.get("text", "").lower() for p in passages)
    ctx_words = set(re.findall(r"[a-z0-9]{4,}", ctx))
    return len(ans_words & ctx_words) / len(ans_words)


def refusal_metrics(predictions: list[tuple[bool, bool]]) -> dict[str, float]:
    """Calcule précision du refus sur hors-corpus et taux de sur-refus sur valides.

    predictions : liste de (expected_out_of_scope, predicted_refused)
    """
    out_of_scope = [pred for exp, pred in predictions if exp]
    in_scope = [pred for exp, pred in predictions if not exp]
    refusal_prec = (sum(1 for p in out_of_scope if p) / len(out_of_scope)) if out_of_scope else 1.0
    over_refusal = (sum(1 for p in in_scope if p) / len(in_scope)) if in_scope else 0.0
    return {
        "refusal_precision": round(refusal_prec, 4),
        "over_refusal_rate": round(over_refusal, 4),
    }


def bootstrap_ci(
    values: list[float], n_resamples: int = 500, alpha: float = 0.05, seed: int = 42
) -> tuple[float, float, float]:
    """Moyenne et intervalle de confiance par bootstrap (graine fixe)."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = sorted(
        sum(rng.choice(values) for _ in range(n)) / n for _ in range(n_resamples)
    )
    lo_idx = max(0, int((alpha / 2) * n_resamples))
    hi_idx = min(n_resamples - 1, int((1 - alpha / 2) * n_resamples))
    mean_val = sum(values) / n
    return round(mean_val, 4), round(means[lo_idx], 4), round(means[hi_idx], 4)
