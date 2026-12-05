"""FR-11 : reranking des meilleurs candidats par un modèle cross-encoder."""
import math
from collections.abc import Callable

from src.retrieval.hybrid import load_yaml

_RERANKER_CACHE: dict[str, object] = {}


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def get_reranker(model_name: str):
    if model_name not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder

        _RERANKER_CACHE[model_name] = CrossEncoder(model_name)
    return _RERANKER_CACHE[model_name]


def rerank(
    query: str,
    passages: list[dict],
    top_k: int | None = None,
    model_name: str | None = None,
    scorer: Callable[[list[tuple[str, str]]], list[float]] | None = None,
) -> list[dict]:
    """Réordonne les passages candidats avec un cross-encoder et normalise le score dans [0, 1]."""
    if not passages:
        return []
    cfg = load_yaml("configs/retrieval.yaml")
    k = top_k or cfg["top_k_final"]
    if not cfg.get("use_reranker", True) and scorer is None:
        return passages[:k]

    pairs = [(query, p["text"]) for p in passages]
    if scorer is not None:
        scores = [float(s) for s in scorer(pairs)]
    else:
        model = get_reranker(model_name or cfg["reranker_model"])
        raw_scores = model.predict(pairs)
        act_name = type(getattr(model, "activation_fn", None)).__name__
        if act_name == "Sigmoid":
            scores = [float(s) for s in raw_scores]
        else:
            scores = [_sigmoid(float(s)) for s in raw_scores]

    reranked = []
    for passage, score in zip(passages, scores):
        reranked.append({**passage, "rerank_score": round(score, 6), "score": round(score, 6)})
    reranked.sort(key=lambda item: -item["score"])
    return reranked[:k]
