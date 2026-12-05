"""FR-10 : recherche hybride (vectorielle Qdrant + lexicale BM25) avec fusion RRF."""
import json
import sys
from pathlib import Path

import yaml
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.ingestion.bm25 import OUT as BM25_DIR
from src.ingestion.bm25 import build as build_bm25
from src.ingestion.bm25 import tokenize
from src.ingestion.index import collection_name

CHUNKS_DIR = Path("data/chunks")
FILTER_KEYS = ("doc_id", "principe_actif", "classe", "section")
FR_STOPWORDS = {
    "le", "la", "les", "de", "du", "des", "un", "une", "et", "ou", "en", "au", "aux",
    "est", "sont", "ce", "qui", "que", "quoi", "quel", "quelle", "quels", "quelles",
    "dans", "sur", "pour", "par", "avec", "sans", "comment", "combien", "donne",
}
_CHUNKS_CACHE: dict[str, dict[str, dict]] = {}
_BM25_CACHE: dict[str, tuple[list[str], object]] = {}


def load_yaml(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_chunks(strategy: str) -> dict[str, dict]:
    """Charge les morceaux d'une stratégie indexés par chunk_id (avec cache mémoire)."""
    if strategy in _CHUNKS_CACHE:
        return _CHUNKS_CACHE[strategy]
    path = CHUNKS_DIR / f"{strategy}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Fichier de morceaux introuvable : {path}")
    chunks = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            chunks[row["chunk_id"]] = row
    _CHUNKS_CACHE[strategy] = chunks
    return chunks


def matches_filters(row: dict, filters: dict | None) -> bool:
    """Vérifie si un morceau respecte les filtres de métadonnées demandés."""
    if not filters:
        return True
    for key in FILTER_KEYS:
        expected = filters.get(key)
        if expected is None:
            continue
        actual = row.get(key)
        if actual is None or str(actual).lower() != str(expected).lower():
            return False
    return True


def build_qdrant_filter(filters: dict | None) -> Filter | None:
    """Construit un filtre Qdrant paramétré à partir des clés autorisées."""
    if not filters:
        return None
    conditions = []
    for key in FILTER_KEYS:
        val = filters.get(key)
        if val is not None:
            if key == "principe_actif":
                val = str(val).upper()
            conditions.append(FieldCondition(key=key, match=MatchValue(value=val)))
    return Filter(must=conditions) if conditions else None


def rrf_fuse(rankings: list[list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float]]:
    """Fusionne plusieurs classements par Reciprocal Rank Fusion : sum(1 / (k + rang))."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


def _get_bm25(strategy: str) -> tuple[list[str], object]:
    if strategy in _BM25_CACHE:
        return _BM25_CACHE[strategy]
    from rank_bm25 import BM25Okapi

    index_path = BM25_DIR / f"bm25_{strategy}.json"
    if not index_path.exists():
        build_bm25(strategy)
    data = json.loads(index_path.read_text(encoding="utf-8"))
    bm25 = BM25Okapi(data["tokens"])
    _BM25_CACHE[strategy] = (data["chunk_ids"], bm25)
    return _BM25_CACHE[strategy]


def bm25_candidates(
    query: str,
    strategy: str,
    k: int = 20,
    filters: dict | None = None,
    chunks_map: dict[str, dict] | None = None,
) -> list[tuple[str, float]]:
    """Recherche lexicale BM25 avec filtrage optionnel sur les métadonnées."""
    q_tokens = [t for t in tokenize(query) if t not in FR_STOPWORDS]
    if not q_tokens:
        return []

    chunk_ids, bm25 = _get_bm25(strategy)
    scores = bm25.get_scores(q_tokens)
    chunks_map = chunks_map if chunks_map is not None else load_chunks(strategy)

    ranked = []
    for idx in sorted(range(len(scores)), key=lambda i: -scores[i]):
        score = float(scores[idx])
        if score <= 0:
            break
        cid = chunk_ids[idx]
        row = chunks_map.get(cid)
        if row and not matches_filters(row, filters):
            continue
        ranked.append((cid, score))
        if len(ranked) >= k:
            break
    return ranked


_ENCODER_CACHE: dict[str, object] = {}


def get_encoder(model_name: str):
    if model_name not in _ENCODER_CACHE:
        from sentence_transformers import SentenceTransformer

        _ENCODER_CACHE[model_name] = SentenceTransformer(model_name)
    return _ENCODER_CACHE[model_name]


def vector_candidates(
    query: str,
    strategy: str,
    k: int,
    emb_cfg: dict,
    filters: dict | None = None,
    encoder=None,
    qdrant_client: QdrantClient | None = None,
) -> list[tuple[str, float]]:
    """Recherche vectorielle dans Qdrant avec le préfixe de requête configuré."""
    model = encoder or get_encoder(emb_cfg["model"])
    vec = model.encode(emb_cfg["query_prefix"] + query, normalize_embeddings=True)
    client = qdrant_client or QdrantClient(url=emb_cfg["qdrant_url"], timeout=10)
    result = client.query_points(
        collection_name=collection_name(strategy, emb_cfg["model"]),
        query=vec.tolist() if hasattr(vec, "tolist") else list(vec),
        query_filter=build_qdrant_filter(filters),
        limit=k,
        with_payload=True,
    )
    return [(hit.payload["chunk_id"], float(hit.score)) for hit in result.points if hit.payload]


def hybrid_search(
    query: str,
    strategy: str | None = None,
    k: int | None = None,
    filters: dict | None = None,
    use_vector: bool = True,
    use_bm25: bool = True,
    fallback_bm25_only: bool = False,
    encoder=None,
    qdrant_client: QdrantClient | None = None,
) -> list[dict]:
    """Exécute la recherche hybride (vectorielle + BM25) puis fusionne par RRF."""
    ret_cfg = load_yaml("configs/retrieval.yaml")
    emb_cfg = load_yaml("configs/embedding.yaml")
    strategy = strategy or ret_cfg["strategy"]
    top_k = k or ret_cfg["top_k_candidates"]
    chunks_map = load_chunks(strategy)

    vec_hits: list[tuple[str, float]] = []
    bm25_hits: list[tuple[str, float]] = []

    if use_vector:
        try:
            vec_hits = vector_candidates(
                query, strategy, ret_cfg["top_k_vector"], emb_cfg,
                filters=filters, encoder=encoder, qdrant_client=qdrant_client,
            )
        except Exception:
            if not (fallback_bm25_only and use_bm25):
                raise

    if use_bm25:
        bm25_hits = bm25_candidates(
            query, strategy, ret_cfg["top_k_bm25"], filters=filters, chunks_map=chunks_map
        )

    rankings = [r for r in (vec_hits, bm25_hits) if r]
    if not rankings:
        return []

    fused = rrf_fuse(rankings, k=ret_cfg["rrf_k"])[:top_k]
    vec_map = dict(vec_hits)
    bm25_map = dict(bm25_hits)

    passages = []
    for cid, rrf_score in fused:
        row = chunks_map.get(cid)
        if not row:
            continue
        passages.append({
            **row,
            "vector_score": vec_map.get(cid),
            "bm25_score": bm25_map.get(cid),
            "rrf_score": round(rrf_score, 6),
            "score": round(rrf_score, 6),
        })
    return passages


if __name__ == "__main__":
    strat = sys.argv[1] if len(sys.argv) > 1 else "section"
    q = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "metformin contraindications renal"
    for p in hybrid_search(q, strategy=strat, fallback_bm25_only=True)[:5]:
        print(f"{p['score']:.4f} | {p['chunk_id']} | {p['text'][:90].replace(chr(10), ' ')}")
