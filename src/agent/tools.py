"""FR-20, FR-21, FR-22 : outils de l'agent (recherche, métadonnées lecture seule, calcul de dates)."""
import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml
from pymongo import MongoClient

from src.retrieval.hybrid import hybrid_search, load_yaml
from src.retrieval.reranker import rerank

MANIFEST_PATH = Path("data/raw/manifest.json")
SAFE_PROJECTION = {
    "_id": 0,
    "doc_id": 1,
    "set_id": 1,
    "principe_actif": 1,
    "nom_commercial": 1,
    "classe": 1,
    "voie": 1,
    "version": 1,
    "date_effet": 1,
    "fabricant": 1,
    "langue": 1,
    "source_url": 1,
    "historique": 1,
}


def search_docs(
    query: str,
    filters: dict | None = None,
    strategy: str | None = None,
    k: int | None = None,
    use_vector: bool = True,
    use_reranker: bool | None = None,
    encoder=None,
    qdrant_client=None,
    scorer=None,
) -> list[dict]:
    """FR-20 / FR-10 / FR-11 : recherche hybride suivie d'un reranking optionnel."""
    cfg = load_yaml("configs/retrieval.yaml")
    candidates = hybrid_search(
        query=query,
        strategy=strategy or cfg["strategy"],
        k=cfg["top_k_candidates"],
        filters=filters,
        use_vector=use_vector,
        fallback_bm25_only=True,
        encoder=encoder,
        qdrant_client=qdrant_client,
    )
    should_rerank = cfg.get("use_reranker", True) if use_reranker is None else use_reranker
    final_k = k or cfg["top_k_final"]
    if should_rerank or scorer is not None:
        return rerank(query, candidates, top_k=final_k, scorer=scorer)
    return candidates[:final_k]


def _manifest_metadata(doc_id: str | None = None, principe_actif: str | None = None) -> list[dict]:
    """Repli lecture seule sur manifest.json si MongoDB n'est pas joignable."""
    if not MANIFEST_PATH.exists():
        return []
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    results = []
    for did, meta in manifest.items():
        if doc_id and did != doc_id:
            continue
        if principe_actif and meta.get("principe_actif", "").lower() != principe_actif.lower():
            continue
        eff = meta.get("effective_time", "")
        iso_date = f"{eff[:4]}-{eff[4:6]}-{eff[6:8]}" if len(eff) == 8 else eff
        results.append({
            "doc_id": did,
            "set_id": meta.get("set_id"),
            "principe_actif": meta.get("principe_actif"),
            "classe": meta.get("classe"),
            "version": int(meta["version"]) if meta.get("version") else None,
            "date_effet": iso_date,
            "fabricant": meta.get("fabricant"),
            "langue": "en",
            "source_url": meta.get("source_url"),
        })
    return results


def get_metadata(
    doc_id: str | None = None,
    principe_actif: str | None = None,
    mongo_col=None,
    allow_manifest_fallback: bool = True,
) -> list[dict]:
    """FR-21 : interroge MongoDB en lecture seule via une requête strictement paramétrée."""
    query: dict[str, str] = {}
    if doc_id is not None:
        clean_id = re.sub(r"[^a-z0-9-]", "", doc_id.lower())
        if not clean_id:
            raise ValueError("doc_id invalide.")
        query["doc_id"] = clean_id
    if principe_actif is not None:
        clean_name = re.sub(r"[^A-Z0-9 -]", "", principe_actif.upper()).strip()
        if not clean_name:
            raise ValueError("principe_actif invalide.")
        query["principe_actif"] = clean_name

    if mongo_col is not None:
        return list(mongo_col.find(query, SAFE_PROJECTION))

    cfg = yaml.safe_load(Path("configs/mongo.yaml").read_text(encoding="utf-8"))
    mongo_url = os.environ.get("MONGO_RO_URL") or cfg["url"]
    try:
        client = MongoClient(mongo_url, serverSelectionTimeoutMS=1500)
        col = client[cfg["database"]][cfg["collection"]]
        docs = list(col.find(query, SAFE_PROJECTION))
        if docs or not allow_manifest_fallback:
            return docs
    except Exception:
        if not allow_manifest_fallback:
            raise

    return _manifest_metadata(doc_id=query.get("doc_id"), principe_actif=query.get("principe_actif"))


def parse_date(value: str) -> date:
    """Convertit une date YYYY-MM-DD, YYYYMMDD ou 'today' en objet date."""
    val = value.strip().lower()
    if val == "today":
        return date.today()
    if re.fullmatch(r"\d{8}", val):
        return datetime.strptime(val, "%Y%m%d").date()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", val):
        return date.fromisoformat(val)
    raise ValueError(f"Format de date non supporté : {value}")


def date_calc(
    date_a: str,
    date_b: str | None = None,
    op: str = "diff_days",
    days: int = 0,
) -> dict:
    """FR-22 : calculs déterministes de dates et de durées (jamais par le LLM)."""
    d_a = parse_date(date_a)
    if op == "add_days":
        res = d_a + timedelta(days=days)
        return {"op": op, "date_a": d_a.isoformat(), "days": days, "result": res.isoformat()}

    d_b = parse_date(date_b) if date_b else date.today()
    if op in ("diff_days", "age_days"):
        delta = (d_b - d_a).days
        return {
            "op": op,
            "date_a": d_a.isoformat(),
            "date_b": d_b.isoformat(),
            "days": delta,
            "abs_days": abs(delta),
        }
    if op == "diff_months":
        months = (d_b.year - d_a.year) * 12 + (d_b.month - d_a.month)
        return {
            "op": op,
            "date_a": d_a.isoformat(),
            "date_b": d_b.isoformat(),
            "months": months,
            "abs_months": abs(months),
        }
    if op == "is_before":
        return {"op": op, "date_a": d_a.isoformat(), "date_b": d_b.isoformat(), "result": d_a < d_b}
    if op == "is_after":
        return {"op": op, "date_a": d_a.isoformat(), "date_b": d_b.isoformat(), "result": d_a > d_b}
    raise ValueError(f"Opération date_calc inconnue : {op}")
