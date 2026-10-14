"""FR-05 : calcule les embeddings des morceaux et les indexe dans Qdrant."""
import json
import re
import sys
import uuid
from pathlib import Path

import yaml
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, FieldCondition, Filter, FilterSelector, MatchAny, PointStruct, VectorParams,
)
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

CHUNKS = Path("data/chunks")


def collection_name(strategy: str, model_name: str) -> str:
    """Une collection par couple (stratégie, modèle) : notices_section_multilingual_e5_base."""
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.split("/")[-1].lower())
    return f"notices_{strategy}_{slug}"


def point_id(chunk_id: str) -> str:
    """Identifiant stable : le même morceau reçoit toujours le même UUID."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def main(strategy: str, config_path: str = "configs/embedding.yaml",
         only: set[str] | None = None) -> None:
    """Indexe tous les morceaux (only=None) ou seulement ceux des notices listées."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    lines = (CHUNKS / f"{strategy}.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    if only is not None:
        rows = [r for r in rows if r["doc_id"] in only]
    if not rows:
        print("aucun morceau à indexer")
        return

    texts = [cfg["passage_prefix"] + r["text"] for r in rows]

    # Vrais nombres de jetons, mesurés sans coupure.
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    tok.model_max_length = 100_000
    n_tokens = [len(tok(t)["input_ids"]) for t in texts]

    model = SentenceTransformer(cfg["model"])
    model.max_seq_length = cfg["max_tokens"]
    dim = model.get_embedding_dimension()
    embeddings = model.encode(
        texts, batch_size=cfg["batch_size"], normalize_embeddings=True, show_progress_bar=True
    )

    client = QdrantClient(url=cfg["qdrant_url"])
    name = collection_name(strategy, cfg["model"])
    vectors = VectorParams(size=dim, distance=Distance.COSINE)
    if only is None:
        if client.collection_exists(name):
            client.delete_collection(name)  # indexation complète : on repart de zéro
        client.create_collection(name, vectors_config=vectors)
    else:
        if not client.collection_exists(name):
            client.create_collection(name, vectors_config=vectors)
        # On supprime d'abord les anciens points de ces notices : aucun morceau périmé ne reste.
        client.delete(
            collection_name=name,
            points_selector=FilterSelector(filter=Filter(must=[
                FieldCondition(key="doc_id", match=MatchAny(any=sorted(only)))
            ])),
        )

    points = []
    for r, vec, n in zip(rows, embeddings, n_tokens):
        payload = {
            "chunk_id": r["chunk_id"],
            "doc_id": r["doc_id"],
            "set_id": r["set_id"],
            "principe_actif": r["principe_actif"],
            "classe": r["classe"],
            "section": r["section"],
            "sous_section": r.get("sous_section"),
            "parent_id": r.get("parent_id"),
            "version": r["version"],
            "tokens": n,
            "tronque": n > cfg["max_tokens"],
            "text": r["text"],
        }
        points.append(PointStruct(id=point_id(r["chunk_id"]), vector=vec.tolist(), payload=payload))
    for i in range(0, len(points), 128):
        client.upsert(collection_name=name, points=points[i:i + 128])

    count = client.count(collection_name=name, exact=True).count
    truncated = sum(1 for p in points if p.payload["tronque"])
    n_docs = len({r["doc_id"] for r in rows})
    print(f"{name} : {count} points au total | {len(points)} écrits pour {n_docs} notice(s) "
          f"| dimension {dim} | morceaux tronques {truncated}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "section")