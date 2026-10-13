"""Test rapide : poser une question et voir les passages retrouvés."""
import sys
from pathlib import Path

import yaml
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.ingestion.index import collection_name


def main(strategy: str, question: str, k: int = 5) -> None:
    cfg = yaml.safe_load(Path("configs/embedding.yaml").read_text(encoding="utf-8"))
    model = SentenceTransformer(cfg["model"])
    vec = model.encode(cfg["query_prefix"] + question, normalize_embeddings=True)
    client = QdrantClient(url=cfg["qdrant_url"])
    result = client.query_points(
        collection_name(strategy, cfg["model"]), query=vec.tolist(), limit=k, with_payload=True
    )
    for hit in result.points:
        p = hit.payload
        body = p["text"].split("\n", 1)[-1][:110].replace("\n", " ")
        print(f"{hit.score:.3f} | {p['chunk_id']} | " + body.encode("ascii", "replace").decode())


if __name__ == "__main__":
    main(sys.argv[1], " ".join(sys.argv[2:]))