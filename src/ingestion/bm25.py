"""FR-06 : index lexical BM25 sur les morceaux."""
import json
import re
import sys
from pathlib import Path

CHUNKS = Path("data/chunks")
OUT = Path("data/index")

STOPWORDS = {
    "the", "and", "for", "are", "was", "were", "with", "that", "this", "these", "those",
    "from", "which", "who", "can", "may", "not", "has", "have", "had", "than", "such",
    "also", "into", "their", "there", "been", "being", "its", "any", "all", "but",
}


def tokenize(text: str) -> list[str]:
    """Minuscules, mots alphanumériques, sans mots vides ni jetons d'une seule lettre."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def build(strategy: str) -> None:
    lines = (CHUNKS / f"{strategy}.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    data = {
        "chunk_ids": [r["chunk_id"] for r in rows],
        "tokens": [tokenize(r["text"]) for r in rows],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"bm25_{strategy}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    total = sum(len(t) for t in data["tokens"])
    print(f"bm25 {strategy} : {len(rows)} morceaux | {total} mots indexés -> {path}")


def search(strategy: str, query: str, k: int = 5) -> list[tuple[str, float]]:
    from rank_bm25 import BM25Okapi

    data = json.loads((OUT / f"bm25_{strategy}.json").read_text(encoding="utf-8"))
    bm25 = BM25Okapi(data["tokens"])
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [(data["chunk_ids"][i], float(scores[i])) for i in order]


if __name__ == "__main__":
    command, strategy = sys.argv[1], sys.argv[2]
    if command == "build":
        build(strategy)
    else:
        for chunk_id, score in search(strategy, " ".join(sys.argv[3:])):
            print(f"{score:.2f} | {chunk_id}")