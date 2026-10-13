"""Mesure les vrais jetons des morceaux avec le tokenizer du modèle d'embeddings."""
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

MODEL = "intfloat/multilingual-e5-base"
LIMIT = 512


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.model_max_length = 100_000  # on veut mesurer sans coupure ni avertissement
    for strategy in ["fixed", "section", "hierarchical"]:
        path = Path(f"data/chunks/{strategy}.jsonl")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        counts = [len(tok("passage: " + r["text"])["input_ids"]) for r in rows]
        over = sum(1 for c in counts if c > LIMIT)
        p90 = sorted(counts)[int(0.9 * len(counts))]
        print(f"{strategy} | morceaux {len(rows)} | mediane {int(statistics.median(counts))} "
              f"| p90 {p90} | max {max(counts)} | au-dessus de {LIMIT} : {over}")
        worst = sorted(zip(counts, rows), key=lambda t: -t[0])[:3]
        for c, r in worst:
            print(f"    plus long : {r['chunk_id']} | {c} jetons | {r['mots']} mots")


if __name__ == "__main__":
    main()