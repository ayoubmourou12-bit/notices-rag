"""FR-04 : découper les sections nettoyées en morceaux (chunks) selon une stratégie."""
import json
import re
import statistics
import sys
from pathlib import Path

import yaml

PROCESSED = Path("data/processed")
OUT = Path("data/chunks")


def count_words(text: str) -> int:
    return len(text.split())


def pack(units: list[str], max_words: int, joiner: str = "\n") -> list[str]:
    """Regroupe des unités successives en morceaux sans dépasser max_words."""
    chunks, current, size = [], [], 0
    for unit in units:
        w = count_words(unit)
        if current and size + w > max_words:
            chunks.append(joiner.join(current))
            current, size = [], 0
        current.append(unit)
        size += w
    if current:
        chunks.append(joiner.join(current))
    return chunks


def explode(block: str, max_words: int) -> list[str]:
    """Coupe un bloc trop long sur des fins de phrase, en dernier recours sur les mots."""
    if count_words(block) <= max_words:
        return [block]
    units = []
    for sentence in re.split(r"(?<=[.!?])\s+", block):
        words = sentence.split()
        for i in range(0, len(words), max_words):
            units.append(" ".join(words[i:i + max_words]))
    return pack(units, max_words, joiner=" ")

def merge_small(chunks: list[str], min_words: int, hard_cap: int) -> list[str]:
    """Fusionne les morceaux trop petits avec un voisin, sans dépasser hard_cap mots."""
    i = 0
    while i < len(chunks):
        if count_words(chunks[i]) < min_words and len(chunks) > 1:
            if i > 0 and count_words(chunks[i - 1]) + count_words(chunks[i]) <= hard_cap:
                chunks[i - 1] = chunks[i - 1] + "\n" + chunks[i]
                del chunks[i]
                continue
            if i + 1 < len(chunks) and count_words(chunks[i]) + count_words(chunks[i + 1]) <= hard_cap:
                chunks[i + 1] = chunks[i] + "\n" + chunks[i + 1]
                del chunks[i]
                continue
        i += 1
    return chunks

def make_chunk(doc: dict, section: str | None, index: int, body: str, with_context: bool) -> dict:
    text = body
    if with_context:
        text = f'{doc["principe_actif"].title()} - {section.replace("_", " ")}\n{body}'
    return {
        "chunk_id": f'{doc["doc_id"]}#{section or "fixed"}#{index:02d}',
        "doc_id": doc["doc_id"],
        "set_id": doc["set_id"],
        "principe_actif": doc["principe_actif"],
        "classe": doc["classe"],
        "section": section,
        "version": doc["version"],
        "mots": count_words(body),
        "tokens": round(count_words(text) * 1.3),  # estimation, le vrai calcul viendra en FR-05
        "text": text,
    }


def chunk_fixed(doc: dict, cfg: dict) -> list[dict]:
    """Fenêtres de taille fixe sur tout le texte, sans tenir compte des sections."""
    words = " ".join(doc["sections"].values()).split()
    size, step = cfg["max_words"], cfg["max_words"] - cfg["overlap_words"]
    chunks = []
    for n, start in enumerate(range(0, len(words), step), start=1):
        body = " ".join(words[start:start + size])
        chunks.append(make_chunk(doc, None, n, body, with_context=False))
        if start + size >= len(words):  # la fenêtre atteint la fin : on s'arrête
            break
    return chunks


def chunk_section(doc: dict, cfg: dict) -> list[dict]:
    """Un morceau par section, découpé seulement s'il dépasse max_words."""
    chunks = []
    for name, text in doc["sections"].items():
        units = []
        for block in (b.strip() for b in text.split("\n") if b.strip()):
            units.extend(explode(block, cfg["max_words"]))
        bodies = pack(units, cfg["max_words"])
        bodies = merge_small(bodies, cfg["min_words"], cfg["hard_cap_words"])

        for i, body in enumerate(bodies, start=1):
            chunks.append(make_chunk(doc, name, i, body, with_context=True))
    return chunks


STRATEGIES = {"fixed": chunk_fixed, "section": chunk_section}


def main(strategy: str) -> None:
    cfg = yaml.safe_load(Path("configs/chunking.yaml").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = []
    for f in sorted(PROCESSED.glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        chunks.extend(STRATEGIES[strategy](doc, cfg))

    path = OUT / f"{strategy}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")

    sizes = [c["mots"] for c in chunks]
    print(f"{strategy} : {len(chunks)} morceaux | mots min {min(sizes)}, "
          f"médiane {int(statistics.median(sizes))}, max {max(sizes)} -> {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "section")