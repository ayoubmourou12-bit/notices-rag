"""Construction du jeu d'entraînement cité sans fuite avec le split test (§9.1, S6)."""
import json
import random
from pathlib import Path

GOLDEN_PATH = Path("data/eval/golden_set.json")
CHUNKS_PATH = Path("data/chunks/section.jsonl")
OUT_DIR = Path("data/finetuning")

TEMPLATES = {
    "indications_and_usage": "What are the indications for {drug}?",
    "dosage_and_administration": "What is the recommended dosage for {drug}?",
    "contraindications": "What are the contraindications of {drug}?",
    "warnings_and_cautions": "What warnings and precautions apply to {drug}?",
    "drug_interactions": "What are the drug interactions of {drug}?",
    "boxed_warning": "What is the boxed warning for {drug}?",
    "overdosage": "What should be done in case of {drug} overdosage?",
}


def load_test_guard() -> tuple[set[str], set[str]]:
    """Retourne les chunk_ids et questions du split test à exclure impérativement."""
    if not GOLDEN_PATH.exists():
        return set(), set()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    test_items = [g for g in golden if g.get("split") == "test"]
    test_chunks = {cid for g in test_items for cid in g.get("sources_attendues", [])}
    test_questions = {g["question"].strip().lower() for g in test_items}
    return test_chunks, test_questions


def verify_no_leakage(examples: list[dict], test_chunks: set[str], test_questions: set[str]) -> None:
    """Lève une erreur si un exemple d'entraînement touche au jeu de test figé."""
    for ex in examples:
        if ex["chunk_id"] in test_chunks:
            raise ValueError(f"Fuite détectée : {ex['chunk_id']} appartient au jeu de test.")
        if ex["question"].strip().lower() in test_questions:
            raise ValueError("Fuite détectée : question présente dans le jeu de test.")


def build_examples(seed: int = 42, dev_ratio: float = 0.15) -> dict[str, int]:
    """Génère les fichiers train.jsonl et dev.jsonl en excluant le jeu de test."""
    test_chunks, test_questions = load_test_guard()
    rows = [json.loads(line) for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    examples = []
    for row in rows:
        cid = row["chunk_id"]
        if cid in test_chunks:
            continue
        sec = row.get("section")
        if sec not in TEMPLATES:
            continue
        drug = row["principe_actif"].title()
        question = TEMPLATES[sec].format(drug=drug)
        if question.strip().lower() in test_questions:
            continue
        body = row["text"].split("\n", 1)[-1].strip()
        snippet = body[:360].rsplit(" ", 1)[0] if len(body) > 360 else body
        examples.append({
            "chunk_id": cid,
            "question": question,
            "context": row["text"],
            "answer": f"{snippet} [{cid}]",
        })

    verify_no_leakage(examples, test_chunks, test_questions)
    rng = random.Random(seed)
    rng.shuffle(examples)
    cut = max(1, int(len(examples) * (1.0 - dev_ratio)))
    train_set, dev_set = examples[:cut], examples[cut:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, items in (("train.jsonl", train_set), ("dev.jsonl", dev_set)):
        with (OUT_DIR / name).open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Jeu de fine-tuning généré : {len(train_set)} train, {len(dev_set)} dev (0 fuite).")
    return {"train": len(train_set), "dev": len(dev_set)}


if __name__ == "__main__":
    build_examples()
