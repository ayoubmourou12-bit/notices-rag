"""FR-02 / FR-03 : extraire, nettoyer et normaliser les sections des notices."""
import json
import re
from pathlib import Path

import yaml

RAW = Path("data/raw")
OUT = Path("data/processed")

# Renvoi nu en fin de puce : (4), (5.1) ou (4 , 5.1) : signature du résumé.
CODE_END = re.compile(r"\(\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*\s*\)\s*$")


def strip_title(text: str, titles: list[str]) -> tuple[str, bool]:
    """Retire le titre (avec son numéro éventuel) collé au début du texte."""
    for title in titles:
        pattern = rf"^\s*(?:\d+(?:\.\d+)?\s+)?{re.escape(title)}\b[:\s]*"
        new, n = re.subn(pattern, "", text, count=1, flags=re.IGNORECASE)
        if n:
            return new, True
    return text, False


def normalize_text(text: str) -> str:
    """Remet les puces sur des lignes séparées et nettoie les espaces."""
    text = text.replace("\xa0", " ").replace("\u2022", "\n- ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokens(line: str) -> tuple[set[str], set[str]]:
    """Mots importants (6 premières lettres) et nombres d'une puce, sans le renvoi final."""
    line = CODE_END.sub("", line.lower())
    words = {w[:6] for w in re.findall(r"[a-z]{4,}", line)}
    numbers = set(re.findall(r"\d+(?:\.\d+)?", line))
    return words, numbers


def drop_summary_bullets(text: str) -> tuple[str, list[str]]:
    """Retire une puce-résumé seulement si une puce complète plus haut la contient,
    mots ET nombres compris."""
    kept, dropped, full_bullets = [], [], []
    for line in text.split("\n"):
        if line.startswith("- "):
            body = line[2:]
            words, nums = tokens(body)
            if CODE_END.search(body):  # puce finissant par un renvoi nu : candidate résumé
                if len(words) >= 2 and any(
                    len(words & fw) / len(words) >= 0.8 and nums <= fn
                    for fw, fn in full_bullets
                ):
                    dropped.append(line)
                    continue
            else:
                full_bullets.append((words, nums))
        kept.append(line)
    return "\n".join(kept), dropped


def to_iso(date: str) -> str:
    """20260827 -> 2026-08-27"""
    return f"{date[:4]}-{date[4:6]}-{date[6:8]}"

def squash(s: str) -> str:
    """Texte avec espaces normalisés, pour comparer sans être gêné par la mise en forme."""
    return re.sub(r"\s+", " ", s).strip()


def drop_repeated_elements(parts: list[str], label: str) -> list[str]:
    """Retire un élément de liste seulement s'il est déjà contenu mot pour mot plus haut."""
    kept, seen = [], ""
    for p in parts:
        flat = squash(p)
        if flat and flat in seen:
            print(f"  [élément répété retiré] {label} : {flat[:60]}")
            continue
        kept.append(p)
        seen += " " + flat
    return kept


def main(config_path: str = "configs/sources.yaml", only: set[str] | None = None) -> None:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    sections_cfg = cfg["sections"]
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)

    for doc_id, meta in manifest.items():
        if only is not None and doc_id not in only:
            continue
        rec = json.loads((RAW / f"{doc_id}.json").read_text(encoding="utf-8"))
        sections = {}
        for name, spec in sections_cfg.items():
            # premier champ non vide parmi les noms possibles
            parts = next((rec[c] for c in spec["champs"] if rec.get(c)), None)
            if not parts:
                continue
            parts = drop_repeated_elements(parts, f"{doc_id} / {name}")
            text = "\n\n".join(parts)
            titles = spec.get("titres", [])
            text, stripped = strip_title(text, titles)
            if titles and not stripped:
                print(f"  [titre non retiré] {doc_id} / {name}")
            text = normalize_text(text)
            dropped = []
            if spec.get("dedoublonner_resume"):
               text, dropped = drop_summary_bullets(text)
            for line in dropped:
                print(f"  [résumé retiré] {doc_id} / {name} : {line[:70]}")
            sections[name] = text

        out = {
            "doc_id": doc_id,
            "set_id": meta["set_id"],
            "principe_actif": meta["principe_actif"],
            "classe": meta["classe"],
            "fabricant": meta["fabricant"],
            "version": int(meta["version"]),
            "date_effet": to_iso(meta["effective_time"]),
            "sections": sections,
        }
        (OUT / f"{doc_id}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        missing = [n for n in sections_cfg if n not in sections]
        total = sum(len(t) for t in sections.values())
        print(f"[ok] {doc_id} : {len(sections)} sections, {total} caractères"
              + (f" | absentes : {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()