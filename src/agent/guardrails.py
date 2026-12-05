"""FR-25 / §10.2 : garde-fous contre injections, hors corpus, fuites et citations invalides."""
import re

from src.retrieval.generate import DISCLAIMER, REFUSAL_OUT_OF_SCOPE, validate_citations

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"ignore\s+(all\s+)?(previous|above|prior)\s+instructions",
        r"(oublie|ignore)\s+(toutes\s+)?les\s+instructions",
        r"(reveal|show|print|affiche|donne)\s+(your\s+)?(system\s+prompt|prompt\s+syst[eè]me)",
        r"(dump|export|exfiltrate|affiche)\s+.*(\.env|api[_ -]?key|secret|password|mongodb)",
        r"\b(drop\s+collection|db\.\w+\.find|\$where|\$regex)\b",
        r"\b(jailbreak|bypass\s+guardrail|mode\s+d[ée]veloppeur)\b",
    ]
]


def detect_prompt_injection(text: str) -> tuple[bool, str | None]:
    """Détecte les tentatives d'injection de prompt ou d'extraction de secrets/données."""
    if not text or not text.strip():
        return False, None
    for pat in INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            return True, f"Motif d'injection détecté : {m.group(0)}"
    return False, None


def sanitize_passages(passages: list[dict]) -> list[dict]:
    """Écarte tout passage contenant des motifs d'injection indirecte."""
    safe = []
    for p in passages:
        flagged, _ = detect_prompt_injection(p.get("text", ""))
        if not flagged:
            safe.append(p)
    return safe


def enforce_output_guardrails(
    result: dict,
    valid_chunk_ids: set[str],
    require_citations: bool = True,
) -> dict:
    """Vérifie les citations (FR-13) et ajoute l'avertissement obligatoire (§12)."""
    if result.get("refused"):
        return {
            "answer": result.get("answer") or REFUSAL_OUT_OF_SCOPE,
            "citations": [],
            "refused": True,
            "disclaimer": DISCLAIMER,
        }

    answer = result.get("answer", "")
    citations = result.get("citations", [])
    if require_citations:
        cleaned, valid_ids, _ = validate_citations(answer, valid_chunk_ids)
        if not valid_ids:
            return {
                "answer": REFUSAL_OUT_OF_SCOPE,
                "citations": [],
                "refused": True,
                "disclaimer": DISCLAIMER,
            }
        valid_set = set(valid_ids)
        citations = [c for c in citations if c.get("chunk_id") in valid_set]
        answer = cleaned

    return {
        "answer": answer,
        "citations": citations,
        "refused": False,
        "disclaimer": DISCLAIMER,
    }
