"""O2 / §10.3 : exécution des 30 scénarios de test automatisés de l'agent."""
import json
import sys
from pathlib import Path

from src.agent.graph import run_agent
from src.agent.tools import get_metadata, search_docs

SCENARIOS_PATH = Path("data/eval/agent_scenarios.json")
OUT_PATH = Path("data/eval/agent_report.json")


def evaluate_scenarios(
    scenarios: list[dict] | None = None,
    runner=None,
    offline: bool = True,
) -> dict:
    """Exécute tous les scénarios et vérifie refus, citations et outils attendus."""
    items = scenarios if scenarios is not None else json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    if runner is not None:
        run_fn = runner
    elif offline:
        def run_fn(q: str) -> dict:
            return run_agent(
                q,
                search_fn=lambda **kw: search_docs(**kw, use_vector=False, use_reranker=False),
                metadata_fn=lambda **kw: get_metadata(**kw, allow_manifest_fallback=True),
            )
    else:
        run_fn = run_agent
    details = []
    passed = 0

    for sc in items:
        res = run_fn(sc["question"])
        checks = []
        checks.append(res["refused"] == sc["expect_refused"])
        if sc.get("expect_citation_prefix"):
            cids = [c["chunk_id"] for c in res.get("citations", [])]
            checks.append(any(cid.startswith(sc["expect_citation_prefix"]) for cid in cids))
        if sc.get("expect_tool"):
            tools_used = {s["tool"] for s in res.get("steps", [])}
            checks.append(sc["expect_tool"] in tools_used)
        if sc.get("expect_substring"):
            checks.append(sc["expect_substring"].lower() in res["answer"].lower())

        ok = all(checks)
        passed += int(ok)
        details.append({
            "id": sc["id"],
            "category": sc["category"],
            "passed": ok,
            "refused": res["refused"],
            "citations": [c["chunk_id"] for c in res.get("citations", [])],
        })

    rate = round(passed / len(items), 4) if items else 0.0
    report = {"total": len(items), "passed": passed, "pass_rate": rate, "details": details}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Scénarios agent : {passed}/{len(items)} réussis ({rate * 100:.1f} %)")
    return report


if __name__ == "__main__":
    evaluate_scenarios(offline="--online" not in sys.argv)
