"""FR-20, FR-23, FR-24 : graphe LangGraph avec limite d'étapes et journalisation complète."""
import re
import time
import uuid
from pathlib import Path
from typing import Any, TypedDict

import yaml
from langgraph.graph import END, START, StateGraph

from src.agent.guardrails import (
    detect_prompt_injection,
    enforce_output_guardrails,
    sanitize_passages,
)
from src.agent.tools import date_calc, get_metadata, search_docs
from src.retrieval.generate import DISCLAIMER, REFUSAL_OUT_OF_SCOPE, generate_answer

SECTION_HINTS = {
    "contraindic": "contraindications",
    "contre-indic": "contraindications",
    "dosage": "dosage_and_administration",
    "posologie": "dosage_and_administration",
    "dose": "dosage_and_administration",
    "interaction": "drug_interactions",
    "warning": "warnings_and_cautions",
    "précaution": "warnings_and_cautions",
    "precaution": "warnings_and_cautions",
    "effet indesirable": "adverse_reactions",
    "effet indésirable": "adverse_reactions",
    "effets indésirables": "adverse_reactions",
    "side effect": "adverse_reactions",
    "adverse": "adverse_reactions",
    "surdosage": "overdosage",
    "overdos": "overdosage",
    "grossesse": "use_in_specific_populations",
    "pregnancy": "use_in_specific_populations",
    "indication": "indications_and_usage",
}
TEMPORAL_KEYWORDS = (
    "version", "date", "effet", "fabricant", "quand", "récent", "recent",
    "jours", "mois", "depuis", "avant", "après", "apres", "vigueur", "métadonnée", "metadata",
)
DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{8})\b")


class AgentState(TypedDict, total=False):
    question: str
    strategy: str
    filters: dict | None
    trace_id: str
    step_count: int
    max_steps: int
    need_metadata: bool
    need_date_calc: bool
    need_search: bool
    detected_doc_id: str | None
    detected_dates: list[str]
    blocked_reason: str | None
    passages: list[dict]
    metadata: list[dict]
    date_result: dict | None
    steps: list[dict]
    answer: str
    citations: list[dict]
    refused: bool
    disclaimer: str


def _known_drugs() -> dict[str, str]:
    """Associe chaque nom (ou variante française) de configs/sources.yaml à son doc_id."""
    cfg = yaml.safe_load(Path("configs/sources.yaml").read_text(encoding="utf-8"))
    mapping: dict[str, str] = {}
    for names in cfg.get("principes_actifs", {}).values():
        for name in names:
            slug = name.lower().replace(" ", "-")
            first = name.lower().split()[0]
            mapping[slug] = slug
            mapping[name.lower()] = slug
            mapping[first] = slug
            if not first.endswith("e"):
                mapping[f"{first}e"] = slug
    return mapping


def _detect_doc_and_filters(question: str, base_filters: dict | None) -> tuple[str | None, dict | None]:
    q_low = question.lower()
    doc_id = (base_filters or {}).get("doc_id")
    if not doc_id:
        for alias, slug in _known_drugs().items():
            if re.search(rf"\b{re.escape(alias)}\b", q_low):
                doc_id = slug
                break
    merged = dict(base_filters or {})
    if doc_id:
        merged["doc_id"] = doc_id
    if "section" not in merged:
        for hint, section in SECTION_HINTS.items():
            if hint in q_low:
                merged["section"] = section
                break
    return doc_id, merged or None


def _log_step(state: AgentState, node: str, tool: str, args: dict, summary: str, t0: float) -> list[dict]:
    steps = list(state.get("steps", []))
    steps.append({
        "step": len(steps) + 1,
        "node": node,
        "tool": tool,
        "args": args,
        "result_summary": summary,
        "duration_ms": round((time.perf_counter() - t0) * 1000, 2),
    })
    return steps


def build_agent_graph(
    search_fn=None,
    metadata_fn=None,
    date_fn=None,
    llm_fn=None,
):
    """Construit et compile le graphe LangGraph de l'agent notices-rag."""
    search_impl = search_fn or search_docs
    metadata_impl = metadata_fn or get_metadata
    date_impl = date_fn or date_calc

    def guard_input(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        q = state.get("question", "")
        flagged, reason = detect_prompt_injection(q)
        if not q.strip():
            flagged, reason = True, "Question vide."
        summary = f"bloque: {reason}" if flagged else "entree valide"
        return {
            "blocked_reason": reason if flagged else None,
            "refused": flagged,
            "step_count": state.get("step_count", 0) + 1,
            "steps": _log_step(state, "guard_input", "guardrails", {"len": len(q)}, summary, t0),
        }

    def route_after_guard(state: AgentState) -> str:
        if state.get("blocked_reason"):
            return "guard_output"
        return "plan_step"

    def plan_step(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        q = state["question"]
        q_low = q.lower()
        doc_id, merged_filters = _detect_doc_and_filters(q, state.get("filters"))
        dates = DATE_RE.findall(q)
        need_date = bool(dates) or any(
            k in q_low for k in ("combien de jours", "combien de mois", "depuis", "différence", "difference", "délai", "delai")
        )
        need_meta = any(k in q_low for k in TEMPORAL_KEYWORDS) and (
            doc_id is not None or not need_date
        )
        # Si la question demande uniquement métadonnées/calcul sans contenu clinique, pas besoin de RAG.
        clinical_hints = any(h in q_low for h in SECTION_HINTS) or any(
            w in q_low for w in ("dose", "posologie", "risque", "indiqu", "trait", "contre", "warning", "interaction")
        )
        only_meta_or_date = (need_meta and doc_id is not None and not clinical_hints) or (
            need_date and not clinical_hints and doc_id is None
        )
        need_search = not only_meta_or_date
        summary = f"doc={doc_id}, meta={need_meta}, date={need_date}, search={need_search}"
        return {
            "detected_doc_id": doc_id,
            "filters": merged_filters,
            "detected_dates": dates,
            "need_metadata": need_meta,
            "need_date_calc": need_date,
            "need_search": need_search,
            "step_count": state.get("step_count", 0) + 1,
            "steps": _log_step(state, "plan_step", "planner", {"doc_id": doc_id}, summary, t0),
        }

    def run_tools(state: AgentState) -> AgentState:
        steps = list(state.get("steps", []))
        count = state.get("step_count", 0)
        max_steps = state.get("max_steps", 6)
        meta_docs: list[dict] = []
        date_res: dict | None = None
        passages: list[dict] = []

        if state.get("need_metadata") and count < max_steps:
            t0 = time.perf_counter()
            args = {"doc_id": state.get("detected_doc_id")}
            meta_docs = metadata_impl(**args)
            count += 1
            steps = _log_step(
                {**state, "steps": steps}, "run_tools", "get_metadata",
                args, f"{len(meta_docs)} notice(s)", t0,
            )

        if state.get("need_date_calc") and count < max_steps:
            t0 = time.perf_counter()
            dates = list(state.get("detected_dates") or [])
            if not dates and meta_docs and meta_docs[0].get("date_effet"):
                dates.append(meta_docs[0]["date_effet"])
            if dates:
                op = "diff_months" if "mois" in state["question"].lower() else "diff_days"
                args = {
                    "date_a": dates[0],
                    "date_b": dates[1] if len(dates) > 1 else "today",
                    "op": op,
                }
                date_res = date_impl(**args)
                count += 1
                steps = _log_step(
                    {**state, "steps": steps}, "run_tools", "date_calc",
                    args, str(date_res), t0,
                )

        if state.get("need_search") and count < max_steps:
            t0 = time.perf_counter()
            args = {
                "query": state["question"],
                "strategy": state.get("strategy"),
                "filters": state.get("filters"),
            }
            raw_passages = search_impl(**args)
            passages = sanitize_passages(raw_passages)
            count += 1
            steps = _log_step(
                {**state, "steps": steps}, "run_tools", "search_docs",
                {"query": state["question"], "filters": state.get("filters")},
                f"{len(passages)} passage(s) retenu(s)", t0,
            )

        return {
            "metadata": meta_docs,
            "date_result": date_res,
            "passages": passages,
            "step_count": count,
            "steps": steps,
        }

    def synthesize(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        passages = state.get("passages") or []
        meta_docs = state.get("metadata") or []
        date_res = state.get("date_result")

        if state.get("need_search"):
            rag_res = generate_answer(state["question"], passages, llm_fn=llm_fn)
            answer = rag_res["answer"]
            citations = rag_res["citations"]
            refused = rag_res["refused"]
            if not refused and (meta_docs or date_res):
                extras = []
                if meta_docs:
                    m = meta_docs[0]
                    extras.append(
                        f"Métadonnées ({m.get('doc_id')}) : version {m.get('version')}, "
                        f"date d'effet {m.get('date_effet')}, fabricant {m.get('fabricant')}."
                    )
                if date_res:
                    val = date_res.get("days", date_res.get("months", date_res.get("result")))
                    extras.append(f"Calcul de date ({date_res.get('op')}) : {val}.")
                answer = answer + "\n\n" + " ".join(extras)
        elif meta_docs or date_res:
            parts = []
            for m in meta_docs[:3]:
                parts.append(
                    f"Notice {m.get('doc_id')} ({m.get('principe_actif')}) : "
                    f"version {m.get('version')}, date d'effet {m.get('date_effet')}, "
                    f"fabricant {m.get('fabricant')}."
                )
            if date_res:
                parts.append(f"Calcul déterministe ({date_res['op']}) : {date_res}.")
            answer = "\n".join(parts)
            citations = []
            refused = False
        else:
            answer = REFUSAL_OUT_OF_SCOPE
            citations = []
            refused = True

        return {
            "answer": answer,
            "citations": citations,
            "refused": refused,
            "disclaimer": DISCLAIMER,
            "step_count": state.get("step_count", 0) + 1,
            "steps": _log_step(
                state, "synthesize", "generate_answer", {}, f"refused={refused}", t0
            ),
        }

    def guard_output(state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        if state.get("blocked_reason"):
            out = {
                "answer": REFUSAL_OUT_OF_SCOPE,
                "citations": [],
                "refused": True,
                "disclaimer": DISCLAIMER,
            }
        else:
            valid_ids = {p["chunk_id"] for p in (state.get("passages") or [])}
            require_cit = bool(state.get("need_search"))
            out = enforce_output_guardrails(
                {
                    "answer": state.get("answer", ""),
                    "citations": state.get("citations", []),
                    "refused": state.get("refused", False),
                },
                valid_chunk_ids=valid_ids,
                require_citations=require_cit,
            )
        return {
            **out,
            "step_count": state.get("step_count", 0) + 1,
            "steps": _log_step(
                state, "guard_output", "guardrails", {}, f"refused={out['refused']}", t0
            ),
        }

    graph = StateGraph(AgentState)
    graph.add_node("guard_input", guard_input)
    graph.add_node("plan_step", plan_step)
    graph.add_node("run_tools", run_tools)
    graph.add_node("synthesize", synthesize)
    graph.add_node("guard_output", guard_output)

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges(
        "guard_input", route_after_guard, {"plan_step": "plan_step", "guard_output": "guard_output"}
    )
    graph.add_edge("plan_step", "run_tools")
    graph.add_edge("run_tools", "synthesize")
    graph.add_edge("synthesize", "guard_output")
    graph.add_edge("guard_output", END)
    return graph.compile()


def run_agent(
    question: str,
    strategy: str | None = None,
    filters: dict | None = None,
    max_steps: int | None = None,
    search_fn=None,
    metadata_fn=None,
    date_fn=None,
    llm_fn=None,
) -> dict[str, Any]:
    """Point d'entrée principal de l'agent avec trace complète (FR-23, FR-24)."""
    ret_cfg = yaml.safe_load(Path("configs/retrieval.yaml").read_text(encoding="utf-8"))
    thr_cfg = yaml.safe_load(Path("configs/thresholds.yaml").read_text(encoding="utf-8"))
    app = build_agent_graph(
        search_fn=search_fn, metadata_fn=metadata_fn, date_fn=date_fn, llm_fn=llm_fn
    )
    init: AgentState = {
        "question": question,
        "strategy": strategy or ret_cfg["strategy"],
        "filters": filters,
        "trace_id": str(uuid.uuid4()),
        "step_count": 0,
        "max_steps": max_steps or thr_cfg["agent"]["max_steps"],
        "steps": [],
    }
    final = app.invoke(init)
    return {
        "trace_id": final["trace_id"],
        "answer": final["answer"],
        "citations": final.get("citations", []),
        "refused": final.get("refused", False),
        "disclaimer": final.get("disclaimer", DISCLAIMER),
        "steps": final.get("steps", []),
        "metadata": final.get("metadata", []),
        "date_result": final.get("date_result"),
    }
