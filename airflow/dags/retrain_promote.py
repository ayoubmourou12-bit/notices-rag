"""FR-44 / §11.2-11.3 : réentraînement et promotion conditionnelle (eval gate)."""
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from src.evaluation.eval_rag import check_eval_gate

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
except ImportError:
    DAG = None
    PythonOperator = None


def should_trigger_retrain(
    changed_docs: int,
    prod_score: float,
    current_score: float,
    feedback_ratings: list[int],
    cfg_path: str = "configs/thresholds.yaml",
) -> tuple[bool, list[str]]:
    """Évalue les 3 déclencheurs (§11.2) : documents modifiés, baisse > 3 pts, feedback négatif."""
    thr = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))["retrain_triggers"]
    reasons = []
    if changed_docs > 0:
        reasons.append(f"{changed_docs} document(s) nouveau(x) ou modifié(s)")
    if prod_score - current_score > thr["score_drop_threshold"]:
        reasons.append(f"baisse de score ({current_score:.3f} vs {prod_score:.3f})")
    if len(feedback_ratings) >= thr["min_feedback_samples"]:
        neg_rate = sum(1 for r in feedback_ratings if r < 0) / len(feedback_ratings)
        if neg_rate > thr["max_negative_feedback_rate"]:
            reasons.append(f"taux de feedback négatif {neg_rate:.2%} > {thr['max_negative_feedback_rate']:.0%}")
    return len(reasons) > 0, reasons


def promote_if_passed(
    candidate_metrics: dict,
    prod_metrics: dict | None,
    agent_pass_rate: float,
    model_name: str = "notices-rag-qlora",
    candidate_version: str = "1",
    registry_client=None,
) -> dict:
    """Eval gate (§11.3) : promeut en 'production' ou conserve en 'staging' avec alerte."""
    thr = yaml.safe_load(Path("configs/thresholds.yaml").read_text(encoding="utf-8"))["eval_gate"]
    ok, reasons = check_eval_gate(candidate_metrics, prod_metrics)
    if agent_pass_rate < thr["min_agent_pass_rate"]:
        ok = False
        reasons.append(f"agent_pass_rate {agent_pass_rate:.3f} < {thr['min_agent_pass_rate']}")

    alias = "production" if ok else "staging"
    if registry_client is not None:
        registry_client.set_registered_model_alias(model_name, alias, candidate_version)
    else:
        try:
            from mlflow.tracking import MlflowClient

            MlflowClient().set_registered_model_alias(model_name, alias, candidate_version)
        except Exception:
            pass

    if not ok:
        print(f"[ALERTE EVAL GATE] Candidat bloqué en staging : {reasons}")
    else:
        print(f"[PROMOTION] {model_name} v{candidate_version} promu -> {alias}")
    return {"promoted": ok, "alias": alias, "reasons": reasons}


def run_retrain_pipeline() -> dict:
    from src.evaluation.eval_rag import main as eval_rag_main
    from src.evaluation.eval_scenarios import evaluate_scenarios
    from src.finetuning.build_dataset import build_examples

    build_examples()
    rag_results = eval_rag_main(split="test", offline=True)
    candidate = next(r for r in rag_results if r["config"] == "section_hybrid_rerank")
    sc = evaluate_scenarios()
    return promote_if_passed(candidate, prod_metrics=None, agent_pass_rate=sc["pass_rate"])


if DAG is not None:
    with DAG(
        dag_id="retrain_promote",
        start_date=datetime(2026, 10, 12),
        schedule=None,
        catchup=False,
        default_args={"retries": 0, "retry_delay": timedelta(minutes=5)},
        tags=["notices-rag", "mlops"],
    ) as dag:
        PythonOperator(
            task_id="retrain_and_eval_gate",
            python_callable=run_retrain_pipeline,
        )
