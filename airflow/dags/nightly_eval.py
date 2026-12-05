"""DAG Airflow d'évaluation nocturne et d'export des métriques (FR-41, §11.1)."""
from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
except ImportError:
    DAG = None
    PythonOperator = None


def run_nightly_eval() -> None:
    from src.api.app import EVAL_SCORE_GAUGE
    from src.evaluation.eval_rag import main as eval_rag_main
    from src.evaluation.eval_scenarios import evaluate_scenarios

    rag_results = eval_rag_main(split="test", offline=True)
    best = max(rag_results, key=lambda r: r["recall_at_5"])
    for k in ("recall_at_5", "mrr", "faithfulness", "valid_citations_rate", "refusal_precision"):
        EVAL_SCORE_GAUGE.labels(metric=k).set(best[k])
    sc_report = evaluate_scenarios()
    EVAL_SCORE_GAUGE.labels(metric="agent_pass_rate").set(sc_report["pass_rate"])


if DAG is not None:
    with DAG(
        dag_id="nightly_eval",
        start_date=datetime(2026, 10, 12),
        schedule="0 2 * * *",
        catchup=False,
        default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
        tags=["notices-rag", "evaluation"],
    ) as dag:
        PythonOperator(
            task_id="nightly_eval_suite",
            python_callable=run_nightly_eval,
        )
