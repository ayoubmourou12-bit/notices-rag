"""DAG Airflow d'ingestion et de réindexation incrémentale (FR-08, §11.1)."""
from datetime import datetime, timedelta

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
except ImportError:  # permet l'import hors environnement Airflow (ex. pytest)
    DAG = None
    PythonOperator = None


def run_incremental_ingestion() -> None:
    from src.ingestion.pipeline import main as pipeline_main

    pipeline_main(strategy="section", with_download=True)


if DAG is not None:
    with DAG(
        dag_id="ingest_index",
        start_date=datetime(2026, 10, 12),
        schedule="@daily",
        catchup=False,
        default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
        tags=["notices-rag", "ingestion"],
    ) as dag:
        PythonOperator(
            task_id="incremental_ingest_and_index",
            python_callable=run_incremental_ingestion,
        )
