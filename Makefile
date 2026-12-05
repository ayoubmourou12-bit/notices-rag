PYTHON ?= python

.PHONY: test lint eval eval-smoke scenarios api ui ingest

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check src tests

eval:
	$(PYTHON) -m src.evaluation.eval_rag

eval-smoke:
	$(PYTHON) -m src.evaluation.eval_rag --smoke

scenarios:
	$(PYTHON) -m src.evaluation.eval_scenarios

api:
	$(PYTHON) -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

ui:
	$(PYTHON) -m streamlit run src/ui/app.py

ingest:
	$(PYTHON) -m src.ingestion.pipeline
