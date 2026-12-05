# Architecture — notices-rag

## Vue d'ensemble

```mermaid
flowchart LR
  S[openFDA Drug Labels] --> ING[Ingestion FR-01..FR-08]
  ING --> Q[(Qdrant : vecteurs)]
  ING --> B[(BM25 : index lexical)]
  ING --> M[(MongoDB : métadonnées)]
  U[Utilisateur] --> UI[Streamlit FR-34]
  UI --> API[FastAPI FR-30..FR-33]
  API --> AG[Agent LangGraph FR-20..FR-25]
  AG --> RET[Hybride RRF + Reranker FR-10..FR-14]
  RET --> Q
  RET --> B
  AG --> M
  AG --> DC[date_calc déterministe]
  API --> FB[(MongoDB : feedback anonyme)]
  API --> PR[Prometheus / Grafana FR-42..43]
  AF[Airflow DAGs FR-41, FR-44] --> EV[Évaluation & Eval Gate]
  EV --> MLF[MLflow Registry]
```

## Décisions principales

1. **Double indexation hybride (FR-10)** : `intfloat/multilingual-e5-base` dans Qdrant + index lexical `BM25Okapi`, fusionnés par Reciprocal Rank Fusion (`k = 60`), puis réordonnés par `BAAI/bge-reranker-v2-m3` (FR-11).
2. **Traçabilité et citations vérifiées (FR-13, FR-14)** : chaque passage porte un `chunk_id` déterministe (`<doc_id>#<section>#<nn>`). Toute citation absente du contexte est écartée et l'absence de preuve entraîne un refus explicite.
3. **Agent contrôlé (FR-20..FR-25)** : graphe LangGraph explicite (`guard_input → plan_step → run_tools → synthesize → guard_output`), limite d'étapes `max_steps`, requêtes MongoDB paramétrées en lecture seule, calculs de dates déterministes.
4. **Boucle MLOps (FR-40..FR-44)** : jeu d'évaluation en or (`data/eval/golden_set.json`) sans fuite `train/dev` ↔ `test`, 30 scénarios agent, détection de dérive (`src/monitoring/drift.py`), et promotion conditionnelle via *eval gate* (`airflow/dags/retrain_promote.py`).
