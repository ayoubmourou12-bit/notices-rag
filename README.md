# notices-rag

**Plateforme RAG, Agent IA LangGraph et boucle MLOps sur les notices de médicaments openFDA.**

`notices-rag` ingère, structure et indexe les notices officielles de 18 principes actifs issus d'openFDA (diabète, hypertension, dyslipidémie, anticoagulation) afin de fournir des réponses **strictement sourcées par `chunk_id`**, protégées par des garde-fous, et surveillées de bout en bout via évaluation continue et *eval gate*.

> ⚠️ **Avertissement** : cet outil fournit une information documentaire fondée sur des notices publiques openFDA. Il ne constitue en aucun cas un avis médical ni pharmaceutique.
>
> **Limite linguistique** : les notices sources openFDA sont rédigées en anglais ; le système accepte des questions en français et en anglais (recherche sémantique multilingue avec `multilingual-e5-base`), tandis que le mode de repli lexical seul (BM25 hors-ligne) privilégie les termes anglais.

---

## Sommaire

- [Architecture générale](#architecture-générale)
- [Fonctionnalités implémentées](#fonctionnalités-implémentées)
- [Résultats mesurés](#résultats-mesurés)
- [Démarrage rapide](#démarrage-rapide)
- [Lancement complet avec tous les documents](#lancement-complet-avec-tous-les-documents)
- [Structure du dépôt](#structure-du-dépôt)
- [Documentation détaillée](#documentation-détaillée)

---

## Architecture générale

```mermaid
flowchart LR
  S[API openFDA<br/>18 notices] --> ING[Ingestion & Chunking<br/>fixed / section / hierarchical]
  ING --> Q[(Qdrant<br/>multilingual-e5-base)]
  ING --> B[(BM25<br/>Rank-BM25)]
  ING --> M[(MongoDB<br/>Métadonnées + historique)]
  U[Utilisateur] --> UI[Streamlit UI]
  UI --> API[API FastAPI<br/>/ask /feedback /metrics]
  API --> AG[Agent LangGraph<br/>search_docs · get_metadata · date_calc]
  AG --> RET[Hybride RRF + Reranker<br/>bge-reranker-v2-m3 + Citations]
  RET --> Q
  RET --> B
  AG --> M
  API --> MON[Prometheus / Grafana / Drift]
  AF[Airflow DAGs] --> EV[Évaluation & Eval Gate]
  EV --> MLF[MLflow Registry]
```

Pour l'explication complète de chaque module, les flux internes et le guide pas à pas, consultez **[docs/architecture_detaillee.md](docs/architecture_detaillee.md)** (et le schéma synthétique [docs/architecture.md](docs/architecture.md)).

---

## Fonctionnalités implémentées

| Domaine | Exigences | Implémentation |
|---|---|---|
| **Ingestion & Indexation** | `FR-01` → `FR-08` | Téléchargement openFDA + SHA-256 ([download.py](src/ingestion/download.py)), nettoyage et dédoublonnage ([extract.py](src/ingestion/extract.py)), 3 stratégies de découpage ([chunk.py](src/ingestion/chunk.py) : 589 `fixed`, 591 `section`, 730 `hierarchical`), Qdrant ([index.py](src/ingestion/index.py)), BM25 ([bm25.py](src/ingestion/bm25.py)), MongoDB ([store_metadata.py](src/ingestion/store_metadata.py)) et pipeline incrémental ([pipeline.py](src/ingestion/pipeline.py)). |
| **RAG & Citations** | `FR-10` → `FR-14` | Recherche hybride avec fusion RRF ([hybrid.py](src/retrieval/hybrid.py)), reranking cross-encoder ([reranker.py](src/retrieval/reranker.py)), génération contrainte avec validation 100 % des `[chunk_id]` et refus explicite sous seuil ([generate.py](src/retrieval/generate.py)). |
| **Agent & Garde-fous** | `FR-20` → `FR-25` | Graphe LangGraph ([graph.py](src/agent/graph.py)) avec limite d'étapes `max_steps=6`, trace structurée, requêtes MongoDB paramétrées en lecture seule ([tools.py](src/agent/tools.py)), calcul déterministe `date_calc` et protection anti-injection/exfiltration ([guardrails.py](src/agent/guardrails.py)). |
| **API & Interface** | `FR-30` → `FR-34` | FastAPI ([app.py](src/api/app.py)) : `/ask`, `/feedback` anonyme, `/health`, `/metrics` (Prometheus), `/admin/reindex` protégé par `X-API-Key`, limitation de débit ; interface Streamlit ([src/ui/app.py](src/ui/app.py)). |
| **Évaluation & MLOps** | `FR-40` → `FR-44` | Jeu en or ([golden_set.json](data/eval/golden_set.json)), 30 scénarios agent ([agent_scenarios.json](data/eval/agent_scenarios.json)), fine-tuning QLoRA sans fuite ([src/finetuning/](src/finetuning/build_dataset.py)), détection de dérive ([drift.py](src/monitoring/drift.py)), DAGs Airflow ([retrain_promote.py](airflow/dags/retrain_promote.py)), Docker Compose, DVC et CI GitHub Actions. |

---

## Résultats mesurés

Vérifications exécutées sur le dépôt en mode hors-ligne (sans services Qdrant/MongoDB ni clé LLM externe) :

- **Qualité & tests** : `ruff check src tests airflow` sans erreur ; **`47/47` tests `pytest` réussis**.
- **Évaluation RAG de fumée** (`python -m src.evaluation.eval_rag --smoke`, 20 questions du split `test`, mode BM25 + génération extractive, voir [data/eval/report.md](data/eval/report.md)) :

| Configuration | Recall@5 | MRR | Faithfulness | Citations valides | Précision refus | Sur-refus |
|---|---:|---:|---:|---:|---:|---:|
| `fixed_bm25` | 0.147 | 1.000 | 0.962 | 1.000 | 1.000 | 0.000 |
| `section_bm25` | 1.000 | 0.743 | 0.960 | 1.000 | 1.000 | 0.000 |
| `hierarchical_hybrid_rerank` *(repli BM25)* | 0.742 | 0.812 | 0.955 | 1.000 | 1.000 | 0.000 |

- **Scénarios automatisés de l'agent** (`python -m src.evaluation.eval_scenarios`, mode hors-ligne, voir [data/eval/agent_report.json](data/eval/agent_report.json)) : **`29/30` scénarios réussis (`96.7 %`)**.

---

## Démarrage rapide

### 1. Environnement local (tests et évaluation hors-ligne)

```bash
# Cloner / ouvrir le projet puis activer l'environnement virtuel
pip install -r requirements.txt
cp .env.example .env

# Lancer le linter et la suite de tests
python -m ruff check src tests airflow
python -m pytest -v

# Lancer l'évaluation de fumée et les 30 scénarios de l'agent
python -m src.evaluation.eval_rag --smoke
python -m src.evaluation.eval_scenarios
```

### 2. Pile complète avec Docker Compose

```bash
docker compose up -d --build
```

Points d'accès :
- **API FastAPI** : `http://localhost:8000` (`/docs`, `/health`, `/metrics`)
- **Interface Streamlit** : `http://localhost:8501`
- **MLflow** : `http://localhost:5000`
- **Prometheus / Grafana** : `http://localhost:9090` / `http://localhost:3000`
- **Qdrant / MongoDB** : `localhost:6333` / `localhost:27018`

---

## Lancement complet avec tous les documents

Une fois Qdrant et MongoDB démarrés (`docker compose up -d qdrant mongodb`), vous pouvez reconstruire et indexer l'ensemble des 18 notices de bout en bout :

```bash
# Extraction, découpage (3 stratégies), BM25, Qdrant et métadonnées MongoDB
python -m src.ingestion.extract
python -m src.ingestion.chunk fixed
python -m src.ingestion.chunk section
python -m src.ingestion.chunk hierarchical
python -m src.ingestion.bm25 build section
python -m src.ingestion.index section
python -m src.ingestion.store_metadata

# Ou via la boucle incrémentale :
python -m src.ingestion.pipeline

# Lancer l'API et l'interface web localement (installer streamlit si nécessaire)
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
python -m streamlit run src/ui/app.py

# Lancer l'évaluation complète en ligne (Qdrant + Reranker + LLM)
python -m src.evaluation.eval_rag --online
python -m src.evaluation.eval_scenarios --online
```

---

## Structure du dépôt

```text
notices-rag/
├── configs/                # Paramètres YAML (sources, chunking, embedding, mongo, retrieval, llm, thresholds)
├── data/                   # Notices brutes/traitées, chunks JSONL, index BM25, jeux d'évaluation
├── src/
│   ├── ingestion/          # FR-01..08 : téléchargement, extraction, chunking, Qdrant, BM25, MongoDB
│   ├── retrieval/          # FR-10..14 : recherche hybride RRF, reranker, génération citée et refus
│   ├── agent/              # FR-20..25 : graphe LangGraph, outils (RO, dates), garde-fous
│   ├── api/                # FR-30..33 : API FastAPI, métriques Prometheus, rate limit, auth admin
│   ├── ui/                 # FR-34 : interface utilisateur Streamlit
│   ├── evaluation/         # FR-40 : métriques, évaluation RAG et 30 scénarios agent
│   ├── finetuning/         # Jeu d'entraînement sans fuite, QLoRA, comparaison à 3 bras
│   └── monitoring/         # FR-42 : détection de dérive (Evidently / KS)
├── airflow/dags/           # DAGs : ingest_index, nightly_eval, retrain_promote (eval gate)
├── monitoring/             # Configuration Prometheus et tableau de bord Grafana
├── tests/                  # 47 tests unitaires et d'intégration
└── docs/                   # Schémas et documentation technique détaillée
```

---

## Documentation détaillée

- **[docs/architecture_detaillee.md](docs/architecture_detaillee.md)** : architecture approfondie, fonctionnement interne de chaque module, diagrammes Mermaid, commandes complètes sur les 18 notices, exemples `curl` et limites connues.
- **[docs/architecture.md](docs/architecture.md)** : synthèse architecturale.
- **[cahier_charge.md](cahier_charge.md)** : spécification initiale des exigences.
