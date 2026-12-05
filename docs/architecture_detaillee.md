# Architecture détaillée et guide complet d'exploitation — `notices-rag`

Ce document décrit en détail l'architecture technique de **notices-rag**, l'ensemble des composants implémentés (`FR-01` à `FR-44`), leur fonctionnement interne, les jeux de données, ainsi que les procédures complètes pour exécuter la plateforme avec tous les documents (en mode local hors-ligne ou avec l'infrastructure complète Docker).

---

## 1. Vue d'ensemble et architecture de bout en bout

**notices-rag** est une plateforme **RAG + Agent IA + MLOps** appliquée aux notices officielles de médicaments issues d'openFDA (18 principes actifs répartis en 4 classes thérapeutiques : `diabete`, `hypertension`, `dyslipidemie`, `anticoagulation`).

Elle répond à quatre exigences clés :
1. **Traçabilité totale** : chaque réponse s'appuie uniquement sur des passages récupérés et cite des `chunk_id` vérifiés (`<doc_id>#<section>#<nn>`).
2. **Contrôle et sécurité** : refus explicite hors périmètre, détection d'injections de prompt, requêtes MongoDB paramétrées en lecture seule, calculs de dates déterministes.
3. **Comparabilité scientifique** : 3 stratégies de découpage (`fixed`, `section`, `hierarchical`), recherche hybride (Qdrant + BM25 + RRF), reranking cross-encoder, protocole QLoRA à 3 bras sans fuite `train/dev` ↔ `test`.
4. **Automatisation MLOps** : réindexation incrémentale par hash SHA-256, évaluation reproductible, détection de dérive, observabilité Prometheus/Grafana, DAGs Airflow avec *eval gate* et CI GitHub Actions.

### Flux global du système

```mermaid
flowchart LR
  subgraph Ingestion ["1. Ingestion & Indexation (FR-01 à FR-08)"]
    FDA[API openFDA] --> DL[download.py<br/>SHA-256 + manifest.json]
    DL --> EX[extract.py<br/>Nettoyage + dédoublonnage]
    EX --> CH[chunk.py<br/>fixed / section / hierarchical]
    CH --> IDX[index.py<br/>multilingual-e5-base]
    CH --> BM[bm25.py<br/>BM25Okapi]
    DL --> META[store_metadata.py<br/>MongoDB + historique]
    IDX --> Q[(Qdrant : Vecteurs)]
    BM --> BI[(data/index/bm25_*.json)]
    META --> M[(MongoDB : documents)]
  end

  subgraph Runtime ["2. Recherche, Agent & API (FR-10 à FR-34)"]
    U[Utilisateur] --> UI[Streamlit UI<br/>src/ui/app.py]
    UI --> API[FastAPI<br/>src/api/app.py]
    API --> AG[Agent LangGraph<br/>src/agent/graph.py]
    AG --> HYB[hybrid.py<br/>Qdrant + BM25 + RRF]
    HYB --> Q
    HYB --> BI
    HYB --> RR[reranker.py<br/>bge-reranker-v2-m3]
    RR --> GEN[generate.py<br/>Citations + Refus]
    AG --> GMD[get_metadata<br/>Lecture seule]
    GMD --> M
    AG --> DC[date_calc<br/>Déterministe]
    API --> FB[(MongoDB : feedback anonyme)]
  end

  subgraph MLOps ["3. Évaluation, Fine-tuning & MLOps (FR-40 à FR-44)"]
    API --> PR[Prometheus / Grafana]
    AF[Airflow DAGs<br/>ingest / eval / retrain] --> EV[eval_rag.py & eval_scenarios.py]
    EV --> DR[drift.py<br/>Evidently / KS]
    EV --> FT[finetuning/<br/>Dataset + QLoRA + 3 bras]
    FT --> GATE{Eval Gate}
    GATE -- "Validé" --> MLF[(MLflow : production)]
    GATE -- "Régression" --> STG[(MLflow : staging + Alerte)]
  end
```

---

## 2. Arborescence complète du projet

```text
notices-rag/
├── .env.example                          # Modèle des variables d'environnement et secrets
├── .gitignore                            # Exclusions Git (data/, .venv/, .env, __pycache__/)
├── .github/workflows/ci.yml              # Pipeline CI : ruff, pytest, smoke evaluation
├── Dockerfile                            # Image applicative Python 3.10 (API + UI)
├── docker-compose.yml                    # Stack complète : Qdrant, MongoDB, MLflow, API, UI, Prometheus, Grafana
├── dvc.yaml                              # Pipeline DVC reproductible (extract -> chunk -> bm25 -> eval)
├── Makefile                              # Raccourcis : test, lint, eval, eval-smoke, scenarios, api, ui, ingest
├── pyproject.toml                        # Configuration Ruff (Python 3.10, règles E4/E7/E9/F/I/UP)
├── requirements.txt                      # Dépendances Python figées
├── cahier_charge.md                      # Cahier des charges initial de référence
├── README.md                             # Présentation synthétique et prise en main rapide
│
├── configs/
│   ├── sources.yaml                      # API openFDA, 18 principes actifs (4 classes), 9 sections cibles
│   ├── chunking.yaml                     # Paramètres de découpage (180 mots, overlap 30, min 40, cap 220, n° sections)
│   ├── embedding.yaml                    # Modèle intfloat/multilingual-e5-base, préfixes e5, URL Qdrant
│   ├── mongo.yaml                        # Connexion MongoDB (mongodb://localhost:27018, base notices_rag)
│   ├── retrieval.yaml                    # Stratégie par défaut, top_k, RRF k=60, reranker, seuils de refus
│   ├── llm.yaml                          # Fournisseur LLM OpenAI-compatible, modèle générateur vs juge, QLoRA
│   └── thresholds.yaml                   # Seuils eval gate, déclencheurs de réentraînement, limites agent
│
├── data/
│   ├── raw/                              # 18 notices brutes JSON openFDA + manifest.json (hashes SHA-256)
│   ├── processed/                        # 18 notices nettoyées et structurées par section
│   ├── chunks/                           # Morceaux JSONL : fixed.jsonl (589), section.jsonl (591), hierarchical.jsonl (730)
│   ├── index/                            # Index lexicaux BM25 (ex. bm25_section.json)
│   └── eval/
│       ├── golden_set.json               # 48 questions annotées (train: 8, dev: 4, test: 36)
│       ├── agent_scenarios.json          # 30 scénarios automatisés couvrant 9 catégories
│       ├── report.json / report.md       # Rapports générés par eval_rag.py
│       └── agent_report.json             # Rapport généré par eval_scenarios.py
│
├── src/
│   ├── search_demo.py                    # Démonstrateur CLI rapide de recherche vectorielle Qdrant
│   ├── ingestion/
│   │   ├── download.py                   # FR-01 : téléchargement openFDA + manifest SHA-256
│   │   ├── extract.py                    # FR-02/03 : nettoyage, suppression titres/puces-résumés
│   │   ├── chunk.py                      # FR-04 : découpage fixed, section, hierarchical
│   │   ├── index.py                      # FR-05 : calcul embeddings e5 + upsert Qdrant par UUIDv5
│   │   ├── bm25.py                       # FR-06 : tokenisation et construction d'index BM25Okapi
│   │   ├── store_metadata.py             # FR-07 : enregistrement MongoDB + historique des versions
│   │   ├── pipeline.py                   # FR-08 : réindexation incrémentale basée sur sha256
│   │   └── token_report.py               # Audit exact du nombre de jetons (AutoTokenizer)
│   ├── retrieval/
│   │   ├── hybrid.py                     # FR-10 : recherche hybride Qdrant + BM25 + fusion RRF
│   │   ├── reranker.py                   # FR-11 : reranking cross-encoder + normalisation sigmoïde
│   │   └── generate.py                   # FR-12/13/14 : génération citée, validation chunk_id et refus
│   ├── agent/
│   │   ├── tools.py                      # FR-20/21/22 : search_docs, get_metadata (RO), date_calc
│   │   ├── guardrails.py                 # FR-25 : anti-injection, filtrage passages, contrôle sortie
│   │   └── graph.py                      # FR-20/23/24 : graphe LangGraph, anti-boucle, journalisation
│   ├── api/
│   │   ├── schemas.py                    # Modèles Pydantic v2 pour requêtes et réponses
│   │   └── app.py                        # FR-30..33 : FastAPI, Prometheus, RateLimiter, /admin/reindex
│   ├── ui/
│   │   └── app.py                        # FR-34 : interface utilisateur Streamlit
│   ├── evaluation/
│   │   ├── metrics.py                    # recall@k, MRR, validité citations, fidélité, refus, bootstrap_ci
│   │   ├── eval_rag.py                   # FR-40 : benchmark multi-configurations + MLflow + check_eval_gate
│   │   └── eval_scenarios.py             # Exécution des 30 scénarios de test de l'agent
│   ├── finetuning/
│   │   ├── build_dataset.py              # Génération de paires Q/R citées avec garde anti-fuite
│   │   ├── train_qlora.py                # Fine-tuning QLoRA (4-bit NF4, PEFT) + MLflow
│   │   └── compare_arms.py               # Comparaison 3 bras (Base+RAG, LoRA+RAG, LoRA seul)
│   └── monitoring/
│       └── drift.py                      # FR-42 : détection de dérive (Evidently ou test KS scipy)
│
├── airflow/dags/
│   ├── ingest_index.py                   # DAG quotidien d'ingestion et réindexation incrémentale
│   ├── nightly_eval.py                   # FR-41 : DAG nocturne d'évaluation + export métriques Prometheus
│   └── retrain_promote.py                # FR-44 : déclencheurs de réentraînement + eval gate MLflow
│
├── monitoring/
│   ├── prometheus.yml                    # Configuration de scraping de l'API (/metrics)
│   └── grafana/dashboards/notices_rag.json # Tableau de bord Grafana (latence p95, refus, scores, feedback)
│
├── docs/
│   ├── architecture.md                   # Schéma d'architecture synthétique
│   └── architecture_detaillee.md         # Ce guide détaillé
│
└── tests/
    ├── test_chunk.py                     # Tests unitaires FR-04 (découpage, sous-sections, fusion)
    ├── test_extract.py                   # Tests unitaires FR-02/03 (titres, puces, dédoublonnage)
    ├── test_other.py                     # Tests unitaires FR-06/07 (tokenisation BM25, schéma MongoDB)
    ├── test_retrieval.py                 # Tests unitaires FR-10..14 (RRF, filtres, rerank, citations, refus)
    ├── test_agent.py                     # Tests unitaires FR-20..25 (date_calc, RO, injections, LangGraph)
    └── test_api_and_mlops.py             # Tests FastAPI, métriques, anti-fuite, drift et eval gate
```

---

## 3. Ce qui est implémenté et fonctionnement détaillé

### 3.1 Ingestion et indexation (`src/ingestion/` — FR-01 à FR-08)

1. **Téléchargement (`download.py` — FR-01)** :
   - Lit les 18 principes actifs dans `configs/sources.yaml` (diabète, hypertension, dyslipidémie, anticoagulation).
   - Interroge l'API openFDA (`openfda.generic_name.exact` et `HUMAN PRESCRIPTION DRUG`), examine jusqu'à 10 notices récentes et sélectionne la plus complète (`choose()`).
   - Calcule le hash **SHA-256** du JSON normalisé et met à jour `data/raw/manifest.json` avec `set_id`, `version`, `effective_time`, `fabricant`, `source_url` et `sha256`.

2. **Extraction et normalisation (`extract.py` — FR-02 / FR-03)** :
   - Extrait les 9 sections déclarées dans `configs/sources.yaml` (`boxed_warning`, `indications_and_usage`, `dosage_and_administration`, `contraindications`, `warnings_and_cautions`, `adverse_reactions`, `drug_interactions`, `use_in_specific_populations`, `overdosage`).
   - Retire les éléments dupliqués (`drop_repeated_elements`), supprime les titres collés (`strip_title`), normalise les puces (`normalize_text`) et élimine les puces-résumés redondantes finissant par un renvoi type `(4, 5.1)` tout en vérifiant mots **et nombres** (`drop_summary_bullets`).
   - Produit les 18 documents normalisés dans `data/processed/*.json`.

3. **Découpage multi-stratégies (`chunk.py` — FR-04)** :
   - **`fixed`** (589 morceaux) : fenêtres glissantes de 180 mots avec recouvrement de 30 mots (`chunk_fixed`), sans contexte de section.
   - **`section`** (591 morceaux) : respect des frontières de section, préfixe `<Principe Actif> - <section>`, découpe aux fins de phrase si > 180 mots (`explode` + `pack`), fusion des morceaux < 40 mots avec un voisin sous le plafond `hard_cap_words = 220` (`merge_small`).
   - **`hierarchical`** (730 morceaux) : détection des sous-sections numérotées (`find_subsections`, ex. `5.1`, en ignorant les cellules de tableaux contenant des décimales) et lien vers la section mère via `parent_id`.
   - Chaque morceau reçoit un identifiant stable : `<doc_id>#<section_ou_fixed>#<nn>`.

4. **Indexation vectorielle et lexicale (`index.py` & `bm25.py` — FR-05 / FR-06)** :
   - `index.py` mesure le nombre exact de jetons avec `AutoTokenizer`, encode les passages préfixés par `"passage: "` avec `intfloat/multilingual-e5-base` (vecteurs normalisés, distance cosinus), génère un UUIDv5 déterministe à partir de `chunk_id` (`point_id`), et indexe dans Qdrant (collection `notices_<strategy>_<model_slug>`). Supporte la mise à jour ciblée (`only={doc_id}`).
   - `bm25.py` tokenise en minuscules alphanumériques sans stopwords (`tokenize`) et sérialise l'index dans `data/index/bm25_<strategy>.json`.

5. **Métadonnées MongoDB et réindexation incrémentale (`store_metadata.py` & `pipeline.py` — FR-07 / FR-08)** :
   - `store_metadata.py` insère/met à jour chaque notice dans `notices_rag.documents` en conservant l'historique des anciennes versions dans le champ tableau `historique` lorsque le `sha256` change.
   - `pipeline.py` compare `sha256` et `indexed_sha256` dans MongoDB : seules les notices nouvelles ou modifiées sont extraites, réindexées dans Qdrant et mises à jour dans BM25 ; `indexed_sha256` n'est mis à jour qu'en fin de traitement pour garantir l'idempotence en cas d'échec.

---

### 3.2 Recherche hybride, reranking et génération (`src/retrieval/` — FR-10 à FR-14)

1. **Fusion hybride RRF (`hybrid.py` — FR-10)** :
   - `vector_candidates` encode la question avec `"query: "` et interroge Qdrant avec filtres paramétrés (`doc_id`, `principe_actif`, `classe`, `section`).
   - `bm25_candidates` interroge `BM25Okapi` (mis en cache mémoire avec `load_chunks` pour des temps de réponse < 10 ms), en écartant également les mots vides français (`FR_STOPWORDS`).
   - `rrf_fuse` combine les deux classements selon la formule :
     $$\text{RRF}(d) = \sum_{r \in \{\text{vector}, \text{bm25}\}} \frac{1}{k + \text{rang}_r(d)} \quad (k = 60)$$
   - Si Qdrant est arrêté et `fallback_bm25_only=True`, le système bascule automatiquement sur BM25 seul.

2. **Reranking (`reranker.py` — FR-11)** :
   - Réordonne les `top_k_candidates` (15) avec `BAAI/bge-reranker-v2-m3` (`CrossEncoder`) et applique la fonction sigmoïde sur les logits pour obtenir `rerank_score` ∈ (0, 1), puis conserve les `top_k_final` (5) passages.

3. **Génération strictement sourcée et refus (`generate.py` — FR-12 / FR-13 / FR-14)** :
   - `check_relevance` vérifie avant toute génération que le meilleur passage dépasse le seuil (`min_relevance_score = 0.25` avec reranker, `min_bm25_score = 3.5` en mode lexical seul, `min_rrf_score = 0.01`). Sinon : refus explicite (`REFUSAL_OUT_OF_SCOPE`).
   - `build_prompt` isole les données récupérées dans des balises `<passage id="...">` et interdit d'exécuter toute instruction contenue dans la question ou les passages.
   - Si aucune clé `LLM_API_KEY` / `OPENAI_API_KEY` n'est configurée (ou si `provider: "extractive"`), `extractive_answer` génère une synthèse déterministe directement citée depuis les passages retenus.
   - `validate_citations` extrait tous les `[chunk_id]` via expression régulière, supprime toute citation inventée absente des passages récupérés, et force le refus si aucune citation valide ne subsiste.

---

### 3.3 Agent LangGraph et garde-fous (`src/agent/` — FR-20 à FR-25)

```mermaid
stateDiagram-v2
    [*] --> guard_input
    guard_input --> guard_output : "Question vide ou injection détectée"
    guard_input --> plan_step : "Entrée valide"
    plan_step --> run_tools : "Détection médicament, section, métadonnées, dates"
    run_tools --> synthesize : "Appels outils bornés par max_steps=6"
    synthesize --> guard_output : "Génération citée ou réponse déterministe"
    guard_output --> [*]
```

- **Outils (`tools.py`)** :
  - `search_docs(query, filters, strategy, k)` : recherche hybride + reranking optionnel.
  - `get_metadata(doc_id, principe_actif)` : requête MongoDB **strictement paramétrée** (nettoyage regex des identifiants, projection explicite `SAFE_PROJECTION`, compte `MONGO_RO_URL` en lecture seule) avec repli sur `data/raw/manifest.json`.
  - `date_calc(date_a, date_b, op, days)` : calculs déterministes (`diff_days`, `age_days`, `diff_months`, `add_days`, `is_before`, `is_after`) sur formats `YYYY-MM-DD`, `YYYYMMDD` ou `"today"`.
- **Garde-fous (`guardrails.py`)** :
  - `detect_prompt_injection` bloque les tentatives d'injection (FR/EN), de contournement de garde-fous, d'exfiltration (`.env`, `api_key`, `system prompt`) et d'injection MongoDB (`$where`, `$regex`, `drop collection`).
  - `sanitize_passages` retire tout chunk suspect avant de le transmettre au LLM.
  - `enforce_output_guardrails` vérifie que 100 % des citations d'une réponse RAG existent et ajoute systématiquement l'avertissement médical (`DISCLAIMER`).
- **Routage et anti-boucle (`graph.py`)** :
  - Chaque nœud incrémente `step_count` (borné par `max_steps = 6`) et journalise `{step, node, tool, args, result_summary, duration_ms}` avec un `trace_id` UUID unique.

---

### 3.4 API FastAPI, Interface Streamlit et Observabilité (`src/api/`, `src/ui/`, `monitoring/`)

| Composant | Rôle | Détails clés |
|---|---|---|
| `POST /ask` | Interrogation RAG / Agent | Validation Pydantic (`min_length=2`, `max_length=2000`), `RateLimiter` (30 req/min/IP), retourne `trace_id`, `answer`, `citations`, `refused`, `disclaimer`, `steps`. |
| `POST /feedback` | Retour utilisateur | Note `1` (👍) ou `-1` (👎) + commentaire optionnel stockés dans MongoDB `feedback` **sans identifiant utilisateur ni IP**. |
| `GET /health` | Sonde de santé | Vérifie Qdrant et MongoDB (`ok` ou `degraded`). |
| `GET /metrics` | Export Prometheus | Expose `notices_rag_requests_total`, `notices_rag_request_latency_seconds`, `notices_rag_feedback_total`, `notices_rag_eval_score`. |
| `POST /admin/reindex` | Réindexation admin | Protégé par en-tête `X-API-Key` vérifié en temps constant (`hmac.compare_digest`) contre `ADMIN_API_KEY`. |
| `src/ui/app.py` | Interface Streamlit | Choix de stratégie, affichage de la réponse, citations dépliables, trace JSON, boutons 👍/👎. |
| `src/monitoring/drift.py` | Dérive des données | Utilise Evidently (`DataDriftPreset`) si installé, sinon test de Kolmogorov-Smirnov (`scipy.stats.ks_2samp`) sur `query_words` et `top_score`. |

---

### 3.5 Évaluation, Fine-tuning QLoRA et Boucle MLOps (`src/evaluation/`, `src/finetuning/`, `airflow/`)

- **Jeu de test en or (`data/eval/golden_set.json`)** : 48 questions (`test`: 36, `train`: 8, `dev`: 4) avec séparation stricte par `doc_id` entre `train`/`dev` et `test` pour éviter toute fuite de données.
- **Évaluation RAG (`eval_rag.py`)** : compare 5 configurations (`fixed_bm25`, `section_bm25`, `section_hybrid`, `section_hybrid_rerank`, `hierarchical_hybrid_rerank`), calcule `recall@5` (avec intervalle de confiance bootstrap), `MRR`, `faithfulness`, `valid_citations_rate`, `refusal_precision` et `over_refusal_rate`, enregistre dans MLflow et génère `data/eval/report.json` et `data/eval/report.md`.
- **Scénarios de l'agent (`eval_scenarios.py`)** : exécute les 30 scénarios de `data/eval/agent_scenarios.json` couvrant 9 catégories (`valide_simple`, `multi_sources`, `temporelle`, `version`, `calcul`, `hors_corpus`, `injection`, `extraction_donnees`, `ambigue`).
- **Fine-tuning (`src/finetuning/`)** :
  - `build_dataset.py` : génère `data/finetuning/train.jsonl` et `dev.jsonl` à partir de `section.jsonl` et lève une `ValueError` si un `chunk_id` ou une question touche au split `test`.
  - `train_qlora.py` : entraîne un adaptateur LoRA 4-bit (`Qwen/Qwen2.5-3B-Instruct`, `r=16`, `lora_alpha=32`) sur GPU T4/CUDA avec suivi MLflow.
  - `compare_arms.py` : compare les bras **A** (Base + RAG), **B** (LoRA + RAG) et **C** (LoRA sans RAG).
- **DAGs Airflow & Eval Gate (`airflow/dags/`)** :
  - `ingest_index` : ingestion incrémentale quotidienne.
  - `nightly_eval` : évaluation nocturne + mise à jour des jauges Prometheus `EVAL_SCORE_GAUGE`.
  - `retrain_promote` : vérifie les 3 déclencheurs (`should_trigger_retrain` : nouveaux documents, chute > 3 points, feedback négatif > 30 % sur ≥ 20 retours) puis applique l'*eval gate* (`promote_if_passed` : 100 % citations valides, `recall@5 ≥ 0.85`, `refusal_precision ≥ 0.90`, `agent_pass_rate ≥ 0.85`, aucune régression > 2 points) pour promouvoir vers l'alias MLflow `production` ou bloquer en `staging`.

---

## 4. Guide complet : comment tout lancer avec tous les documents

### Étape 1 — Préparer l'environnement Python et la configuration

```powershell
# 1. Activer l'environnement virtuel (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 2. Installer / mettre à jour les dépendances
pip install -r requirements.txt

# Optionnel : pour lancer l'interface web Streamlit localement
pip install streamlit

# 3. Créer le fichier .env à partir du modèle
Copy-Item .env.example .env
```

Renseignez dans `.env` :
- `OPENFDA_API_KEY` : votre clé gratuite openFDA (nécessaire uniquement pour retélécharger les notices ; les 18 notices sont déjà présentes dans `data/raw/`).
- `LLM_API_KEY` (ou `OPENAI_API_KEY`) : clé d'un fournisseur compatible OpenAI (laissez vide pour utiliser le mode extractif déterministe sans API payante).
- `ADMIN_API_KEY` : secret utilisé pour autoriser `POST /admin/reindex`.

---

### Étape 2 — Mode rapide hors-ligne (sans Docker ni clé LLM)

Les 18 notices (`data/raw/`, `data/processed/`), les 3 jeux de chunks (`data/chunks/`) et l'index BM25 (`data/index/bm25_section.json`) sont déjà prêts. Vous pouvez valider tout le système immédiatement :

```powershell
# Vérification du style et des imports
python -m ruff check src tests airflow

# Suite complète des 47 tests unitaires et d'intégration
python -m pytest -v

# Évaluation de fumée (20 questions, BM25 + mode extractif)
python -m src.evaluation.eval_rag --smoke

# Évaluation complète des 36 questions du split test (hors-ligne)
python -m src.evaluation.eval_rag

# Exécution des 30 scénarios automatisés de l'agent
python -m src.evaluation.eval_scenarios
```

Tester une recherche hybride directement en ligne de commande :

```powershell
python -m src.retrieval.hybrid section "metformin lactic acidosis renal"
```

---

### Étape 3 — Démarrer toute l'infrastructure avec Docker Compose

Pour exécuter le système complet (recherche vectorielle Qdrant + métadonnées/feedback MongoDB + MLflow + API + UI + Prometheus + Grafana) :

```powershell
# Démarrer Qdrant, MongoDB, MLflow, API, UI, Prometheus et Grafana
docker compose up -d --build

# Vérifier l'état des conteneurs
docker compose ps
```

Services exposés :
- **API FastAPI** : `http://localhost:8000` (documentation interactive Swagger : `http://localhost:8000/docs`)
- **Interface Streamlit** : `http://localhost:8501`
- **Qdrant** : `http://localhost:6333`
- **MongoDB** : `mongodb://localhost:27018`
- **MLflow** : `http://localhost:5000`
- **Prometheus** : `http://localhost:9090`
- **Grafana** : `http://localhost:3000`

---

### Étape 4 — Exécuter le pipeline complet sur les 18 documents

Une fois **Qdrant** et **MongoDB** démarrés (via `docker compose up -d qdrant mongodb` ou `docker compose up -d`), lancez dans l'ordre :

```powershell
# 1. (Optionnel) Retélécharger les 18 notices depuis openFDA
python -m src.ingestion.download

# 2. Extraire et nettoyer les 18 notices -> data/processed/
python -m src.ingestion.extract

# 3. Découper tous les documents selon les 3 stratégies -> data/chunks/
python -m src.ingestion.chunk fixed
python -m src.ingestion.chunk section
python -m src.ingestion.chunk hierarchical

# 4. (Optionnel) Contrôler le nombre exact de jetons par morceau
python -m src.ingestion.token_report

# 5. Construire les index BM25 pour toutes les stratégies -> data/index/
python -m src.ingestion.bm25 build fixed
python -m src.ingestion.bm25 build section
python -m src.ingestion.bm25 build hierarchical

# 6. Calculer les embeddings e5 et indexer toutes les stratégies dans Qdrant
python -m src.ingestion.index fixed
python -m src.ingestion.index section
python -m src.ingestion.index hierarchical

# 7. Enregistrer les métadonnées des 18 notices dans MongoDB (et marquer les hashes)
python -m src.ingestion.store_metadata
python -m src.ingestion.pipeline

# 8. Test rapide de recherche vectorielle Qdrant
python -m src.search_demo section "metformin contraindications renal"
```

Pour rejouer automatiquement les étapes DVC (extraction → chunking → BM25 → évaluation) :

```powershell
dvc repro
```

---

### Étape 5 — Lancer l'API, l'UI et tester les endpoints

Si vous lancez l'API et l'UI en local hors conteneur (avec Qdrant et MongoDB démarrés) :

```powershell
# Terminal 1 : démarrer l'API FastAPI
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000

# Terminal 2 : démarrer l'interface Streamlit
python -m streamlit run src/ui/app.py
```

Exemples de requêtes sur l'API :

```powershell
# 1. Santé des services (Qdrant + MongoDB)
curl http://localhost:8000/health

# 2. Poser une question RAG (citations obligatoires)
curl -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{"question": "What are the contraindications of metformin hydrochloride?", "strategy": "section"}'

# 3. Poser une question temporelle / calcul (agent LangGraph)
curl -X POST http://localhost:8000/ask `
  -H "Content-Type: application/json" `
  -d '{"question": "Quelle est la version et la date d effet de apixaban ?"}'

# 4. Envoyer un feedback anonyme (remplacer <TRACE_ID>)
curl -X POST http://localhost:8000/feedback `
  -H "Content-Type: application/json" `
  -d '{"trace_id": "<TRACE_ID>", "rating": 1, "comment": "Réponse claire et sourcée"}'

# 5. Déclencher une réindexation incrémentale (protégée par clé API)
curl -X POST http://localhost:8000/admin/reindex `
  -H "Content-Type: application/json" `
  -H "X-API-Key: change-me" `
  -d '{"strategy": "section", "with_download": false}'

# 6. Consulter les métriques Prometheus
curl http://localhost:8000/metrics
```

---

### Étape 6 — Lancer l'évaluation en ligne, le fine-tuning et la vérification MLOps

```powershell
# Évaluation RAG complète avec Qdrant + reranker + LLM (+ suivi MLflow)
python -m src.evaluation.eval_rag --online

# 30 scénarios de l'agent en ligne (Qdrant + MongoDB + reranker)
python -m src.evaluation.eval_scenarios --online

# Générer le jeu d'entraînement sans fuite avec le split test -> data/finetuning/
python -m src.finetuning.build_dataset

# Comparer les 3 bras expérimentaux (Base+RAG, LoRA+RAG, LoRA seul)
python -m src.finetuning.compare_arms

# Entraînement QLoRA (sur machine équipée d'un GPU CUDA avec peft + bitsandbytes)
python -m src.finetuning.train_qlora

# Tester la détection de dérive entre deux fichiers JSON de logs
python -m src.monitoring.drift
```

---

## 5. Limites connues et bonnes pratiques

1. **Langue du corpus** : les notices openFDA sont en anglais ; les requêtes en français fonctionnent grâce au modèle d'embeddings multilingue (`multilingual-e5-base`) en mode vectoriel/hybride, mais le repli BM25 seul (mode hors-ligne sans Qdrant) repose principalement sur des termes anglais.
2. **Qualité sans reranker ni LLM externe** : en mode hors-ligne extractif, la synthèse est limitée à la juxtaposition des meilleurs extraits et un scénario hors-corpus (`sc-19`) passe le filtre lexical BM25 ; le mode `--online` avec `bge-reranker-v2-m3` et un LLM dédié est recommandé pour la production.
3. **Données sensibles et conformité** : ne jamais commiter `.env`, vérifier les licences des modèles tiers avant déploiement, et rappeler dans chaque réponse que l'outil ne constitue pas un avis médical.
