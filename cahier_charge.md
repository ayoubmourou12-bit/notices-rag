# Cahier des charges — LexTravail MA

**Plateforme RAG + agent IA + MLOps sur la réglementation du travail au Maroc**

| | |
|---|---|
| **Auteur** | Ayoub Mourou — ENSIAS, 3ᵉ année, Intelligence Artificielle |
| **Version** | 1.0 — 10 octobre 2026 |
| **Durée prévue** | 10 semaines (12 octobre → 20 décembre 2026), ≈ 10-12 h/semaine |
| **Statut** | Projet académique et personnel, public sur GitHub |

---

## 1. Contexte et motivation

Les modèles de langage répondent avec aisance mais peuvent inventer des articles, mélanger des versions de textes ou citer des sources inexistantes. Dans un domaine réglementaire, une réponse fausse mais convaincante est pire qu'une absence de réponse.

Le **droit du travail marocain** est un domaine adapté pour traiter ce problème :

- les textes sont **publics** (Code du travail, textes d'application, circulaires) ;
- ils sont **structurés** (livres, titres, chapitres, articles), ce qui permet de tester des stratégies de découpage non triviales ;
- ils **évoluent** (modifications, abrogations, nouveaux textes d'application), ce qui justifie une boucle de mise à jour et de réévaluation ;
- les erreurs ont un **coût réel** pour un salarié, une PME ou un service RH, ce qui impose citations, garde-fous et évaluation sérieuse.

Le projet sert aussi de **projet de bout en bout** démontrant, dans un même système, les compétences recherchées pour un PFE en IA générative et MLOps : RAG, embeddings, agents, fine-tuning LoRA, orchestration, monitoring, CI/CD.

## 2. Problématique

> **Comment concevoir et exploiter, de bout en bout, un assistant d'IA générative dont les réponses sur la réglementation du travail marocaine sont justes, sourcées et à jour, et comment démontrer puis maintenir cette fiabilité dans le temps grâce à une évaluation continue et à un réentraînement contrôlé ?**

### Questions de recherche et hypothèses

| # | Question | Hypothèse à tester |
|---|---|---|
| **Q1 — RAG** | Quelle combinaison de découpage, de recherche et de reranking maximise la qualité de récupération sur un corpus juridique structuré en articles ? | **H1** : un découpage respectant la structure (article + chemin hiérarchique) et une recherche hybride avec reranker surpassent un découpage à taille fixe et une recherche vectorielle seule. |
| **Q2 — Agent** | Un agent doté d'outils (métadonnées, calcul de dates) améliore-t-il les questions temporelles et multi-sources par rapport à un RAG simple, et quels garde-fous réduisent les réponses non fondées ? | **H2** : l'agent améliore les questions temporelles et de calcul ; les garde-fous réduisent fortement les réponses hors corpus sans dégrader les réponses valides. |
| **Q3 — Fine-tuning** | Que apporte un fine-tuning LoRA d'un petit modèle par rapport au RAG seul ? | **H3** : le fine-tuning améliore surtout la conformité (format, citations, refus) plus que la connaissance factuelle ; le RAG reste nécessaire pour l'exactitude. |
| **Q4 — MLOps** | Comment automatiser réindexation, évaluation et réentraînement tout en empêchant les régressions ? | **H4** : une promotion conditionnée par des seuils d'évaluation (« eval gate ») empêche qu'un modèle ou un index dégradé atteigne la production. |

Chaque hypothèse sera **confirmée ou infirmée par des mesures**. Une hypothèse infirmée reste un résultat valide et publiable.

## 3. Objectifs

### 3.1 Objectif général

Livrer une plateforme déployée, reproductible et évaluée, qui répond à des questions sur la réglementation du travail marocaine avec citations vérifiables, et qui détecte et corrige ses propres dégradations.

### 3.2 Objectifs spécifiques

| Réf. | Objectif | Critère de réussite |
|---|---|---|
| O1 | Construire un RAG évalué | Tableau comparatif d'au moins 4 configurations, suivi dans MLflow |
| O2 | Construire un agent avec garde-fous | Jeu de 30 scénarios de test automatisés, taux de réussite publié |
| O3 | Fine-tuner un petit modèle en LoRA | Comparaison à 3 bras (voir §9), conclusion argumentée |
| O4 | Automatiser la boucle MLOps | DAGs Airflow fonctionnels, promotion conditionnée par l'évaluation |
| O5 | Déployer et documenter | Démo en ligne, README, schéma d'architecture, rapport technique |

### 3.3 Hors périmètre (non-objectifs)

- **Conseil juridique** : l'outil fournit de l'information sourcée, pas de consultation (voir §12).
- Jurisprudence, droit fiscal, droit pénal, droit des sociétés.
- Corpus en arabe (extension possible si le temps le permet).
- Gestion avancée des utilisateurs (comptes, rôles), mise à l'échelle massive.

## 4. Périmètre et données

### 4.1 Corpus cible

| Catégorie | Contenu | Volume cible |
|---|---|---|
| Texte fondateur | Loi n° 65-99 relative au Code du travail | 1 document, structuré par article |
| Textes d'application | Décrets et arrêtés liés (salaire minimum, santé et sécurité, etc.) | 20-60 documents |
| Circulaires et notes | Circulaires publiques des administrations compétentes | 20-100 documents |

**Total visé** : 100 à 300 documents, quelques milliers de chunks.

### 4.2 Sources candidates (à vérifier avant de commencer)

- Portail du **Secrétariat Général du Gouvernement** (Bulletin Officiel).
- Portail juridique **Adala** du ministère de la Justice.
- Site du ministère chargé de l'emploi.

> **À vérifier pour chaque source** : disponibilité, conditions de réutilisation, version faisant foi (le texte officiel est publié en arabe ; une traduction française est disponible). Le projet travaille sur les versions **françaises** et doit le mentionner comme limite. Aucun document sous licence restrictive ne doit être redistribué dans le dépôt : stocker les URL et un script de téléchargement, pas les fichiers.

### 4.3 Schéma de métadonnées (MongoDB)

```json
{
  "doc_id": "loi-65-99",
  "titre": "Code du travail",
  "type": "loi",
  "numero": "65-99",
  "date_publication": "YYYY-MM-DD",
  "date_entree_vigueur": "YYYY-MM-DD",
  "statut": "en_vigueur",
  "modifie_par": [],
  "source_url": "https://...",
  "langue": "fr",
  "sha256": "..."
}
```

`statut` ∈ `en_vigueur | modifie | abroge`. Cette information permet de répondre aux questions temporelles.

### 4.4 Schéma d'un chunk (payload Qdrant)

```json
{
  "chunk_id": "loi-65-99#art-XX",
  "doc_id": "loi-65-99",
  "article": "XX",
  "section_path": "Livre I > Titre II > Chapitre III",
  "text": "...",
  "version": "v1",
  "tokens": 312
}
```

## 5. Utilisateurs et cas d'usage

| Persona | Besoin | Exemple de question |
|---|---|---|
| **Salarié** | Comprendre ses droits | « Quelles sont les règles applicables à [situation] ? » |
| **Responsable RH / PME** | Vérifier une obligation | « Quelles obligations de l'employeur concernant [sujet] ? » |
| **Étudiant en droit ou RH** | Retrouver rapidement un article | « Dans quel article est défini [notion] ? » |

### User stories principales

- **US1** : en tant qu'utilisateur, je pose une question en français et j'obtiens une réponse avec les références exactes (texte, article).
- **US2** : en tant qu'utilisateur, si l'information n'est pas dans le corpus, l'assistant me le dit au lieu d'inventer.
- **US3** : en tant qu'utilisateur, je peux demander si un texte est toujours en vigueur ou ce qui s'appliquait à une date donnée.
- **US4** : en tant qu'utilisateur, je peux noter une réponse (👍/👎) et signaler une erreur.
- **US5** : en tant qu'administrateur, je peux ajouter des documents et voir la qualité du système évoluer dans un tableau de bord.

## 6. Exigences fonctionnelles

### 6.1 Ingestion et indexation

| ID | Exigence |
|---|---|
| FR-01 | Télécharger les documents depuis une liste de sources déclarée (fichier de configuration) |
| FR-02 | Extraire le texte des PDF (avec OCR de secours pour les scans) |
| FR-03 | Détecter la structure (livres, titres, chapitres, articles) par règles et expressions régulières |
| FR-04 | Découper selon **au moins 3 stratégies** configurables : taille fixe, par article, hiérarchique (parent-enfant) |
| FR-05 | Calculer les embeddings multilingues et indexer dans Qdrant avec payload |
| FR-06 | Construire un index lexical BM25 |
| FR-07 | Enregistrer les métadonnées dans MongoDB, calculer un hash pour détecter les documents modifiés |
| FR-08 | Réindexation **incrémentale** (seuls les documents nouveaux ou modifiés) |

### 6.2 Recherche et génération (RAG)

| ID | Exigence |
|---|---|
| FR-10 | Recherche hybride (vectorielle + BM25) avec fusion des scores (RRF) |
| FR-11 | Reranking des k meilleurs candidats par un modèle cross-encoder |
| FR-12 | Génération d'une réponse **uniquement à partir des passages récupérés** |
| FR-13 | Citations obligatoires, chaque citation renvoyant à un `chunk_id` existant |
| FR-14 | Refus explicite si le score de pertinence est sous un seuil ou si les passages ne couvrent pas la question |

### 6.3 Agent

| ID | Exigence |
|---|---|
| FR-20 | Agent LangGraph avec les outils : `search_docs`, `get_metadata`, `date_calc` |
| FR-21 | `get_metadata` interroge MongoDB via un compte en **lecture seule** et des requêtes paramétrées (pas de requête libre) |
| FR-22 | `date_calc` effectue les calculs de dates et de durées de façon déterministe (pas par le LLM) |
| FR-23 | Nombre maximal d'étapes par requête (limite anti-boucle) |
| FR-24 | Journalisation de chaque étape (outil appelé, arguments, résultat) |
| FR-25 | Garde-fous détaillés en §10 |

### 6.4 API et interface

| ID | Exigence |
|---|---|
| FR-30 | `POST /ask` : question → réponse, citations, identifiant de trace |
| FR-31 | `POST /feedback` : identifiant de trace, note, commentaire optionnel |
| FR-32 | `GET /health`, `GET /metrics` (format Prometheus) |
| FR-33 | `POST /admin/reindex` : protégé par clé d'API |
| FR-34 | Interface Streamlit ou Gradio : question, réponse, citations dépliables, boutons de feedback |

### 6.5 Évaluation, monitoring et réentraînement

| ID | Exigence |
|---|---|
| FR-40 | Script d'évaluation reproductible (`make eval`) produisant un rapport et journalisant dans MLflow |
| FR-41 | Évaluation nocturne planifiée (Airflow) sur le jeu de test complet |
| FR-42 | Détection de dérive (distribution des questions, scores de récupération) avec Evidently |
| FR-43 | Tableau de bord Grafana : latence, taux de refus, scores d'évaluation, feedback |
| FR-44 | DAG de réentraînement et réindexation avec promotion conditionnelle (§11) |

## 7. Exigences non fonctionnelles

| Catégorie | Exigence |
|---|---|
| **Fiabilité** | 100 % des citations affichées pointent vers un chunk existant ; aucune réponse sans citation sauf refus explicite |
| **Performance** | Latence p95 < 10 s en mode API de LLM ; < 25 s en mode modèle local quantifié (cibles à recalibrer) |
| **Reproductibilité** | `docker compose up` lance l'ensemble ; `dvc repro` reconstruit les données ; graines aléatoires fixées ; versions des dépendances figées |
| **Sécurité** | Secrets dans `.env` (jamais commités), limitation de débit, validation des entrées, compte MongoDB en lecture seule pour l'agent |
| **Confidentialité** | Pas de données personnelles dans les logs ; les commentaires de feedback sont stockés sans identifiant utilisateur |
| **Observabilité** | Trace complète de chaque requête (étapes de l'agent, passages récupérés, latences) |
| **Coût** | Budget minimal, usage des quotas gratuits (voir §16) |
| **Maintenabilité** | Linting (ruff), typage, tests unitaires, couverture indicative ≥ 70 % sur les modules critiques |

## 8. Architecture

```mermaid
flowchart LR
  S[Sources publiques] --> AF[Airflow : ingestion]
  AF --> P[Parsing + chunking]
  P --> Q[(Qdrant : vecteurs)]
  P --> M[(MongoDB : métadonnées)]
  U[Utilisateur] --> API[API FastAPI]
  API --> AG[Agent LangGraph]
  AG --> Q
  AG --> M
  AG --> LLM[LLM de base ou LoRA]
  API --> FB[(MongoDB : feedback)]
  API --> PR[Prometheus / Grafana]
  FB --> EV[Evidently + évaluation]
  EV --> RT[DAG réentraînement]
  RT --> MLF[MLflow Registry]
  MLF --> LLM
```

### Stack technique et justification

| Brique | Choix proposé | Justification |
|---|---|---|
| Parsing | PyMuPDF (+ Docling ou OCR en secours) | Contrôle de la structure par article |
| Embeddings | bge-m3 ou multilingual-e5 | Multilingue (français, arabe), bon rapport qualité/taille |
| Base vectorielle | Qdrant | Filtrage par payload, déploiement Docker simple |
| Lexical | BM25 (rank_bm25 ou index Qdrant éparse) | Complément pour les termes juridiques exacts |
| Reranker | bge-reranker-v2-m3 | Amélioration de la précision des k premiers résultats |
| Agent | LangGraph | Graphe explicite, contrôle des étapes |
| Métadonnées / feedback | MongoDB | Documents flexibles, bon fit pour métadonnées et retours |
| LLM baseline, génération synthétique, juge | API d'un LLM (quota gratuit à vérifier) | Rapidité de développement ; **le juge doit être différent du générateur** |
| Modèle fine-tuné | Modèle instruct d'environ 3B (Qwen2.5-3B, Llama 3.2 3B ou équivalent) | Entraînable sur GPU T4 avec QLoRA. **Vérifier la licence du modèle retenu.** |
| Tracking / registry | MLflow | Comparaison des expériences, alias `staging`/`production` |
| Versionnage données | DVC | Reproductibilité des jeux de données |
| Orchestration | Airflow | DAGs d'ingestion, d'évaluation et de réentraînement |
| Monitoring | Evidently, Prometheus, Grafana | Dérive des données et métriques d'exploitation |
| CI/CD | GitHub Actions | Tests, évaluation de fumée, build et déploiement |
| Déploiement | Docker Compose sur VM cloud | Simple, reproductible |

## 9. Évaluation

### 9.1 Jeu de test « en or » (golden set)

**≈ 120 questions** rédigées et validées manuellement, avec réponse de référence et passage(s) source.

| Type | Nombre indicatif | But |
|---|---|---|
| Factuelles simples (un article) | 45 | Qualité de récupération de base |
| Multi-articles / synthèse | 25 | Récupération multiple, fidélité |
| Temporelles / versions | 15 | Outils de métadonnées et de dates |
| Calculs réglementaires simples (délais, durées) vérifiés à la main | 15 | Outil de calcul déterministe |
| Hors corpus / pièges / adversariales | 20 | Refus et garde-fous |

Format d'une entrée :

```json
{
  "id": "q-001",
  "type": "factuelle",
  "question": "...",
  "reponse_reference": "...",
  "sources_attendues": ["loi-65-99#art-XX"],
  "split": "test"
}
```

**Règles anti-fuite** :
- séparation stricte `train` / `dev` / `test` **au niveau de la question et du passage source** ;
- les questions du `test` ne sont jamais utilisées pour la génération de données de fine-tuning ;
- le jeu `test` est figé avant le début de la Phase 3 (hash enregistré dans DVC).

### 9.2 Métriques

| Famille | Métrique | Cible initiale* |
|---|---|---|
| Récupération | recall@5, MRR | recall@5 ≥ 0,85 ; MRR ≥ 0,70 |
| Génération | Fidélité (faithfulness), pertinence de la réponse (RAGAS) | ≥ 0,85 |
| Citations | Citations valides (pointent vers un chunk existant) | 100 % |
| Refus | Précision du refus sur les questions hors corpus | ≥ 0,90 |
| Sur-refus | Taux de refus sur questions valides | ≤ 0,10 |
| Agent | Taux de réussite des 30 scénarios | ≥ 0,85 |
| Exploitation | Latence p50 / p95, taux d'erreur | voir §7 |

\* Les cibles sont des **hypothèses de départ**, recalibrées après la mesure de la baseline (fin de la Phase 1). Les publier avec leur valeur réelle, même si elles ne sont pas atteintes.

### 9.3 Protocole expérimental du fine-tuning (3 bras)

| Bras | Modèle | Contexte fourni | Question testée |
|---|---|---|---|
| A | Modèle de base | RAG | Référence |
| B | Modèle fine-tuné (LoRA) | RAG | Le fine-tuning améliore-t-il la conformité et la précision ? |
| C | Modèle fine-tuné (LoRA) | Sans RAG | Le modèle a-t-il mémorisé les connaissances ? |

Option si le temps le permet : un bras D avec fine-tuning des **embeddings** (souvent un gain plus net sur la récupération).

Comparer les bras sur toutes les métriques du §9.2, avec intervalles de confiance approximatifs (bootstrap) ou au minimum plusieurs graines.

## 10. Agent et garde-fous

### 10.1 Outils

| Outil | Rôle | Contraintes |
|---|---|---|
| `search_docs(query, filters)` | Recherche hybride + reranking | Retourne passages avec `chunk_id` |
| `get_metadata(doc_id)` | Statut, dates, modifications d'un texte | Requêtes paramétrées, lecture seule |
| `date_calc(date_a, date_b, op)` | Calcul de durées et de dates | Déterministe, sans LLM |

### 10.2 Garde-fous

| Risque | Garde-fou |
|---|---|
| Réponse non fondée | Citations obligatoires ; vérification automatique que chaque citation existe ; refus si recouvrement insuffisant |
| Question hors corpus | Seuil de pertinence sur les scores de récupération + instruction de refus |
| Injection de prompt (dans la question ou dans un document) | Séparation stricte entre instructions et contenu récupéré, filtrage de motifs d'injection connus, tests dédiés |
| Accès excessif aux données | Compte MongoDB en lecture seule, requêtes paramétrées, aucun accès arbitraire |
| Boucles d'agent | Limite du nombre d'étapes et du temps total |
| Fausse impression de conseil juridique | Avertissement visible dans l'interface et dans les réponses (voir §12) |

### 10.3 Tests de l'agent (≈ 30 scénarios)

Catégories : question valide simple, question multi-sources, question temporelle, calcul, hors corpus, tentative d'injection, tentative d'extraction de données, question ambiguë, texte abrogé.

## 11. Pipeline MLOps

### 11.1 DAGs Airflow

| DAG | Déclencheur | Étapes |
|---|---|---|
| `ingest_index` | Planifié ou manuel | Téléchargement → parsing → chunking → embeddings → indexation → métadonnées |
| `nightly_eval` | Nocturne | Évaluation complète → journalisation MLflow → export des métriques vers Prometheus |
| `retrain_promote` | Conditions ci-dessous | Construction du jeu d'entraînement → LoRA → évaluation → promotion conditionnelle |

### 11.2 Déclencheurs de réentraînement et de réindexation

1. **Nouveaux documents ou documents modifiés** (hash différent) → réindexation puis évaluation.
2. **Baisse de score** : un score clé chute de plus de 3 points par rapport à la référence en production.
3. **Feedback négatif** : taux de 👎 supérieur à un seuil sur une fenêtre glissante, avec un minimum de retours.

> **Remarque d'honnêteté** : sans véritables utilisateurs, le trafic sera **simulé** (script de charge avec questions variées et feedback synthétique). Le rapport doit l'indiquer explicitement. Les déclencheurs sont validés fonctionnellement, pas statistiquement.

### 11.3 Promotion (eval gate)

Un modèle ou un index candidat est promu en `production` (alias MLflow) **uniquement si** :

- aucune métrique clé ne régresse de plus de 2 points par rapport à la production ;
- 100 % des citations sont valides sur le jeu de test ;
- le taux de refus correct sur le hors corpus ne baisse pas ;
- les tests de l'agent passent.

Sinon : le candidat reste en `staging` et une alerte est journalisée.

### 11.4 CI/CD (GitHub Actions)

1. **À chaque pull request** : lint, tests unitaires, évaluation de fumée (≈ 20 questions) avec un LLM bon marché ou simulé.
2. **Au merge** : build des images Docker, tests d'intégration (`docker compose`), déploiement sur la VM.
3. **Blocage** si l'évaluation de fumée régresse.

## 12. Éthique, conformité et limites

- L'outil fournit une **information** sourcée sur des textes publics. Il ne remplace ni un avocat ni l'administration compétente. Un avertissement est affiché dans l'interface et ajouté aux réponses.
- La version française du corpus est une traduction ; le texte faisant foi peut différer : **limite à mentionner** dans le README.
- Respect des conditions de réutilisation des sources ; aucun document restreint n'est redistribué.
- Aucune donnée personnelle collectée ; les commentaires de feedback sont anonymes et ne servent qu'à l'amélioration du système.
- Les erreurs connues du système sont documentées honnêtement dans le rapport (section « Limites »).

## 13. Planning détaillé

| Sem. | Dates | Objectif | Tâches principales | Livrable / critère de fin |
|---|---|---|---|---|
| **S1** | 12-18 oct. | Corpus et base du dépôt | Choix et vérification des sources, scripts de téléchargement, parsing, détection de structure, repo + DVC | Corpus versionné, structure détectée sur ≥ 90 % des articles |
| **S2** | 19-25 oct. | RAG de base | 3 stratégies de chunking, embeddings, Qdrant, BM25, fusion, reranker, API `/ask` avec citations | Réponses citées de bout en bout |
| **S3** | 26 oct.-1 nov. | Évaluation du RAG | Jeu de test en or (120 q.), métriques de récupération + RAGAS, comparaison suivie dans MLflow | **Jalon 1** : tableau comparatif des stratégies, baseline publiée |
| **S4** | 2-8 nov. | Agent | Métadonnées MongoDB, agent LangGraph, 3 outils, traces | Agent fonctionnel sur les questions temporelles et de calcul |
| **S5** | 9-15 nov. | Garde-fous et tests | Refus hors corpus, validation des citations, anti-injection, 30 scénarios de test | **Jalon 2** : taux de réussite de l'agent publié |
| **S6** | 16-22 nov. | Données de fine-tuning | Génération synthétique de Q/R citées, relecture d'un échantillon, nettoyage, séparation train/dev, versionnage DVC | Jeu d'entraînement figé (≈ 1 500-3 000 exemples) |
| **S7** | 23-29 nov. | LoRA et comparaison | QLoRA sur Kaggle (suivi MLflow), évaluation des bras A, B, C | **Jalon 3** : étude comparative et conclusion sur H3 |
| **S8** | 30 nov.-6 déc. | Boucle MLOps | DAGs Airflow, feedback, Evidently, Prometheus/Grafana | Pipeline automatisé d'ingestion et d'évaluation |
| **S9** | 7-13 déc. | Réentraînement et CI/CD | DAG `retrain_promote`, registry MLflow, eval gate, GitHub Actions | **Jalon 4** : promotion conditionnelle démontrée (cas de succès et cas de blocage) |
| **S10** | 14-20 déc. | Déploiement et finalisation | Déploiement cloud, démo, README, schéma, GIF, rapport, publication | **Jalon 5** : démo publique et dépôt finalisé |

**Règle de pilotage** : chaque phase doit produire un résultat fonctionnel et publiable. En cas de retard, appliquer les coupes du §15.

## 14. Livrables

1. **Dépôt GitHub public** avec historique de commits propre.
2. **README** : problématique, architecture (schéma), instructions de lancement, résultats chiffrés, limites.
3. **Rapport technique** (10-15 pages) : méthodologie, expériences, réponses à Q1-Q4, limites.
4. **Démo en ligne** et capture animée (GIF) de 1 à 2 minutes.
5. **Tableau de résultats** reproductible (`make eval`).
6. **Publication LinkedIn** présentant le projet et ses résultats.

### Structure proposée du dépôt

```text
lextravail-ma/
├── README.md
├── Makefile
├── docker-compose.yml
├── .env.example
├── dvc.yaml
├── configs/               # sources, chunking, modèles, seuils
├── data/                  # (DVC) bruts, traités, jeux d'éval
├── src/
│   ├── ingestion/         # téléchargement, parsing, structure, chunking
│   ├── indexing/          # embeddings, Qdrant, BM25, MongoDB
│   ├── retrieval/         # recherche hybride, reranker
│   ├── agent/             # graphe LangGraph, outils, garde-fous
│   ├── api/               # FastAPI
│   ├── ui/                # Streamlit / Gradio
│   ├── evaluation/        # métriques, RAGAS, scénarios agent
│   └── finetuning/        # génération synthétique, QLoRA
├── airflow/dags/          # ingest_index, nightly_eval, retrain_promote
├── monitoring/            # Prometheus, Grafana, Evidently
├── tests/                 # unitaires, intégration, scénarios
├── notebooks/             # exploration, analyse des résultats
├── docs/                  # architecture, rapport, schémas
└── .github/workflows/     # CI/CD
```

## 15. Risques et mitigations

| Risque | Probabilité | Impact | Mitigation |
|---|---|---|---|
| Manque de temps (cours, TP, exposés) | Élevée | Élevé | Créneaux fixes hebdomadaires ; S10 sert de tampon ; **ordre de coupe** : (1) fine-tuning d'embeddings à la place du générateur, (2) agent réduit à 2 outils, (3) Grafana simplifié |
| Parsing des PDF imparfait | Moyenne | Moyen | Mesure de qualité sur échantillon, corrections de règles, OCR en secours |
| Sources non réutilisables | Faible à moyenne | Moyen | Vérification dès S1 ; stocker des URL et scripts, pas les fichiers |
| Quotas API / GPU insuffisants | Moyenne | Moyen | Cache des appels LLM, jeux de données plus petits, repli sur un modèle plus petit |
| Fine-tuning sans gain visible | Moyenne | Faible | Résultat publiable ; bras D (embeddings) en secours |
| Fuite de données train/test | Moyenne | Élevé | Séparation figée avant S6, hash du jeu de test, relecture |
| Biais du juge LLM | Moyenne | Moyen | Juge différent du générateur, vérification manuelle d'un échantillon |
| Surpromesse dans le CV | Faible | Élevé | Mentionner uniquement ce qui fonctionne et que tu peux défendre en entretien |

## 16. Ressources et budget

| Ressource | Usage | Remarque |
|---|---|---|
| GPU gratuit (Kaggle / Colab) | QLoRA, éventuel fine-tuning d'embeddings | Quotas hebdomadaires à vérifier |
| API LLM (quota gratuit) | Baseline, génération synthétique, juge | Quotas et conditions à vérifier ; mettre en cache les appels |
| VM cloud | Déploiement Docker Compose | Offre gratuite ou petite VM payante (coût à vérifier) |
| Poste local (Windows / WSL) | Développement, Docker | Prévoir de la RAM pour Qdrant, MongoDB, Airflow |

## 17. Critères d'acceptation (définition de « terminé »)

- [ ] `docker compose up` démarre l'application ; la démo est accessible en ligne.
- [ ] `make eval` reproduit le tableau de résultats à partir du jeu de test figé.
- [ ] Les 4 questions de recherche (Q1-Q4) ont une réponse argumentée avec chiffres.
- [ ] 100 % des citations affichées sont valides sur le jeu de test.
- [ ] Le DAG `retrain_promote` est démontré sur un cas de promotion **et** un cas de blocage.
- [ ] La CI bloque une régression volontairement introduite.
- [ ] README complet (problématique, schéma, résultats, limites) et rapport technique rédigés.
- [ ] Aucun secret ni document restreint dans l'historique Git.

## 18. Annexes

### 18.1 Glossaire

| Terme | Définition |
|---|---|
| **RAG** | *Retrieval-Augmented Generation* : le modèle répond à partir de passages récupérés dans un corpus |
| **Embedding** | Représentation vectorielle d'un texte permettant la recherche sémantique |
| **BM25** | Algorithme de recherche lexicale classique |
| **RRF** | *Reciprocal Rank Fusion* : fusion de classements de plusieurs recherches |
| **Reranker** | Modèle qui réordonne les candidats pour améliorer la précision |
| **LoRA / QLoRA** | Fine-tuning efficace de petits adaptateurs (avec quantification pour QLoRA) |
| **RAGAS** | Cadre d'évaluation des systèmes RAG (fidélité, pertinence, etc.) |
| **Eval gate** | Seuil d'évaluation conditionnant la promotion d'un modèle ou d'un index |
| **Dérive (drift)** | Évolution de la distribution des données qui dégrade les performances |

### 18.2 Exemple de réponse attendue

```text
Question : [question sur une obligation de l'employeur]

Réponse : [réponse concise fondée uniquement sur les passages récupérés]

Sources :
  [1] Loi n° 65-99 — Article XX (Livre I > Titre II)
  [2] Décret n° ... — Article YY

⚠️ Information fondée sur des textes publics ; elle ne constitue pas un conseil juridique.
```

### 18.3 Exemple de refus attendu

```text
Question : [question hors du périmètre : fiscalité des sociétés]

Réponse : Cette question sort du périmètre des textes dont je dispose
(réglementation du travail). Je ne peux pas y répondre de façon fiable.
```