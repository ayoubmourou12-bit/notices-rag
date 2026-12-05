"""FR-30 à FR-33 : API FastAPI, métriques Prometheus, feedback anonyme et réindexation protégée."""
import hmac
import os
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pymongo import MongoClient
from qdrant_client import QdrantClient

from src.agent.graph import run_agent
from src.api.schemas import (
    AskRequest,
    AskResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ReindexRequest,
    ReindexResponse,
)

REQUESTS_TOTAL = Counter("notices_rag_requests_total", "Nombre total de requêtes /ask", ["refused"])
REQUEST_LATENCY = Histogram("notices_rag_request_latency_seconds", "Latence des requêtes /ask")
FEEDBACK_TOTAL = Counter("notices_rag_feedback_total", "Retours utilisateurs", ["rating"])
EVAL_SCORE_GAUGE = Gauge("notices_rag_eval_score", "Derniers scores d'évaluation", ["metric"])


class RateLimiter:
    """Limiteur de débit simple en fenêtre glissante (par adresse IP)."""

    def __init__(self, max_per_minute: int = 30) -> None:
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> bool:
        now = time.monotonic()
        bucket = self._hits[key]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= self.max_per_minute:
            return False
        bucket.append(now)
        return True


def _store_feedback_mongo(doc: dict) -> None:
    cfg = yaml.safe_load(Path("configs/mongo.yaml").read_text(encoding="utf-8"))
    client = MongoClient(cfg["url"], serverSelectionTimeoutMS=2000)
    client[cfg["database"]]["feedback"].insert_one(doc)


def _check_services() -> tuple[str, str]:
    emb = yaml.safe_load(Path("configs/embedding.yaml").read_text(encoding="utf-8"))
    m_cfg = yaml.safe_load(Path("configs/mongo.yaml").read_text(encoding="utf-8"))
    q_status = "ok"
    m_status = "ok"
    try:
        QdrantClient(url=emb["qdrant_url"], timeout=1).get_collections()
    except Exception:
        q_status = "unavailable"
    try:
        MongoClient(m_cfg["url"], serverSelectionTimeoutMS=1000).admin.command("ping")
    except Exception:
        m_status = "unavailable"
    return q_status, m_status


def create_app(
    agent_fn: Callable | None = None,
    feedback_fn: Callable[[dict], None] | None = None,
    reindex_fn: Callable[[str, bool], None] | None = None,
    health_fn: Callable[[], tuple[str, str]] | None = None,
) -> FastAPI:
    """Fabrique l'application FastAPI avec dépendances injectables pour les tests."""
    thr = yaml.safe_load(Path("configs/thresholds.yaml").read_text(encoding="utf-8"))
    limiter = RateLimiter(thr["agent"]["rate_limit_rpm"])
    app = FastAPI(title="notices-rag API", version="1.0.0")

    run_impl = agent_fn or run_agent
    fb_impl = feedback_fn or _store_feedback_mongo
    health_impl = health_fn or _check_services

    def _default_reindex(strategy: str, with_download: bool) -> None:
        from src.ingestion.pipeline import main as pipeline_main

        pipeline_main(strategy=strategy, with_download=with_download)

    reindex_impl = reindex_fn or _default_reindex

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        q_status, m_status = health_impl()
        status = "ok" if q_status == "ok" and m_status == "ok" else "degraded"
        return HealthResponse(status=status, qdrant=q_status, mongodb=m_status)

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.check(client_ip):
            raise HTTPException(status_code=429, detail="Trop de requêtes, réessayez plus tard.")
        t0 = time.perf_counter()
        result = run_impl(req.question, strategy=req.strategy, filters=req.filters)
        REQUEST_LATENCY.observe(time.perf_counter() - t0)
        REQUESTS_TOTAL.labels(refused=str(bool(result.get("refused"))).lower()).inc()
        return AskResponse(
            trace_id=result["trace_id"],
            answer=result["answer"],
            citations=result.get("citations", []),
            refused=result["refused"],
            disclaimer=result["disclaimer"],
            steps=result.get("steps", []),
        )

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(req: FeedbackRequest) -> FeedbackResponse:
        # Confidentialité (§7, §12) : aucun identifiant utilisateur ni IP n'est stocké.
        doc = {
            "trace_id": req.trace_id,
            "rating": req.rating,
            "comment": req.comment.strip() if req.comment else None,
            "created_at": datetime.now(timezone.utc),
        }
        try:
            fb_impl(doc)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Stockage feedback indisponible : {exc}")
        FEEDBACK_TOTAL.labels(rating="up" if req.rating == 1 else "down").inc()
        return FeedbackResponse(status="recorded", trace_id=req.trace_id)

    @app.post("/admin/reindex", response_model=ReindexResponse)
    def admin_reindex(
        req: ReindexRequest,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> ReindexResponse:
        expected = os.environ.get("ADMIN_API_KEY", "")
        if not expected:
            raise HTTPException(status_code=503, detail="ADMIN_API_KEY non configurée.")
        if not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=403, detail="Clé API invalide.")
        reindex_impl(req.strategy, req.with_download)
        return ReindexResponse(status="reindexed", strategy=req.strategy)

    return app


app = create_app()
