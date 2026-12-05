"""Schémas Pydantic pour l'API notices-rag."""
from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    strategy: Literal["fixed", "section", "hierarchical"] | None = None
    filters: dict[str, str] | None = None


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    principe_actif: str | None = None
    section: str | None = None
    score: float | None = None
    text: str


class AskResponse(BaseModel):
    trace_id: str
    answer: str
    citations: list[Citation] = []
    refused: bool
    disclaimer: str
    steps: list[dict] = []


class FeedbackRequest(BaseModel):
    trace_id: str = Field(..., min_length=4, max_length=128)
    rating: Literal[1, -1]
    comment: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    status: str
    trace_id: str


class HealthResponse(BaseModel):
    status: str
    qdrant: str
    mongodb: str


class ReindexRequest(BaseModel):
    strategy: Literal["fixed", "section", "hierarchical"] = "section"
    with_download: bool = False


class ReindexResponse(BaseModel):
    status: str
    strategy: str
