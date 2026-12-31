"""Pydantic v2 API schemas for CiteVault RAG."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalMode = Literal["bm25", "dense", "hybrid_rrf"]


class QueryRequest(BaseModel):
    collection_id: int
    question: str = Field(..., min_length=3, max_length=1000)
    mode: RetrievalMode = "hybrid_rrf"
    top_k: int = Field(default=5, ge=1, le=10)


class CitationOut(BaseModel):
    ref_id: int
    chunk_id: int
    document_id: int
    filename: str
    page_number: int
    section_heading: str | None
    snippet: str
    bm25_score: float
    dense_score: float
    rrf_score: float
    rerank_score: float


class QueryResponse(BaseModel):
    query_id: int
    question: str
    mode: str
    synthesizer_backend: str
    answer: str
    grounding_score: float
    confidence_score: float
    abstained: bool
    latency_ms: float
    citations: list[CitationOut]


class FeedbackRequest(BaseModel):
    feedback: Literal[-1, 1]


class EvalCaseCreateRequest(BaseModel):
    collection_id: int
    question: str = Field(..., min_length=4, max_length=600)
    expected_doc_filename: str | None = Field(default=None, max_length=255)
    expected_keywords: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False
