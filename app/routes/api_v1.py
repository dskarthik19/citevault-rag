"""FastAPI v1 REST endpoints for hybrid RAG querying, feedback, documents & evaluation."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.models import Chunk, Collection, Document, EvalCase, EvalRun, QueryLog, User
from app.schemas import EvalCaseCreateRequest, FeedbackRequest, QueryRequest, QueryResponse
from app.security import decode_session_token
from app.services.evaluator import run_retrieval_benchmark
from app.services.synthesizer import synthesize_grounded_answer

router = APIRouter(prefix="/api/v1", tags=["CiteVault RAG API v1"])


def get_db(request: Request):
    yield from request.app.state.get_db()


def require_user(request: Request, db: Session = Depends(get_db)) -> User:
    uid = decode_session_token(request.cookies.get(settings.session_cookie_name))
    user = db.get(User, uid) if uid is not None else None
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")
    return user


def load_collection_chunk_dicts(db: Session, collection_id: int) -> list[dict]:
    rows = db.scalars(
        select(Chunk)
        .options(joinedload(Chunk.document))
        .join(Document, Chunk.document_id == Document.id)
        .where(Document.collection_id == collection_id)
        .order_by(Chunk.document_id, Chunk.chunk_index)
    ).all()
    return [
        {
            "id": ch.id,
            "document_id": ch.document_id,
            "filename": ch.document.filename,
            "page_number": ch.page_number,
            "section_heading": ch.section_heading,
            "text": ch.text,
        }
        for ch in rows
    ]


@router.get("/health", summary="API health, DB dialect, and indexed corpus totals")
def health(db: Session = Depends(get_db)):
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "database_dialect": settings.db_dialect_label,
        "documents": db.scalar(select(func.count(Document.id))) or 0,
        "chunks": db.scalar(select(func.count(Chunk.id))) or 0,
        "ollama_configured": bool(settings.ollama_url),
    }


@router.post("/query", response_model=QueryResponse, summary="Ask a grounded question with BM25, Dense, or Hybrid RRF")
def query_kb(
    payload: QueryRequest,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    collection = db.scalars(
        select(Collection).where(Collection.id == payload.collection_id, Collection.owner_id == user.id)
    ).first()
    if collection is None:
        raise HTTPException(status_code=404, detail="Collection not found.")

    chunk_dicts = load_collection_chunk_dicts(db, collection.id)
    retriever = request.app.state.index_cache.get_or_build(collection.id, chunk_dicts)

    t0 = time.perf_counter()
    retrieved = retriever.search(payload.question, mode=payload.mode, top_k=payload.top_k)
    synth = synthesize_grounded_answer(payload.question, retrieved)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    qlog = QueryLog(
        collection_id=collection.id,
        question=payload.question.strip(),
        retrieval_mode=payload.mode,
        synthesizer_backend=synth["synthesizer_backend"],
        answer=synth["answer"],
        grounding_score=synth["grounding_score"],
        confidence_score=synth["confidence_score"],
        abstained=synth["abstained"],
        latency_ms=latency_ms,
        citations_json=json.dumps(synth["citations"]),
    )
    db.add(qlog)
    db.flush()

    return {
        "query_id": qlog.id,
        "question": qlog.question,
        "mode": qlog.retrieval_mode,
        "synthesizer_backend": qlog.synthesizer_backend,
        "answer": qlog.answer,
        "grounding_score": qlog.grounding_score,
        "confidence_score": qlog.confidence_score,
        "abstained": qlog.abstained,
        "latency_ms": qlog.latency_ms,
        "citations": synth["citations"],
    }


@router.post("/queries/{query_id}/feedback", summary="Record thumbs-up/down answer quality feedback")
def submit_feedback(
    query_id: int,
    payload: FeedbackRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    qlog = db.scalars(
        select(QueryLog)
        .join(Collection, QueryLog.collection_id == Collection.id)
        .where(QueryLog.id == query_id, Collection.owner_id == user.id)
    ).first()
    if qlog is None:
        raise HTTPException(status_code=404, detail="Query record not found.")
    qlog.feedback = payload.feedback
    return {"query_id": qlog.id, "feedback": qlog.feedback}


@router.post("/collections/{collection_id}/eval-cases", summary="Add a gold evaluation question")
def create_eval_case(
    collection_id: int,
    payload: EvalCaseCreateRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    col = db.scalars(
        select(Collection).where(Collection.id == collection_id, Collection.owner_id == user.id)
    ).first()
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found.")
    case = EvalCase(
        collection_id=col.id,
        question=payload.question.strip(),
        expected_doc_filename=payload.expected_doc_filename,
        expected_keywords_json=json.dumps([k.strip() for k in payload.expected_keywords if k.strip()]),
        is_unanswerable=payload.is_unanswerable,
    )
    db.add(case)
    db.flush()
    return {"id": case.id, "question": case.question}


@router.post("/collections/{collection_id}/evaluate", summary="Run BM25 vs Dense vs Hybrid RRF benchmark")
def run_evaluation_api(
    collection_id: int,
    request: Request,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    col = db.scalars(
        select(Collection).where(Collection.id == collection_id, Collection.owner_id == user.id)
    ).first()
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found.")

    cases = db.scalars(select(EvalCase).where(EvalCase.collection_id == col.id)).all()
    if not cases:
        raise HTTPException(status_code=400, detail="Add at least one evaluation test case first.")

    chunk_dicts = load_collection_chunk_dicts(db, col.id)
    retriever = request.app.state.index_cache.get_or_build(col.id, chunk_dicts)

    case_dicts = [
        {
            "question": c.question,
            "expected_doc_filename": c.expected_doc_filename,
            "expected_keywords_json": c.expected_keywords_json,
            "is_unanswerable": c.is_unanswerable,
        }
        for c in cases
    ]
    results = run_retrieval_benchmark(retriever, case_dicts)
    now = datetime.now(timezone.utc)
    for res in results:
        db.add(
            EvalRun(
                collection_id=col.id,
                mode=res["mode"],
                total_cases=res["total_cases"],
                hit_at_1=res["hit_at_1"],
                hit_at_3=res["hit_at_3"],
                hit_at_5=res["hit_at_5"],
                mrr=res["mrr"],
                ndcg_at_5=res["ndcg_at_5"],
                abstention_accuracy=res["abstention_accuracy"],
                avg_latency_ms=res["avg_latency_ms"],
                details_json=json.dumps(res["details"]),
                ran_at=now,
            )
        )
    return {"collection_id": col.id, "runs": results}


@router.get("/collections/{collection_id}/eval-summary", summary="Get latest saved evaluation runs for Chart.js")
def get_eval_summary(
    collection_id: int,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    col = db.scalars(
        select(Collection).where(Collection.id == collection_id, Collection.owner_id == user.id)
    ).first()
    if col is None:
        raise HTTPException(status_code=404, detail="Collection not found.")
    latest: dict[str, EvalRun] = {}
    rows = db.scalars(
        select(EvalRun)
        .where(EvalRun.collection_id == col.id)
        .order_by(desc(EvalRun.ran_at), desc(EvalRun.id))
    ).all()
    for r in rows:
        if r.mode not in latest:
            latest[r.mode] = r
    return {
        "modes": [
            {
                "mode": m.mode,
                "hit_at_1": m.hit_at_1,
                "hit_at_3": m.hit_at_3,
                "hit_at_5": m.hit_at_5,
                "mrr": m.mrr,
                "ndcg_at_5": m.ndcg_at_5,
                "abstention_accuracy": m.abstention_accuracy,
                "avg_latency_ms": m.avg_latency_ms,
            }
            for m in latest.values()
        ]
    }
