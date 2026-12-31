"""FastAPI app factory, lifespan sample KB seeding, static mount, and error handlers."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select

from app.config import settings
from app.database import Base, build_engine, build_session_factory, session_dependency
from app.models import Chunk, Collection, Document, EvalCase, EvalRun, QueryLog, User
from app.routes import api_v1, web
from app.routes.api_v1 import load_collection_chunk_dicts
from app.security import hash_password
from app.services.chunker import chunk_pages, extract_pages, sha256_bytes
from app.services.evaluator import run_retrieval_benchmark
from app.services.retriever import CollectionIndexCache
from app.services.sample_kb import DEFAULT_EVAL_CASES, ensure_sample_pdf
from app.services.synthesizer import synthesize_grounded_answer

logger = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent


def _seed_demo_kb(session_factory, index_cache: CollectionIndexCache) -> None:
    session = session_factory()
    try:
        if not settings.seed_demo_data or (session.scalar(select(func.count(User.id))) or 0) > 0:
            return

        ensure_sample_pdf(settings.samples_dir)
        demo_user = User(
            full_name="CiteVault Demo",
            email="demo@citevault.local",
            password_hash=hash_password("DemoUser123!"),
        )
        session.add(demo_user)
        session.flush()

        col = Collection(
            owner_id=demo_user.id,
            name="Engineering & Security KB",
            description="Pre-seeded handbook, cloud architecture guide, and PDF security policy.",
        )
        session.add(col)
        session.flush()

        samples_dir = Path(settings.samples_dir)
        for fname in ("engineering_handbook.md", "cloud_architecture_guide.txt", "security_incident_policy.pdf"):
            fpath = samples_dir / fname
            if not fpath.is_file():
                continue
            raw = fpath.read_bytes()
            pages = extract_pages(fname, raw)
            chunks, total_words = chunk_pages(
                pages,
                chunk_size_words=settings.chunk_size_words,
                chunk_overlap_words=settings.chunk_overlap_words,
            )
            doc = Document(
                collection_id=col.id,
                filename=fname,
                file_type=fpath.suffix.lower().lstrip("."),
                content_hash=sha256_bytes(raw),
                size_bytes=len(raw),
                page_count=len(pages),
                word_count=total_words,
                chunk_count=len(chunks),
            )
            session.add(doc)
            session.flush()
            for ch in chunks:
                session.add(Chunk(document_id=doc.id, **ch))

        for case in DEFAULT_EVAL_CASES:
            session.add(
                EvalCase(
                    collection_id=col.id,
                    question=case["question"],
                    expected_doc_filename=case["expected_doc_filename"],
                    expected_keywords_json=json.dumps(case["expected_keywords"]),
                    is_unanswerable=case["is_unanswerable"],
                )
            )
        session.flush()

        # Run initial 3-mode benchmark & log two showcase queries
        chunk_dicts = load_collection_chunk_dicts(session, col.id)
        retriever = index_cache.get_or_build(col.id, chunk_dicts)
        results = run_retrieval_benchmark(retriever, DEFAULT_EVAL_CASES)
        now = datetime.now(timezone.utc)
        for res in results:
            session.add(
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

        for sample_q in (
            "What are the PostgreSQL backup RPO and RTO disaster recovery targets?",
            "How are API keys and user passwords hashed securely?",
        ):
            hits = retriever.search(sample_q, mode="hybrid_rrf", top_k=5)
            synth = synthesize_grounded_answer(sample_q, hits)
            session.add(
                QueryLog(
                    collection_id=col.id,
                    question=sample_q,
                    retrieval_mode="hybrid_rrf",
                    synthesizer_backend=synth["synthesizer_backend"],
                    answer=synth["answer"],
                    grounding_score=synth["grounding_score"],
                    confidence_score=synth["confidence_score"],
                    abstained=synth["abstained"],
                    latency_ms=3.2,
                    citations_json=json.dumps(synth["citations"]),
                )
            )

        session.commit()
        logger.info("Seeded CiteVault RAG demo KB (demo@citevault.local).")
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_app(database_url: str | None = None, seed_demo: bool | None = None) -> FastAPI:
    db_url = database_url or settings.database_url
    should_seed = settings.seed_demo_data if seed_demo is None else seed_demo

    Path(settings.uploads_dir).mkdir(parents=True, exist_ok=True)
    engine = build_engine(db_url)
    session_factory = build_session_factory(engine)
    Base.metadata.create_all(bind=engine)
    index_cache = CollectionIndexCache()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if should_seed:
            _seed_demo_kb(session_factory, index_cache)
        yield

    application = FastAPI(
        title=f"{settings.app_name} API",
        version=settings.app_version,
        description=(
            "Local Hybrid RAG (BM25 Okapi + Dense TF-IDF/LSA + RRF Reranker) with inline citations, "
            "abstention guardrails, and Hit@K / MRR / NDCG@5 evaluation."
        ),
        lifespan=lifespan,
    )
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.get_db = lambda: session_dependency(session_factory)
    application.state.index_cache = index_cache
    application.state.templates = Jinja2Templates(directory=str(APP_DIR / "templates"))

    application.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
    application.include_router(web.router)
    application.include_router(api_v1.router)

    @application.exception_handler(HTTPException)
    async def http_exc_handler(request: Request, exc: HTTPException):
        if request.url.path.startswith("/api/"):
            return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
        return application.state.templates.TemplateResponse(
            request,
            "error.html",
            {
                "request": request,
                "app_name": settings.app_name,
                "db_dialect": settings.db_dialect_label,
                "current_user": None,
                "code": exc.status_code,
                "title": "Request Error",
                "message": str(exc.detail),
            },
            status_code=exc.status_code,
        )

    return application


app = create_app()
