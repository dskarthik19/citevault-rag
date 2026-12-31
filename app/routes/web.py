"""Server-rendered Jinja2 UI routes for CiteVault RAG."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app.models import Chunk, Collection, Document, EvalCase, EvalRun, QueryLog, User
from app.routes.api_v1 import load_collection_chunk_dicts
from app.security import (
    create_session_token,
    decode_session_token,
    generate_csrf_token,
    hash_password,
    verify_csrf,
    verify_password,
)
from app.services.chunker import chunk_pages, extract_pages, is_supported_extension, sha256_bytes
from app.services.evaluator import run_retrieval_benchmark

router = APIRouter(tags=["Web UI"])
EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


def get_db(request: Request):
    yield from request.app.state.get_db()


def _current_user(request: Request, db: Session) -> User | None:
    uid = decode_session_token(request.cookies.get(settings.session_cookie_name))
    return db.get(User, uid) if uid is not None else None


def _render(request: Request, template: str, ctx: dict, *, user: User | None = None, status_code: int = 200):
    csrf = request.cookies.get("cv_csrf") or generate_csrf_token()
    base_ctx = {
        "request": request,
        "app_name": settings.app_name,
        "db_dialect": settings.db_dialect_label,
        "current_user": user,
        "csrf_token": csrf,
        "flash_msg": request.query_params.get("msg"),
        "flash_type": request.query_params.get("type", "info"),
        "ollama_active": bool(settings.ollama_url),
        "active_page": ctx.get("active_page", ""),
    }
    base_ctx.update(ctx)
    resp = request.app.state.templates.TemplateResponse(request, template, base_ctx, status_code=status_code)
    if "cv_csrf" not in request.cookies:
        resp.set_cookie("cv_csrf", csrf, httponly=False, samesite="lax", secure=settings.session_cookie_secure)
    return resp


def _redirect_msg(path: str, msg: str, kind: str = "success") -> RedirectResponse:
    sep = "&" if "?" in path else "?"
    return RedirectResponse(url=f"{path}{sep}msg={quote_plus(msg)}&type={kind}", status_code=303)


def _require_user(request: Request, db: Session) -> User | RedirectResponse:
    user = _current_user(request, db)
    if user is None:
        return RedirectResponse(url="/login?msg=Please+sign+in+to+open+CiteVault.&type=warning", status_code=303)
    return user


# ------------------------------------------------------------------
# Public & Authentication
# ------------------------------------------------------------------
@router.get("/", response_class=HTMLResponse)
def home(request: Request, db: Session = Depends(get_db)):
    user = _current_user(request, db)
    docs_count = db.scalar(select(func.count(Document.id))) or 0
    chunks_count = db.scalar(select(func.count(Chunk.id))) or 0
    best_run = db.scalars(
        select(EvalRun).where(EvalRun.mode == "hybrid_rrf").order_by(desc(EvalRun.ran_at), desc(EvalRun.id))
    ).first()
    return _render(
        request,
        "index.html",
        {
            "active_page": "home",
            "docs_count": docs_count,
            "chunks_count": chunks_count,
            "best_run": best_run,
        },
        user=user,
    )


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request, db: Session = Depends(get_db)):
    if _current_user(request, db):
        return RedirectResponse(url="/copilot", status_code=303)
    return _render(request, "login.html", {"email": ""})


@router.post("/login")
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    csrf_token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/login", "Invalid form token. Retry sign in.", "danger")
    norm = email.strip().lower()
    user = db.scalars(select(User).where(User.email == norm)).first()
    if user is None or not verify_password(password, user.password_hash):
        return _render(request, "login.html", {"email": norm, "flash_msg": "Invalid email or password.", "flash_type": "danger"}, status_code=401)
    token = create_session_token(user.id)
    resp = _redirect_msg("/copilot", f"Welcome back, {user.full_name}.", "success")
    resp.set_cookie(settings.session_cookie_name, token, httponly=True, samesite="lax", secure=settings.session_cookie_secure, max_age=settings.session_max_age_seconds)
    return resp


@router.get("/register", response_class=HTMLResponse)
def register_page(request: Request, db: Session = Depends(get_db)):
    if _current_user(request, db):
        return RedirectResponse(url="/copilot", status_code=303)
    return _render(request, "register.html", {"form": {}})


@router.post("/register")
def register_submit(
    request: Request,
    full_name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
    csrf_token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/register", "Invalid form token.", "danger")
    name = full_name.strip()
    norm = email.strip().lower()
    if len(name) < 2 or not EMAIL_RE.match(norm) or len(password) < 8 or password != confirm_password:
        return _render(request, "register.html", {"form": {"full_name": name, "email": norm}, "flash_msg": "Check name, valid email, and matching 8+ char passwords.", "flash_type": "danger"}, status_code=400)
    if db.scalars(select(User).where(User.email == norm)).first():
        return _render(request, "register.html", {"form": {"full_name": name, "email": norm}, "flash_msg": "Email already registered.", "flash_type": "danger"}, status_code=409)

    user = User(full_name=name, email=norm, password_hash=hash_password(password))
    db.add(user)
    db.flush()
    db.add(Collection(owner_id=user.id, name="My Knowledge Base", description="Default document workspace"))
    db.flush()
    token = create_session_token(user.id)
    resp = _redirect_msg("/documents", "Workspace created! Upload PDF, DOCX, MD, or TXT files to start querying.", "success")
    resp.set_cookie(settings.session_cookie_name, token, httponly=True, samesite="lax", secure=settings.session_cookie_secure, max_age=settings.session_max_age_seconds)
    return resp


@router.post("/logout")
def logout():
    resp = _redirect_msg("/", "Signed out securely.", "info")
    resp.delete_cookie(settings.session_cookie_name)
    return resp


# ------------------------------------------------------------------
# Copilot Q&A Studio
# ------------------------------------------------------------------
@router.get("/copilot", response_class=HTMLResponse)
def copilot_page(request: Request, collection_id: int | None = Query(default=None), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user

    collections = list(db.scalars(select(Collection).where(Collection.owner_id == user.id).order_by(Collection.name)).all())
    active_col = next((c for c in collections if c.id == collection_id), None) or (collections[0] if collections else None)
    docs_count = 0
    chunks_count = 0
    recent_queries: list[QueryLog] = []
    if active_col:
        docs_count = db.scalar(select(func.count(Document.id)).where(Document.collection_id == active_col.id)) or 0
        chunks_count = db.scalar(select(func.count(Chunk.id)).join(Document).where(Document.collection_id == active_col.id)) or 0
        recent_queries = list(
            db.scalars(
                select(QueryLog).where(QueryLog.collection_id == active_col.id).order_by(desc(QueryLog.created_at), desc(QueryLog.id)).limit(5)
            ).all()
        )

    starter_prompts = [
        "How many approvals are required on a pull request before merging to main?",
        "What are the PostgreSQL backup RPO and RTO disaster recovery targets?",
        "What is the SLA to patch critical CVSS 9.0 security vulnerabilities?",
        "How are API keys and user passwords hashed securely?",
        "What is the office cafeteria menu on Fridays?",  # abstention trap demo!
    ]

    return _render(
        request,
        "copilot.html",
        {
            "active_page": "copilot",
            "collections": collections,
            "active_col": active_col,
            "docs_count": docs_count,
            "chunks_count": chunks_count,
            "recent_queries": recent_queries,
            "starter_prompts": starter_prompts,
        },
        user=user,
    )


# ------------------------------------------------------------------
# Document Manager & Chunk Inspector
# ------------------------------------------------------------------
@router.get("/documents", response_class=HTMLResponse)
def documents_page(request: Request, collection_id: int | None = Query(default=None), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user

    collections = list(db.scalars(select(Collection).where(Collection.owner_id == user.id).order_by(Collection.name)).all())
    active_col = next((c for c in collections if c.id == collection_id), None) or (collections[0] if collections else None)
    docs: list[Document] = []
    if active_col:
        docs = list(db.scalars(select(Document).where(Document.collection_id == active_col.id).order_by(desc(Document.uploaded_at))).all())
    return _render(
        request,
        "documents.html",
        {"active_page": "documents", "collections": collections, "active_col": active_col, "docs": docs},
        user=user,
    )


@router.post("/collections")
def create_collection(
    request: Request,
    name: str = Form(...),
    description: str = Form(default=""),
    csrf_token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/documents", "Invalid CSRF token.", "danger")
    clean = name.strip()[:140]
    if len(clean) < 2:
        return _redirect_msg("/documents", "Collection name must be at least 2 characters.", "danger")
    if db.scalars(select(Collection).where(Collection.owner_id == user.id, Collection.name == clean)).first():
        return _redirect_msg("/documents", f"Collection '{clean}' already exists.", "warning")
    col = Collection(owner_id=user.id, name=clean, description=description.strip()[:300] or None)
    db.add(col)
    db.flush()
    return _redirect_msg(f"/documents?collection_id={col.id}", f"Created collection '{clean}'.", "success")


@router.post("/documents/upload")
async def upload_document(
    request: Request,
    collection_id: int = Form(...),
    doc_file: UploadFile = File(...),
    csrf_token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/documents", "Invalid CSRF token.", "danger")

    col = db.scalars(select(Collection).where(Collection.id == collection_id, Collection.owner_id == user.id)).first()
    if col is None:
        return _redirect_msg("/documents", "Collection not found.", "danger")

    filename = Path(doc_file.filename or "document.txt").name
    if not is_supported_extension(filename):
        return _redirect_msg(f"/documents?collection_id={col.id}", "Unsupported file type. Upload PDF, DOCX, MD, or TXT.", "danger")

    raw = await doc_file.read()
    if len(raw) == 0:
        return _redirect_msg(f"/documents?collection_id={col.id}", "File is empty.", "danger")
    if len(raw) > settings.max_upload_bytes:
        return _redirect_msg(f"/documents?collection_id={col.id}", "File exceeds the 10 MB limit.", "danger")

    digest = sha256_bytes(raw)
    dup = db.scalars(select(Document).where(Document.collection_id == col.id, Document.content_hash == digest)).first()
    if dup is not None:
        return _redirect_msg(f"/documents?collection_id={col.id}", f"Duplicate skipped: identical content already indexed as '{dup.filename}'.", "warning")

    try:
        pages = extract_pages(filename, raw)
        chunks, total_words = chunk_pages(
            pages,
            chunk_size_words=settings.chunk_size_words,
            chunk_overlap_words=settings.chunk_overlap_words,
        )
    except Exception as exc:
        return _redirect_msg(f"/documents?collection_id={col.id}", f"Failed to parse document: {exc}", "danger")

    doc = Document(
        collection_id=col.id,
        filename=filename,
        file_type=Path(filename).suffix.lower().lstrip("."),
        content_hash=digest,
        size_bytes=len(raw),
        page_count=len(pages),
        word_count=total_words,
        chunk_count=len(chunks),
    )
    db.add(doc)
    db.flush()
    for ch in chunks:
        db.add(Chunk(document_id=doc.id, **ch))
    db.flush()

    request.app.state.index_cache.invalidate(col.id)
    return _redirect_msg(
        f"/documents?collection_id={col.id}",
        f"Indexed '{filename}' into {len(chunks)} chunks across {len(pages)} page(s). Hybrid index updated!",
        "success",
    )


@router.get("/documents/{doc_id}/chunks", response_class=HTMLResponse)
def document_chunks(request: Request, doc_id: int, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    doc = db.scalars(
        select(Document)
        .options(joinedload(Document.collection), joinedload(Document.chunks))
        .join(Collection, Document.collection_id == Collection.id)
        .where(Document.id == doc_id, Collection.owner_id == user.id)
    ).unique().first()
    if doc is None:
        return _render(request, "error.html", {"code": 404, "title": "Document Not Found", "message": "Requested document does not exist."}, user=user, status_code=404)
    chunks = sorted(doc.chunks, key=lambda c: c.chunk_index)
    return _render(request, "chunks.html", {"active_page": "documents", "doc": doc, "chunks": chunks}, user=user)


@router.post("/documents/{doc_id}/delete")
def delete_document(request: Request, doc_id: int, csrf_token: str = Form(default=""), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/documents", "Invalid CSRF token.", "danger")
    doc = db.scalars(
        select(Document)
        .join(Collection, Document.collection_id == Collection.id)
        .where(Document.id == doc_id, Collection.owner_id == user.id)
    ).first()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    col_id = doc.collection_id
    name = doc.filename
    db.delete(doc)
    request.app.state.index_cache.invalidate(col_id)
    return _redirect_msg(f"/documents?collection_id={col_id}", f"Deleted '{name}' and rebuilt index.", "info")


# ------------------------------------------------------------------
# Query History & Evaluation Lab
# ------------------------------------------------------------------
@router.get("/history", response_class=HTMLResponse)
def history_page(request: Request, db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    rows = list(
        db.scalars(
            select(QueryLog)
            .options(joinedload(QueryLog.collection))
            .join(Collection, QueryLog.collection_id == Collection.id)
            .where(Collection.owner_id == user.id)
            .order_by(desc(QueryLog.created_at), desc(QueryLog.id))
            .limit(50)
        ).all()
    )
    return _render(request, "history.html", {"active_page": "history", "queries": rows}, user=user)


@router.get("/evaluation", response_class=HTMLResponse)
def evaluation_page(request: Request, collection_id: int | None = Query(default=None), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user

    collections = list(db.scalars(select(Collection).where(Collection.owner_id == user.id).order_by(Collection.name)).all())
    active_col = next((c for c in collections if c.id == collection_id), None) or (collections[0] if collections else None)

    latest_runs: list[dict] = []
    details_by_mode: dict[str, list[dict]] = {}
    cases: list[EvalCase] = []
    docs: list[Document] = []

    if active_col:
        cases = list(db.scalars(select(EvalCase).where(EvalCase.collection_id == active_col.id).order_by(EvalCase.id)).all())
        docs = list(db.scalars(select(Document).where(Document.collection_id == active_col.id).order_by(Document.filename)).all())
        seen_modes: set[str] = set()
        for r in db.scalars(select(EvalRun).where(EvalRun.collection_id == active_col.id).order_by(desc(EvalRun.ran_at), desc(EvalRun.id))).all():
            if r.mode not in seen_modes:
                seen_modes.add(r.mode)
                latest_runs.append(
                    {
                        "mode": r.mode,
                        "total_cases": r.total_cases,
                        "hit_at_1": r.hit_at_1,
                        "hit_at_3": r.hit_at_3,
                        "hit_at_5": r.hit_at_5,
                        "mrr": r.mrr,
                        "ndcg_at_5": r.ndcg_at_5,
                        "abstention_accuracy": r.abstention_accuracy,
                        "avg_latency_ms": r.avg_latency_ms,
                        "ran_at": r.ran_at.isoformat(),
                    }
                )
                details_by_mode[r.mode] = json.loads(r.details_json or "[]")
        order = {"bm25": 0, "dense": 1, "hybrid_rrf": 2}
        latest_runs.sort(key=lambda item: order.get(item["mode"], 9))

    return _render(
        request,
        "evaluation.html",
        {
            "active_page": "evaluation",
            "collections": collections,
            "active_col": active_col,
            "latest_runs": latest_runs,
            "hybrid_details": details_by_mode.get("hybrid_rrf", []),
            "cases": cases,
            "docs": docs,
        },
        user=user,
    )


@router.post("/evaluation/run")
def run_eval_form(request: Request, collection_id: int = Form(...), csrf_token: str = Form(default=""), db: Session = Depends(get_db)):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/evaluation", "Invalid CSRF token.", "danger")
    col = db.scalars(select(Collection).where(Collection.id == collection_id, Collection.owner_id == user.id)).first()
    if col is None:
        return _redirect_msg("/evaluation", "Collection not found.", "danger")
    cases = db.scalars(select(EvalCase).where(EvalCase.collection_id == col.id)).all()
    if not cases:
        return _redirect_msg(f"/evaluation?collection_id={col.id}", "Add at least one evaluation case first.", "warning")

    chunks = load_collection_chunk_dicts(db, col.id)
    retriever = request.app.state.index_cache.get_or_build(col.id, chunks)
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
    return _redirect_msg(f"/evaluation?collection_id={col.id}", f"Benchmarked BM25, Dense Vector & Hybrid RRF across {len(cases)} test cases.", "success")


@router.post("/evaluation/cases")
def add_eval_case_form(
    request: Request,
    collection_id: int = Form(...),
    question: str = Form(...),
    expected_doc_filename: str = Form(default=""),
    expected_keywords: str = Form(default=""),
    is_unanswerable: str = Form(default=""),
    csrf_token: str = Form(default=""),
    db: Session = Depends(get_db),
):
    user = _require_user(request, db)
    if isinstance(user, RedirectResponse):
        return user
    if not verify_csrf(request, csrf_token):
        return _redirect_msg("/evaluation", "Invalid CSRF token.", "danger")
    col = db.scalars(select(Collection).where(Collection.id == collection_id, Collection.owner_id == user.id)).first()
    if col is None:
        return _redirect_msg("/evaluation", "Collection not found.", "danger")
    kws = [k.strip() for k in expected_keywords.split(",") if k.strip()]
    db.add(
        EvalCase(
            collection_id=col.id,
            question=question.strip()[:600],
            expected_doc_filename=expected_doc_filename.strip() or None,
            expected_keywords_json=json.dumps(kws),
            is_unanswerable=(is_unanswerable == "on"),
        )
    )
    return _redirect_msg(f"/evaluation?collection_id={col.id}", "Added gold evaluation test case.", "success")
