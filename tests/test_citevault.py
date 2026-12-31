"""Unit, RAG retrieval benchmark, abstention guardrail, and FastAPI end-to-end tests."""

from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import create_app
from app.services.chunker import chunk_pages, extract_pages, sha256_bytes
from app.services.evaluator import run_retrieval_benchmark
from app.services.retriever import HybridRetriever
from app.services.sample_kb import DEFAULT_EVAL_CASES, ensure_sample_pdf
from app.services.synthesizer import synthesize_grounded_answer


def _extract_csrf(html: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert m, "CSRF token missing"
    return m.group(1)


@pytest.fixture(scope="module")
def client_and_app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("citevault")
    app = create_app(database_url=f"sqlite:///{(tmp / 'cv.db').as_posix()}", seed_demo=True)
    with TestClient(app) as client:
        yield client, app


def test_chunker_pdf_md_txt_and_hybrid_benchmark():
    pdf_path = ensure_sample_pdf(ROOT / "samples")
    all_chunks = []
    cid = 1
    for fname in ("engineering_handbook.md", "cloud_architecture_guide.txt", pdf_path.name):
        raw = (ROOT / "samples" / fname).read_bytes()
        pages = extract_pages(fname, raw)
        chunks, words = chunk_pages(pages, chunk_size_words=115, chunk_overlap_words=25)
        assert words >= 200 and len(chunks) >= 3
        for ch in chunks:
            all_chunks.append({"id": cid, "document_id": 1, "filename": fname, **ch})
            cid += 1

    retriever = HybridRetriever(all_chunks)
    bench = run_retrieval_benchmark(retriever, DEFAULT_EVAL_CASES)
    assert len(bench) == 3
    hybrid = next(r for r in bench if r["mode"] == "hybrid_rrf")
    assert hybrid["hit_at_3"] >= 0.85
    assert hybrid["mrr"] >= 0.75
    assert hybrid["abstention_accuracy"] >= 0.66

    # Explicit answerable query produces inline citations & high grounding
    hits = retriever.search("What is the SLA to patch critical CVSS 9.0 security vulnerabilities?", mode="hybrid_rrf", top_k=5)
    ans = synthesize_grounded_answer("What is the SLA to patch critical CVSS 9.0 security vulnerabilities?", hits)
    assert not ans["abstained"]
    assert "24 hours" in ans["answer"]
    assert "[1]" in ans["answer"]
    assert ans["grounding_score"] >= 80.0

    # Explicit out-of-domain trap abstains instead of hallucinating
    trap_hits = retriever.search("What is the CEO's favorite hiking trail in Patagonia?", mode="hybrid_rrf", top_k=5)
    trap_ans = synthesize_grounded_answer("What is the CEO's favorite hiking trail in Patagonia?", trap_hits)
    assert trap_ans["abstained"] is True


def test_end_to_end_rag_platform(client_and_app):
    client, _app = client_and_app

    assert client.get("/").status_code == 200
    assert client.get("/docs").status_code == 200
    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok"
    assert health["documents"] == 3
    assert health["chunks"] >= 10

    # Auth required on query API
    assert client.post("/api/v1/query", json={"collection_id": 1, "question": "hello"}).status_code == 401

    # Sign in as seeded demo user
    csrf = _extract_csrf(client.get("/login").text)
    resp = client.post(
        "/login",
        data={"email": "demo@citevault.local", "password": "DemoUser123!", "csrf_token": csrf},
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert "Grounded Q&amp;A Studio" in resp.text or "CiteVault" in resp.text

    # Query answerable + trap through REST API
    ans = client.post(
        "/api/v1/query",
        json={"collection_id": 1, "question": "How many approvals are required on a pull request?", "mode": "hybrid_rrf", "top_k": 5},
    ).json()
    assert not ans["abstained"]
    assert ans["grounding_score"] >= 75.0
    assert len(ans["citations"]) >= 1
    qid = ans["query_id"]

    # Record thumbs-up feedback
    fb = client.post(f"/api/v1/queries/{qid}/feedback", json={"feedback": 1})
    assert fb.status_code == 200 and fb.json()["feedback"] == 1

    # Upload a brand-new custom Markdown document + verify duplicate SHA-256 rejection
    doc_bytes = b"# Refund Policy\n\nCustomers may request a full refund within 14 calendar days of purchase if usage is under 500 API requests.\n"
    docs_csrf = _extract_csrf(client.get("/documents").text)
    up1 = client.post(
        "/documents/upload",
        data={"collection_id": "1", "csrf_token": docs_csrf},
        files={"doc_file": ("refund_policy.md", io.BytesIO(doc_bytes), "text/markdown")},
        follow_redirects=True,
    )
    assert up1.status_code == 200 and "Indexed" in up1.text

    up_dup = client.post(
        "/documents/upload",
        data={"collection_id": "1", "csrf_token": _extract_csrf(up1.text)},
        files={"doc_file": ("refund_policy_copy.md", io.BytesIO(doc_bytes), "text/markdown")},
        follow_redirects=True,
    )
    assert up_dup.status_code == 200 and "Duplicate skipped" in up_dup.text

    # Query newly indexed doc immediately (cache invalidation check!)
    refund_ans = client.post(
        "/api/v1/query",
        json={"collection_id": 1, "question": "How many days do customers have to request a full refund?", "mode": "hybrid_rrf", "top_k": 3},
    ).json()
    assert not refund_ans["abstained"]
    assert "14" in refund_ans["answer"]
    assert refund_ans["citations"][0]["filename"] == "refund_policy.md"

    # Evaluation API & pages
    assert client.get("/evaluation").status_code == 200
    assert client.get("/history").status_code == 200
    eval_summary = client.get("/api/v1/collections/1/eval-summary").json()
    assert len(eval_summary["modes"]) == 3
