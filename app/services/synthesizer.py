"""Grounded answer synthesizer with inline citations, faithfulness scoring & abstention guardrails."""

from __future__ import annotations

import logging
import re

import httpx

from app.config import settings
from app.services.retriever import tokenize_terms

logger = logging.getLogger(__name__)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    parts = [p.strip() for p in _SENT_SPLIT_RE.split(clean) if len(p.strip()) >= 20]
    return parts if parts else ([clean] if clean else [])


def _compute_grounding_score(answer: str, evidence_texts: list[str]) -> float:
    """Estimate % of content tokens in the generated answer grounded directly in retrieved chunks."""
    # Remove bracketed citations [1] before checking grounding
    clean_ans = re.sub(r"\[\d+\]", " ", answer)
    ans_tokens = tokenize_terms(clean_ans)
    if not ans_tokens:
        return 0.0
    ev_vocab = set(tokenize_terms(" ".join(evidence_texts)))
    grounded = sum(1 for t in ans_tokens if t in ev_vocab)
    return round(min(100.0, (grounded / len(ans_tokens)) * 100.0), 1)


def _try_ollama_synthesis(question: str, citations: list[dict]) -> str | None:
    """Optionally call a local Ollama server when OLLAMA_URL is configured."""
    if not settings.ollama_url:
        return None
    context_block = "\n\n".join(
        f"[{c['ref_id']}] ({c['filename']}, p.{c['page_number']}, {c['section_heading']}): {c['text']}"
        for c in citations
    )
    prompt = (
        "Answer the question strictly using the provided numbered sources. "
        "Cite facts inline with [1], [2], etc. If the sources lack the answer, say so clearly.\n\n"
        f"Sources:\n{context_block}\n\nQuestion: {question}\nAnswer:"
    )
    try:
        endpoint = f"{settings.ollama_url.rstrip('/')}/api/generate"
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                endpoint,
                json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            )
            if resp.status_code == 200:
                text = (resp.json().get("response") or "").strip()
                if text:
                    return text
    except Exception as exc:
        logger.warning("Local Ollama call unavailable, using extractive synthesizer: %s", exc)
    return None


def synthesize_grounded_answer(
    question: str,
    retrieved: list[dict],
    *,
    abstention_threshold: float | None = None,
) -> dict:
    """Synthesize a cited answer or abstain cleanly if evidence is insufficient."""
    threshold = settings.abstention_threshold if abstention_threshold is None else abstention_threshold

    if not retrieved:
        return {
            "answer": (
                "I could not find any indexed documents matching this question. "
                "Upload relevant PDF, DOCX, Markdown, or TXT files first."
            ),
            "citations": [],
            "grounding_score": 100.0,
            "confidence_score": 0.0,
            "abstained": True,
            "synthesizer_backend": "guardrail",
        }

    top = retrieved[0]
    q_terms = set(tokenize_terms(question))
    bm25_strength = min(1.0, top["bm25_raw"] / 8.0)
    evidence_strength = 0.45 * top["dense_score"] + 0.35 * top["coverage"] + 0.20 * bm25_strength
    confidence = round(min(100.0, evidence_strength * 100.0), 1)

    # Abstention guardrail: require both combined evidence strength AND minimum term coverage
    # so a single colliding generic word (e.g. "budget" in "latency budget") cannot trigger hallucination.
    if evidence_strength < threshold or top["coverage"] < 0.28 or (top["dense_score"] < 0.22 and top["coverage"] < 0.40):
        citations = [
            {
                "ref_id": idx,
                "chunk_id": item["chunk_id"],
                "document_id": item["document_id"],
                "filename": item["filename"],
                "page_number": item["page_number"],
                "section_heading": item["section_heading"],
                "snippet": item["text"][:260] + ("..." if len(item["text"]) > 260 else ""),
                "bm25_score": item["bm25_score"],
                "dense_score": item["dense_score"],
                "rrf_score": item["rrf_score"],
                "rerank_score": item["rerank_score"],
            }
            for idx, item in enumerate(retrieved[:3], start=1)
        ]
        return {
            "answer": (
                "Insufficient supporting evidence found in the current knowledge base to answer "
                "this question reliably. Rather than guessing, CiteVault abstained "
                f"(top evidence strength: {confidence:.1f}%, threshold: {threshold*100:.0f}%)."
            ),
            "citations": citations,
            "grounding_score": 100.0,
            "confidence_score": confidence,
            "abstained": True,
            "synthesizer_backend": "abstention_guardrail",
        }

    citations = [
        {
            "ref_id": idx,
            "chunk_id": item["chunk_id"],
            "document_id": item["document_id"],
            "filename": item["filename"],
            "page_number": item["page_number"],
            "section_heading": item["section_heading"],
            "text": item["text"],
            "snippet": item["text"][:280] + ("..." if len(item["text"]) > 280 else ""),
            "bm25_score": item["bm25_score"],
            "dense_score": item["dense_score"],
            "rrf_score": item["rrf_score"],
            "rerank_score": item["rerank_score"],
        }
        for idx, item in enumerate(retrieved, start=1)
    ]

    # Try optional local Ollama LLM first if explicitly configured
    ollama_answer = _try_ollama_synthesis(question, citations)
    if ollama_answer:
        grounding = _compute_grounding_score(ollama_answer, [c["text"] for c in citations])
        for c in citations:
            c.pop("text", None)
        return {
            "answer": ollama_answer,
            "citations": citations,
            "grounding_score": grounding,
            "confidence_score": confidence,
            "abstained": False,
            "synthesizer_backend": f"ollama:{settings.ollama_model}",
        }

    # Built-in Grounded Extractive Sentence Synthesizer (100% local & deterministic)
    candidate_sents: list[tuple[float, int, str, set[str]]] = []
    for c in citations[:4]:
        for sent in _split_sentences(c["text"]):
            s_terms = set(tokenize_terms(sent))
            if not s_terms or not q_terms:
                continue
            overlap = len(q_terms & s_terms) / len(q_terms)
            density = len(q_terms & s_terms) / max(1.0, len(s_terms) ** 0.45)
            score = 0.55 * overlap + 0.30 * c["rerank_score"] + 0.15 * min(1.0, density)
            if overlap > 0 or c["ref_id"] == 1:
                candidate_sents.append((score, c["ref_id"], sent, s_terms))

    candidate_sents.sort(key=lambda x: -x[0])

    # MMR-like redundancy pruning to select 2–4 crisp non-overlapping supporting sentences
    selected: list[tuple[int, str]] = []
    selected_token_sets: list[set[str]] = []
    for _score, ref_id, sent, s_terms in candidate_sents:
        if len(selected) >= 3:
            break
        redundant = any(
            (len(s_terms & prev) / max(1, len(s_terms | prev))) > 0.62
            for prev in selected_token_sets
        )
        if not redundant:
            selected.append((ref_id, sent))
            selected_token_sets.append(s_terms)

    if selected:
        answer_lines = [f"{sent.rstrip('.')} [{ref_id}]." for ref_id, sent in selected]
        answer = " ".join(answer_lines)
    else:
        answer = f"{citations[0]['snippet']} [1]"

    grounding = _compute_grounding_score(answer, [c["text"] for c in citations])
    for c in citations:
        c.pop("text", None)

    return {
        "answer": answer,
        "citations": citations,
        "grounding_score": grounding,
        "confidence_score": confidence,
        "abstained": False,
        "synthesizer_backend": "extractive_grounded",
    }
