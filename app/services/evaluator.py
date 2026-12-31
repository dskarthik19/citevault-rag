"""RAG retrieval benchmark evaluator computing Hit@1/3/5, MRR, NDCG@5 & Abstention Accuracy."""

from __future__ import annotations

import json
import math
import time

from app.services.retriever import HybridRetriever
from app.services.synthesizer import synthesize_grounded_answer


def _is_relevant_hit(item: dict, expected_doc: str | None, expected_keywords: list[str]) -> bool:
    doc_match = True
    if expected_doc:
        doc_match = item["filename"].lower() == expected_doc.lower()
    if not expected_keywords:
        return doc_match
    blob = f"{item.get('section_heading') or ''} {item.get('text', '')}".lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in blob)
    kw_match = hits >= max(1, math.ceil(len(expected_keywords) * 0.5))
    return doc_match and kw_match


def run_retrieval_benchmark(
    retriever: HybridRetriever,
    eval_cases: list[dict],
    *,
    modes: tuple[str, ...] = ("bm25", "dense", "hybrid_rrf"),
) -> list[dict]:
    """Compare sparse BM25, dense vector LSA, and hybrid RRF + reranker head-to-head."""
    results: list[dict] = []

    for mode in modes:
        answerable_total = 0
        unanswerable_total = 0
        hit1 = hit3 = hit5 = 0
        mrr_sum = 0.0
        ndcg_sum = 0.0
        abstain_correct = 0
        latencies: list[float] = []
        details: list[dict] = []

        for case in eval_cases:
            t0 = time.perf_counter()
            hits = retriever.search(case["question"], mode=mode, top_k=5)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            if case.get("is_unanswerable"):
                unanswerable_total += 1
                synth = synthesize_grounded_answer(case["question"], hits)
                passed = bool(synth["abstained"])
                if passed:
                    abstain_correct += 1
                details.append(
                    {
                        "question": case["question"],
                        "type": "unanswerable",
                        "passed": passed,
                        "abstained": synth["abstained"],
                        "top_doc": hits[0]["filename"] if hits else None,
                        "confidence": synth["confidence_score"],
                        "rank": None,
                    }
                )
                continue

            answerable_total += 1
            expected_doc = case.get("expected_doc_filename")
            expected_kws = json.loads(case["expected_keywords_json"]) if isinstance(case.get("expected_keywords_json"), str) else list(case.get("expected_keywords", []))

            first_rank = None
            for rank, item in enumerate(hits, start=1):
                if _is_relevant_hit(item, expected_doc, expected_kws):
                    first_rank = rank
                    break

            if first_rank == 1:
                hit1 += 1
            if first_rank is not None and first_rank <= 3:
                hit3 += 1
            if first_rank is not None and first_rank <= 5:
                hit5 += 1
                mrr_sum += 1.0 / first_rank
                ndcg_sum += 1.0 / math.log2(first_rank + 1.0)

            details.append(
                {
                    "question": case["question"],
                    "type": "answerable",
                    "passed": first_rank is not None and first_rank <= 3,
                    "rank": first_rank,
                    "expected_doc": expected_doc,
                    "top_doc": hits[0]["filename"] if hits else None,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

        denom = max(1, answerable_total)
        results.append(
            {
                "mode": mode,
                "total_cases": len(eval_cases),
                "hit_at_1": round(hit1 / denom, 4),
                "hit_at_3": round(hit3 / denom, 4),
                "hit_at_5": round(hit5 / denom, 4),
                "mrr": round(mrr_sum / denom, 4),
                "ndcg_at_5": round(ndcg_sum / denom, 4),
                "abstention_accuracy": round(abstain_correct / unanswerable_total, 4) if unanswerable_total else 1.0,
                "avg_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
                "details": details,
            }
        )

    return results
