"""Hybrid retrieval engine: BM25 Okapi + Dense TF-IDF/LSA Vector Search + RRF + Reranker."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:['\-][a-zA-Z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could", "did",
        "do", "does", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is", "it",
        "its", "may", "must", "not", "of", "on", "or", "our", "should", "so", "such", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "to", "use", "used",
        "using", "was", "we", "were", "what", "when", "where", "which", "who", "will", "with",
        "would", "you", "your",
    }
)


def tokenize_terms(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class BM25Index:
    """Pure-Python BM25 Okapi sparse lexical retriever."""

    def __init__(self, corpus_texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs_tokens = [tokenize_terms(t) for t in corpus_texts]
        self.n_docs = len(self.docs_tokens)
        self.doc_lens = np.array([len(d) for d in self.docs_tokens], dtype=float)
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs > 0 else 1.0
        self.term_freqs = [Counter(d) for d in self.docs_tokens]

        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            for term in tf.keys():
                df[term] += 1

        self.idf: dict[str, float] = {
            term: math.log(((self.n_docs - freq + 0.5) / (freq + 0.5)) + 1.0)
            for term, freq in df.items()
        }

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=float)
        if self.n_docs == 0:
            return scores
        q_terms = tokenize_terms(query)
        if not q_terms:
            return scores
        for i in range(self.n_docs):
            tf = self.term_freqs[i]
            dl = self.doc_lens[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avgdl)))
            s = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f > 0:
                    s += self.idf.get(term, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_norm)
            scores[i] = s
        return scores


class DenseLSAIndex:
    """Local dense semantic vector index using TF-IDF + TruncatedSVD (LSA) + Cosine Similarity."""

    def __init__(self, corpus_texts: list[str], max_dim: int = 96) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english",
            min_df=1,
        )
        self.svd: TruncatedSVD | None = None
        self.doc_embeddings: np.ndarray = np.empty((0, 0), dtype=float)
        self.tfidf_matrix = None
        self.n_docs = len(corpus_texts)

        if self.n_docs == 0:
            return

        tfidf = self.vectorizer.fit_transform(corpus_texts)
        self.tfidf_matrix = tfidf
        n_features = tfidf.shape[1]

        # Adapt SVD dimensionality cleanly for small or large collections
        if self.n_docs >= 4 and n_features >= 4:
            n_comp = max(2, min(max_dim, self.n_docs - 1, n_features - 1))
            self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self.svd.fit_transform(tfidf)
            self.doc_embeddings = normalize(dense, norm="l2")
        else:
            self.doc_embeddings = normalize(tfidf.toarray(), norm="l2")

    def score(self, query: str) -> np.ndarray:
        if self.n_docs == 0:
            return np.zeros(0, dtype=float)
        q_tfidf = self.vectorizer.transform([query])
        if q_tfidf.nnz == 0:
            return np.zeros(self.n_docs, dtype=float)
        if self.svd is not None:
            q_dense = normalize(self.svd.transform(q_tfidf), norm="l2")
            lsa_sims = (self.doc_embeddings @ q_dense.T).ravel()
            # Blend 60% dense LSA semantics + 40% exact sparse cosine for sharper precision
            raw_sims = (self.tfidf_matrix @ q_tfidf.T).toarray().ravel()
            blended = 0.60 * np.clip(lsa_sims, 0.0, 1.0) + 0.40 * np.clip(raw_sims, 0.0, 1.0)
            return np.clip(blended, 0.0, 1.0)
        q_dense = normalize(q_tfidf.toarray(), norm="l2")
        return np.clip((self.doc_embeddings @ q_dense.T).ravel(), 0.0, 1.0)


class HybridRetriever:
    """Fuses BM25 Okapi and Dense LSA vector rankings via RRF (k=60) + precision reranking."""

    def __init__(self, chunk_records: list[dict], rrf_k: int = 60) -> None:
        self.chunks = chunk_records
        self.rrf_k = rrf_k
        corpus = [
            f"{c.get('section_heading') or ''} {c.get('text', '')}".strip()
            for c in chunk_records
        ]
        self.bm25 = BM25Index(corpus)
        self.dense = DenseLSAIndex(corpus)

    def search(self, query: str, *, mode: str = "hybrid_rrf", top_k: int = 5) -> list[dict]:
        n = len(self.chunks)
        if n == 0 or not query.strip():
            return []

        bm25_scores = self.bm25.score(query)
        dense_scores = self.dense.score(query)

        bm25_max = float(np.max(bm25_scores)) if n else 0.0
        bm25_norm = bm25_scores / bm25_max if bm25_max > 0 else np.zeros(n, dtype=float)

        bm25_order = np.argsort(-bm25_scores)
        dense_order = np.argsort(-dense_scores)

        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_order, start=1)}
        dense_ranks = {int(idx): rank for rank, idx in enumerate(dense_order, start=1)}

        rrf_scores = np.array(
            [
                (1.0 / (self.rrf_k + bm25_ranks[i])) + (1.0 / (self.rrf_k + dense_ranks[i]))
                for i in range(n)
            ],
            dtype=float,
        )
        rrf_max = float(np.max(rrf_scores)) if n else 1.0

        q_terms = tokenize_terms(query)
        q_set = set(q_terms)
        q_lower = query.lower().strip()

        scored_items: list[dict] = []
        for i, chunk in enumerate(self.chunks):
            heading = (chunk.get("section_heading") or "").lower()
            text_low = chunk.get("text", "").lower()
            combined_tokens = set(tokenize_terms(f"{heading} {text_low}"))

            coverage = len(q_set & combined_tokens) / len(q_set) if q_set else 0.0
            heading_hit = len(q_set & set(tokenize_terms(heading))) / len(q_set) if q_set else 0.0
            phrase_bonus = 0.14 if len(q_lower) >= 6 and q_lower in text_low else 0.0

            # Final score depends cleanly on selected mode
            if mode == "bm25":
                final_score = float(bm25_norm[i])
            elif mode == "dense":
                final_score = float(dense_scores[i])
            else:
                # Hybrid RRF + precision cross-feature reranker
                rrf_norm = float(rrf_scores[i] / rrf_max) if rrf_max > 0 else 0.0
                final_score = float(
                    np.clip(
                        0.36 * rrf_norm
                        + 0.28 * float(dense_scores[i])
                        + 0.20 * float(bm25_norm[i])
                        + 0.16 * coverage
                        + 0.08 * heading_hit
                        + phrase_bonus,
                        0.0,
                        1.0,
                    )
                )

            scored_items.append(
                {
                    "chunk_id": chunk["id"],
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "page_number": chunk["page_number"],
                    "section_heading": chunk.get("section_heading"),
                    "text": chunk["text"],
                    "bm25_raw": round(float(bm25_scores[i]), 3),
                    "bm25_score": round(float(bm25_norm[i]), 4),
                    "dense_score": round(float(dense_scores[i]), 4),
                    "rrf_score": round(float(rrf_scores[i]), 5),
                    "rerank_score": round(final_score, 4),
                    "coverage": round(coverage, 4),
                }
            )

        scored_items.sort(key=lambda item: (-item["rerank_score"], -item["dense_score"], -item["bm25_raw"]))
        return scored_items[:top_k]


class CollectionIndexCache:
    """Thread-safe-enough in-memory cache mapping collection_id -> (signature, HybridRetriever)."""

    def __init__(self) -> None:
        self._cache: dict[int, tuple[tuple[int, int], HybridRetriever]] = {}

    def get_or_build(self, collection_id: int, chunk_records: list[dict]) -> HybridRetriever:
        signature = (len(chunk_records), sum(c["id"] for c in chunk_records))
        cached = self._cache.get(collection_id)
        if cached is not None and cached[0] == signature:
            return cached[1]
        retriever = HybridRetriever(chunk_records)
        self._cache[collection_id] = (signature, retriever)
        return retriever

    def invalidate(self, collection_id: int) -> None:
        self._cache.pop(collection_id, None)
