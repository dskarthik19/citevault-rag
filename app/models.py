"""Normalized SQLAlchemy 2.0 ORM schema (7 relational tables)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """1. users — authenticated workspace owners."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(String(140), nullable=False)
    email: Mapped[str] = mapped_column(String(190), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    collections: Mapped[list[Collection]] = relationship(back_populates="owner", cascade="all, delete-orphan")


class Collection(Base):
    """2. collections — isolated document knowledge bases."""

    __tablename__ = "collections"
    __table_args__ = (UniqueConstraint("owner_id", "name", name="uq_owner_collection"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(140), nullable=False)
    description: Mapped[str | None] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    owner: Mapped[User] = relationship(back_populates="collections")
    documents: Mapped[list[Document]] = relationship(back_populates="collection", cascade="all, delete-orphan")
    queries: Mapped[list[QueryLog]] = relationship(back_populates="collection", cascade="all, delete-orphan")
    eval_cases: Mapped[list[EvalCase]] = relationship(back_populates="collection", cascade="all, delete-orphan")
    eval_runs: Mapped[list[EvalRun]] = relationship(back_populates="collection", cascade="all, delete-orphan")


class Document(Base):
    """3. documents — uploaded knowledge base sources with SHA-256 deduplication."""

    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("collection_id", "content_hash", name="uq_collection_doc_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collection_id: Mapped[int] = mapped_column(ForeignKey("collections.id", ondelete="CASCADE"), nullable=False, index=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_type: Mapped[str] = mapped_column(String(20), nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    collection: Mapped[Collection] = relationship(back_populates="documents")
    chunks: Mapped[list[Chunk]] = relationship(back_populates="document", cascade="all, delete-orphan")


class Chunk(Base):
    """4. chunks — page- and section-tracked text segments indexed by BM25 + LSA."""

    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    section_heading: Mapped[str | None] = mapped_column(String(200))
    text: Mapped[str] = mapped_column(Text, nullable=False)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    document: Mapped[Document] = relationship(back_populates="chunks")


class QueryLog(Base):
    """5. queries — persisted RAG Q&A audit history with citations, grounding, and feedback."""

    __tablename__ = "queries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collection_id: Mapped[int] = mapped_column(ForeignKey("collections.id", ondelete="CASCADE"), nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    retrieval_mode: Mapped[str] = mapped_column(String(30), nullable=False, default="hybrid_rrf")
    synthesizer_backend: Mapped[str] = mapped_column(String(40), nullable=False, default="extractive")
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    grounding_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    abstained: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    citations_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    feedback: Mapped[int | None] = mapped_column(Integer)  # +1 helpful, -1 unhelpful
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow, index=True)

    collection: Mapped[Collection] = relationship(back_populates="queries")


class EvalCase(Base):
    """6. eval_cases — labeled gold Q&A pairs and unanswerable hallucination traps."""

    __tablename__ = "eval_cases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collection_id: Mapped[int] = mapped_column(ForeignKey("collections.id", ondelete="CASCADE"), nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    expected_doc_filename: Mapped[str | None] = mapped_column(String(255))
    expected_keywords_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    is_unanswerable: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow)

    collection: Mapped[Collection] = relationship(back_populates="eval_cases")


class EvalRun(Base):
    """7. eval_runs — benchmark history comparing BM25 vs Dense Vector vs Hybrid RRF."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    collection_id: Mapped[int] = mapped_column(ForeignKey("collections.id", ondelete="CASCADE"), nullable=False, index=True)
    mode: Mapped[str] = mapped_column(String(40), nullable=False)
    total_cases: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    hit_at_1: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    hit_at_3: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    hit_at_5: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    mrr: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ndcg_at_5: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    abstention_accuracy: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    avg_latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    ran_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=utcnow, index=True)

    collection: Mapped[Collection] = relationship(back_populates="eval_runs")
