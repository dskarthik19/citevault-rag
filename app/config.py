"""Application settings via Pydantic Settings."""

from __future__ import annotations

import secrets
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), env_file_encoding="utf-8", extra="ignore")

    app_name: str = "CiteVault RAG"
    app_version: str = "1.0.0"
    env: str = "development"
    secret_key: str = Field(default_factory=lambda: secrets.token_hex(32))
    session_cookie_name: str = "citevault_session"
    session_cookie_secure: bool = False
    session_max_age_seconds: int = 60 * 60 * 12

    database_url: str = f"sqlite:///{(BASE_DIR / 'citevault.db').as_posix()}"
    uploads_dir: str = str(BASE_DIR / "uploads")
    samples_dir: str = str(BASE_DIR / "samples")
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB

    chunk_size_words: int = 115
    chunk_overlap_words: int = 25
    default_top_k: int = 5
    abstention_threshold: float = 0.22
    seed_demo_data: bool = True

    ollama_url: str = ""
    ollama_model: str = "llama3.2"

    @property
    def db_dialect_label(self) -> str:
        low = self.database_url.lower()
        if low.startswith("postgresql"):
            return "PostgreSQL"
        if low.startswith("mysql"):
            return "MySQL"
        return "SQLite"


settings = Settings()
