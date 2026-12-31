"""One-command launcher for CiteVault RAG (FastAPI + Uvicorn)."""

from __future__ import annotations

import os

import uvicorn

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    reload_flag = os.environ.get("ENV", "development").lower() == "development"
    print(f"Starting CiteVault RAG at http://{host}:{port}  (API docs: http://{host}:{port}/docs)")
    uvicorn.run("app.main:app", host=host, port=port, reload=reload_flag)
