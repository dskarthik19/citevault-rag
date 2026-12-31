"""Multi-format document loader (.pdf, .docx, .md, .txt) and page/heading-aware chunker."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

from pypdf import PdfReader

try:
    from docx import Document as DocxDocument  # type: ignore
except ImportError:  # pragma: no cover
    DocxDocument = None

_MD_HEADING_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")
_NUM_HEADING_RE = re.compile(r"^\s*(\d+(?:\.\d+){0,2}[.)]\s+[A-Z][A-Za-z0-9 &/\-:,]{2,70})\s*$")
_ALLOWED_EXTS = {".pdf", ".docx", ".md", ".txt"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_supported_extension(filename: str) -> bool:
    return Path(filename).suffix.lower() in _ALLOWED_EXTS


def _detect_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 85:
        return None
    md = _MD_HEADING_RE.match(stripped)
    if md:
        return md.group(1).strip()
    nm = _NUM_HEADING_RE.match(stripped)
    if nm and not stripped.endswith("."):
        return nm.group(1).strip()
    if stripped.isupper() and 4 <= len(stripped) <= 60 and re.search(r"[A-Z]", stripped):
        return stripped.title()
    return None


def extract_pages(filename: str, content: bytes) -> list[tuple[int, str]]:
    """Return list of (1-indexed page_number, raw_page_text)."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF file header.")
        reader = PdfReader(io.BytesIO(content))
        pages: list[tuple[int, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx, text))
        if not pages:
            raise ValueError("No readable text found in PDF (scanned image PDFs are not supported).")
        return pages

    if ext == ".docx":
        if DocxDocument is None:
            raise RuntimeError("python-docx is not installed.")
        doc = DocxDocument(io.BytesIO(content))
        paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if not paras:
            raise ValueError("No readable text found in DOCX file.")
        # Group into ~350-word logical pages for consistent citation granularity
        pages = []
        buf: list[str] = []
        words = 0
        page_num = 1
        for p in paras:
            buf.append(p)
            words += len(p.split())
            if words >= 350:
                pages.append((page_num, "\n".join(buf)))
                page_num += 1
                buf, words = [], 0
        if buf:
            pages.append((page_num, "\n".join(buf)))
        return pages

    if ext in {".md", ".txt"}:
        decoded = content.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        if not decoded:
            raise ValueError("Uploaded text/markdown document is empty.")
        # Split on explicit form-feeds or logical markdown sections (~400 words)
        if "\f" in decoded:
            parts = [p.strip() for p in decoded.split("\f") if p.strip()]
            return [(i, p) for i, p in enumerate(parts, start=1)]
        lines = decoded.splitlines()
        pages = []
        buf = []
        words = 0
        page_num = 1
        for ln in lines:
            if words >= 380 and _detect_heading(ln):
                pages.append((page_num, "\n".join(buf).strip()))
                page_num += 1
                buf, words = [], 0
            buf.append(ln)
            words += len(ln.split())
        if buf:
            pages.append((page_num, "\n".join(buf).strip()))
        return pages

    raise ValueError(f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, MD, TXT.")


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    chunk_size_words: int = 115,
    chunk_overlap_words: int = 25,
) -> tuple[list[dict], int]:
    """Create overlapping, heading-and-page-preserving chunks. Returns (chunks, total_words)."""
    chunks: list[dict] = []
    current_heading = "Overview"
    chunk_idx = 0
    total_words = 0
    overlap = max(0, min(chunk_overlap_words, chunk_size_words // 2))

    for page_num, page_text in pages:
        # Collect structured blocks labeled with nearest section heading
        sections: list[tuple[str, list[str]]] = []
        buf_lines: list[str] = []

        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                if buf_lines:
                    sections.append((current_heading, buf_lines))
                    buf_lines = []
                continue
            heading = _detect_heading(line)
            if heading:
                if buf_lines:
                    sections.append((current_heading, buf_lines))
                    buf_lines = []
                current_heading = heading
            else:
                buf_lines.append(line)
        if buf_lines:
            sections.append((current_heading, buf_lines))

        # Flatten per-section paragraphs into sliding word chunks
        for heading, lines in sections:
            text_clean = re.sub(r"\s+", " ", " ".join(lines)).strip()
            # Clean simple markdown emphasis markers for cleaner snippets
            text_clean = text_clean.replace("**", "").replace("`", "")
            words = text_clean.split()
            if not words:
                continue
            total_words += len(words)

            step = max(1, chunk_size_words - overlap)
            if len(words) <= chunk_size_words:
                chunks.append(
                    {
                        "chunk_index": chunk_idx,
                        "page_number": page_num,
                        "section_heading": heading[:200],
                        "text": text_clean,
                        "word_count": len(words),
                    }
                )
                chunk_idx += 1
            else:
                start = 0
                while start < len(words):
                    window = words[start : start + chunk_size_words]
                    if len(window) < 18 and chunks and chunks[-1]["page_number"] == page_num:
                        chunks[-1]["text"] += " " + " ".join(window)
                        chunks[-1]["word_count"] += len(window)
                        break
                    chunks.append(
                        {
                            "chunk_index": chunk_idx,
                            "page_number": page_num,
                            "section_heading": heading[:200],
                            "text": " ".join(window),
                            "word_count": len(window),
                        }
                    )
                    chunk_idx += 1
                    if start + chunk_size_words >= len(words):
                        break
                    start += step

    return chunks, total_words
