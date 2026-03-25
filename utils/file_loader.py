from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


SUPPORTED_EXTS = {".pdf", ".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class LoadedDoc:
    doc_id: str
    source_path: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    source_path: str
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None


_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = _WS_RE.sub(" ", text)
    return text.strip()


def list_documents(data_dir: str | Path) -> list[Path]:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for p in data_dir.iterdir():
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            files.append(p)
    return sorted(files)


def _read_pdf_pdfplumber(path: Path) -> tuple[str, list[tuple[int, str]]]:
    import pdfplumber  # type: ignore

    per_page: list[tuple[int, str]] = []
    full = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            t = (page.extract_text() or "").strip()
            per_page.append((i, t))
            if t:
                full.append(t)
    return "\n\n".join(full).strip(), per_page


def _read_pdf_pypdf2(path: Path) -> tuple[str, list[tuple[int, str]]]:
    from PyPDF2 import PdfReader  # type: ignore

    reader = PdfReader(str(path))
    per_page: list[tuple[int, str]] = []
    full = []
    for i, page in enumerate(reader.pages, start=1):
        t = (page.extract_text() or "").strip()
        per_page.append((i, t))
        if t:
            full.append(t)
    return "\n\n".join(full).strip(), per_page


def read_document(path: str | Path) -> LoadedDoc:
    path = Path(path)
    ext = path.suffix.lower()
    doc_id = path.stem

    if ext == ".pdf":
        try:
            text, _ = _read_pdf_pdfplumber(path)
        except Exception:
            text, _ = _read_pdf_pypdf2(path)
        return LoadedDoc(doc_id=doc_id, source_path=str(path), text=normalize_text(text))

    if ext in {".txt", ".md", ".markdown"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        return LoadedDoc(doc_id=doc_id, source_path=str(path), text=normalize_text(text))

    raise ValueError(f"Unsupported file type: {path}")


def chunk_text(text: str, *, max_chars: int = 1200, overlap_chars: int = 200) -> list[str]:
    """
    Chunk text before processing. Keeps a small overlap for context continuity.
    """
    text = normalize_text(text)
    if not text:
        return []

    # Split by paragraph boundaries first, then pack into chunks.
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            chunks.append(" ".join(buf).strip())
        buf = []
        buf_len = 0

    for p in paras:
        if len(p) > max_chars:
            # fall back to sentence-ish splitting
            sents = re.split(r"(?<=[.!?])\s+", p)
            for s in sents:
                s = s.strip()
                if not s:
                    continue
                if buf_len + len(s) + 1 <= max_chars:
                    buf.append(s)
                    buf_len += len(s) + 1
                else:
                    flush()
                    buf.append(s)
                    buf_len = len(s) + 1
            continue

        if buf_len + len(p) + 2 <= max_chars:
            buf.append(p)
            buf_len += len(p) + 2
        else:
            flush()
            buf.append(p)
            buf_len = len(p) + 2

    flush()

    if overlap_chars <= 0 or len(chunks) <= 1:
        return chunks

    out: list[str] = []
    prev = ""
    for c in chunks:
        if prev:
            out.append((prev[-overlap_chars:] + " " + c).strip())
        else:
            out.append(c)
        prev = c
    return out

