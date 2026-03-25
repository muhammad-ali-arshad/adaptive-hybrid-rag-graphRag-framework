from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

from utils.file_loader import Chunk, chunk_text, list_documents, read_document
from utils.registry import FileRegistry
from .vector_store import ChromaVectorStore


@dataclass(frozen=True)
class SimpleRAGConfig:
    data_dir: Path
    persist_dir: Path
    registry_path: Path
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_max_chars: int = 1200
    chunk_overlap_chars: int = 200
    top_k: int = 6


class SimpleRAG:
    def __init__(self, config: SimpleRAGConfig):
        self.config = config
        self.config.persist_dir.mkdir(parents=True, exist_ok=True)
        # Use OpenAI embeddings instead of sentence-transformers to avoid SciPy/SKLearn DLL issues.
        self.client = OpenAI()
        # If EMBEDDING_MODEL is set, prefer that; otherwise fall back to text-embedding-3-small.
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        self.store = ChromaVectorStore(self.config.persist_dir)
        self.registry = FileRegistry(self.config.registry_path)

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Batch to stay within OpenAI's max items-per-request limit.
        batch_size = 512
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.embedding_model, input=batch)
            for item in resp.data:
                out.append([float(x) for x in item.embedding])
        return out

    def _chunk_doc(self, source_path: Path) -> list[Chunk]:
        doc = read_document(source_path)
        texts = chunk_text(
            doc.text,
            max_chars=self.config.chunk_max_chars,
            overlap_chars=self.config.chunk_overlap_chars,
        )
        out: list[Chunk] = []
        for t in texts:
            out.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc.doc_id,
                    source_path=doc.source_path,
                    text=t,
                )
            )
        return out

    def sync(self) -> None:
        """
        Sync vector DB with current files in data/.
        - ingest new/modified
        - delete removed
        """
        files = list_documents(self.config.data_dir)
        new_files, deleted_paths, modified_files = self.registry.diff(files)

        for spath in deleted_paths:
            self.store.delete_by_source(spath)
            self.registry.remove(spath)

        for p in new_files + modified_files:
            chunks = self._chunk_doc(p)
            if not chunks:
                self.registry.upsert(p)
                continue
            self.store.delete_by_source(str(p))
            texts = [c.text for c in chunks]
            embs = self._embed_texts(texts)
            ids = [c.chunk_id for c in chunks]
            metas: list[dict[str, Any]] = [
                {"source_path": c.source_path, "doc_id": c.doc_id, "chunk_id": c.chunk_id} for c in chunks
            ]
            self.store.upsert(ids=ids, embeddings=embs, documents=texts, metadatas=metas)
            self.registry.upsert(p)

        self.registry.save()

    def retrieve_context(self, query: str) -> str:
        q_emb = self._embed_texts([query])[0]
        hits = self.store.similarity_search(q_emb, k=self.config.top_k)
        parts: list[str] = []
        for i, h in enumerate(hits, start=1):
            src = h.metadata.get("source_path", "unknown")
            parts.append(f"[Chunk {i}] {src}\n{h.text}")
        return "\n\n".join(parts).strip()

