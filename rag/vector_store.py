from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class VectorDoc:
    doc_id: str
    text: str
    metadata: dict[str, Any]


class ChromaVectorStore:
    """
    Minimal Chroma wrapper for research experiments.
    Stores embeddings + metadata and supports similarity search.
    """

    def __init__(self, persist_dir: str | Path, *, collection_name: str = "simple_rag"):
        import chromadb  # type: ignore

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def upsert(
        self,
        *,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self.collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)

    def delete_by_source(self, source_path: str) -> None:
        # We store full path in metadata["source_path"]
        try:
            self.collection.delete(where={"source_path": source_path})
        except Exception:
            # if collection empty or filter errors, ignore
            return

    def similarity_search(self, query_embedding: list[float], *, k: int = 6) -> list[VectorDoc]:
        res = self.collection.query(query_embeddings=[query_embedding], n_results=k, include=["documents", "metadatas"])
        docs = res.get("documents", [[]])[0] or []
        metas = res.get("metadatas", [[]])[0] or []
        ids = res.get("ids", [[]])[0] or []
        out: list[VectorDoc] = []
        for doc_id, text, md in zip(ids, docs, metas):
            out.append(VectorDoc(doc_id=doc_id, text=text, metadata=md or {}))
        return out

