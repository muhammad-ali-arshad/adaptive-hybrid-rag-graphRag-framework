from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import os

import networkx as nx
import numpy as np

from graphrag.graph_builder import EmbeddingModel, SpacyEntityExtractor


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    score: float
    text: str
    source_path: str


class GraphRAGQueryEngine:
    def __init__(
        self,
        graph: nx.Graph,
        *,
        spacy_model: str = "en_core_web_sm",
        embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    ):
        self.g = graph
        self.extractor = SpacyEntityExtractor(model=spacy_model)
        self.embedder = EmbeddingModel(model_name=embedding_model)

    def retrieve_context(
        self,
        query: str,
        *,
        seed_top_k_nodes: int = 8,
        neighbor_hops: int = 1,
        max_chunks: int = 8,
    ) -> str:
        ents, _ = self.extractor.extract(query)
        query_ents = [e["text"] for e in ents]

        entity_index: dict = self.g.graph.get("entity_index", {})
        seed_nodes = []
        for e in query_ents:
            node = entity_index.get(e.lower())
            if node and node in self.g:
                seed_nodes.append(node)
        seed_nodes = list(dict.fromkeys(seed_nodes))  # stable dedupe

        # Fallback: embedding-match against node names if no seeds
        if not seed_nodes and self.g.number_of_nodes() > 0:
            node_names = list(self.g.nodes())
            node_embs = self.embedder.embed(node_names)
            q_emb = self.embedder.embed([query])[0]
            sims = node_embs @ q_emb
            top_idx = np.argsort(-sims)[:seed_top_k_nodes]
            seed_nodes = [node_names[i] for i in top_idx]

        visited = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(max(0, neighbor_hops)):
            nxt = set()
            for n in frontier:
                for nb in self.g.neighbors(n):
                    if nb not in visited:
                        visited.add(nb)
                        nxt.add(nb)
            frontier = nxt

        candidate_chunk_ids: set[str] = set()
        for n in visited:
            for cid in self.g.nodes[n].get("chunk_ids", set()):
                candidate_chunk_ids.add(cid)

        chunks_store: dict = self.g.graph.get("chunks", {})
        candidates = [chunks_store.get(cid) for cid in candidate_chunk_ids]
        candidates = [c for c in candidates if c and c.get("text")]
        if not candidates:
            return ""

        q_emb = self.embedder.embed([query])[0]
        scored: list[RetrievedChunk] = []
        for c in candidates:
            emb = np.asarray(c.get("embedding", []), dtype=np.float32)
            score = float(emb @ q_emb) if emb.size else 0.0
            scored.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    score=score,
                    text=c["text"],
                    source_path=c.get("source_path", "unknown"),
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        top = scored[:max_chunks]

        parts: list[str] = []
        for i, ch in enumerate(top, start=1):
            parts.append(f"[Chunk {i}] {ch.source_path}\n{ch.text}")
        return "\n\n".join(parts).strip()

