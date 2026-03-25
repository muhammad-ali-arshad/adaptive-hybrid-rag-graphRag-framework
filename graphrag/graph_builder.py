from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
from openai import OpenAI
import os

from utils.file_loader import Chunk, chunk_text, list_documents, normalize_text, read_document


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def normalize_entity(ent: str) -> str:
    return " ".join(ent.strip().split())


class SpacyEntityExtractor:
    """
    Extract entities (ORG, PERSON, GPE/LOC) + noun phrases.
    """

    def __init__(self, model: str = "en_core_web_sm"):
        import spacy  # type: ignore

        try:
            self.nlp = spacy.load(model)
        except Exception:
            from spacy.cli import download  # type: ignore

            download(model)
            self.nlp = spacy.load(model)

        if not self.nlp.has_pipe("sentencizer"):
            try:
                self.nlp.add_pipe("sentencizer")
            except Exception:
                pass

    def extract(self, text: str) -> tuple[list[dict], list[list[str]]]:
        text = normalize_text(text)
        if not text:
            return [], []

        doc = self.nlp(text)
        entities: list[dict] = []
        for e in doc.ents:
            if e.label_ in {"ORG", "PERSON", "GPE", "LOC"}:
                entities.append({"text": normalize_entity(e.text), "label": e.label_})

        for np_ in getattr(doc, "noun_chunks", []):
            t = normalize_entity(np_.text)
            if len(t) < 4:
                continue
            alpha = [tok for tok in np_ if tok.is_alpha]
            if not alpha:
                continue
            stop_ratio = sum(1 for tok in alpha if tok.is_stop) / max(1, len(alpha))
            if stop_ratio > 0.6:
                continue
            entities.append({"text": t, "label": "NOUN_PHRASE"})

        sentence_entities: list[list[str]] = []
        for sent in doc.sents:
            s_doc = sent.as_doc()
            ents = []
            for e in s_doc.ents:
                if e.label_ in {"ORG", "PERSON", "GPE", "LOC"}:
                    ents.append(normalize_entity(e.text))
            if ents:
                sentence_entities.append(sorted(set(ents)))

        return entities, sentence_entities


class EmbeddingModel:
    """
    OpenAI embedding wrapper used by GraphRAG.
    This keeps both Simple RAG and GraphRAG on the same embedding backend.
    """

    def __init__(self, model_name: str = "text-embedding-3-small"):
        self.client = OpenAI()
        self.model_name = model_name

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts using OpenAI embeddings.
        OpenAI limits the number of input items per call (currently 2048),
        so we batch requests to stay under that limit.
        """
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        batch_size = 512
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.embeddings.create(model=self.model_name, input=batch)
            for item in resp.data:
                all_vecs.append([float(x) for x in item.embedding])

        arr = np.asarray(all_vecs, dtype=np.float32)
        # Normalize for cosine similarity
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


class GraphStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def exists(self) -> bool:
        return self.path.exists()

    def load(self) -> nx.Graph:
        with self.path.open("rb") as f:
            return pickle.load(f)

    def save(self, g: nx.Graph) -> None:
        with self.path.open("wb") as f:
            pickle.dump(g, f)


def _init_graph(g: nx.Graph) -> None:
    g.graph.setdefault("chunks", {})  # chunk_id -> {text, source_path, doc_id, embedding}
    g.graph.setdefault("entity_index", {})  # lower(ent) -> canonical node


def _bump_edge(g: nx.Graph, a: str, b: str, *, rel: str, weight: float) -> None:
    if not a or not b or a == b:
        return
    if g.has_edge(a, b):
        d = g.edges[a, b]
        d["weight"] = float(d.get("weight", 0.0) + weight)
        d.setdefault("relations", set()).add(rel)
    else:
        g.add_edge(a, b, weight=float(weight), relations=set([rel]))


def _upsert_node(g: nx.Graph, ent: str, label: str, *, source_path: str, chunk_id: str) -> str:
    ent = normalize_entity(ent)
    if not ent:
        return ""
    key = ent.lower()
    idx: dict = g.graph["entity_index"]
    node = idx.get(key)
    if node is None:
        node = ent
        idx[key] = node
        g.add_node(node, label=label, sources=set([source_path]), chunk_ids=set([chunk_id]))
    else:
        g.nodes[node].setdefault("sources", set()).add(source_path)
        g.nodes[node].setdefault("chunk_ids", set()).add(chunk_id)
        if g.nodes[node].get("label") == "NOUN_PHRASE" and label != "NOUN_PHRASE":
            g.nodes[node]["label"] = label
    return node


def _semantic_edges(nodes: list[str], embedder: EmbeddingModel, *, threshold: float) -> list[tuple[str, str]]:
    uniq = sorted(set(nodes))
    if len(uniq) < 2:
        return []
    embs = embedder.embed(uniq)
    out: list[tuple[str, str]] = []
    for i in range(len(uniq)):
        for j in range(i + 1, len(uniq)):
            if float(embs[i] @ embs[j]) >= threshold:
                out.append((uniq[i], uniq[j]))
    return out


def _add_chunks_and_edges(
    g: nx.Graph,
    chunks: list[Chunk],
    *,
    spacy_model: str,
    embedding_model: str,
    semantic_threshold: float,
) -> nx.Graph:
    _init_graph(g)
    extractor = SpacyEntityExtractor(model=spacy_model)
    embedder = EmbeddingModel(model_name=embedding_model)

    texts = [c.text for c in chunks]
    chunk_embs = embedder.embed(texts) if texts else np.zeros((0, 384), dtype=np.float32)

    for i, ch in enumerate(chunks):
        g.graph["chunks"][ch.chunk_id] = {
            "chunk_id": ch.chunk_id,
            "doc_id": ch.doc_id,
            "source_path": ch.source_path,
            "text": ch.text,
            "embedding": [float(x) for x in chunk_embs[i].tolist()],
        }

        ents, sent_ents = extractor.extract(ch.text)
        nodes_in_chunk: list[str] = []
        for e in ents:
            n = _upsert_node(g, e["text"], e["label"], source_path=ch.source_path, chunk_id=ch.chunk_id)
            if n:
                nodes_in_chunk.append(n)
        nodes_in_chunk = sorted(set(nodes_in_chunk))

        for sent in sent_ents:
            sent_nodes = []
            for s in sent:
                node = g.graph["entity_index"].get(s.lower())
                if node:
                    sent_nodes.append(node)
            sent_nodes = sorted(set(sent_nodes))
            for a_idx in range(len(sent_nodes)):
                for b_idx in range(a_idx + 1, len(sent_nodes)):
                    _bump_edge(g, sent_nodes[a_idx], sent_nodes[b_idx], rel="same_sentence", weight=2.0)

        for a_idx in range(len(nodes_in_chunk)):
            for b_idx in range(a_idx + 1, len(nodes_in_chunk)):
                _bump_edge(g, nodes_in_chunk[a_idx], nodes_in_chunk[b_idx], rel="same_chunk", weight=1.0)

        for a, b in _semantic_edges(nodes_in_chunk, embedder, threshold=semantic_threshold):
            _bump_edge(g, a, b, rel="semantic_similarity", weight=0.5)

    return g


def build_or_load_graph(
    *,
    data_dir: str | Path,
    graph_path: str | Path,
    spacy_model: str = "en_core_web_sm",
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    semantic_threshold: float = 0.78,
    chunk_max_chars: int = 1200,
    chunk_overlap_chars: int = 200,
    force_rebuild: bool = False,
) -> nx.Graph:
    store = GraphStore(graph_path)
    if store.exists() and not force_rebuild:
        g = store.load()
        _init_graph(g)
        return g

    g = nx.Graph()
    _init_graph(g)

    chunks: list[Chunk] = []
    for p in list_documents(data_dir):
        doc = read_document(p)
        parts = chunk_text(doc.text, max_chars=chunk_max_chars, overlap_chars=chunk_overlap_chars)
        for t in parts:
            chunks.append(Chunk(chunk_id=str(Path(p).name) + "-" + str(len(chunks)), doc_id=doc.doc_id, source_path=doc.source_path, text=t))

    g = _add_chunks_and_edges(
        g,
        chunks,
        spacy_model=spacy_model,
        embedding_model=embedding_model,
        semantic_threshold=semantic_threshold,
    )
    store.save(g)
    return g


def sync_graph_with_data(
    g: nx.Graph,
    *,
    data_dir: str | Path,
    store: GraphStore,
    spacy_model: str = "en_core_web_sm",
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    semantic_threshold: float = 0.78,
    chunk_max_chars: int = 1200,
    chunk_overlap_chars: int = 200,
) -> nx.Graph:
    """
    Incrementally synchronize an existing graph with files in data_dir.

    - If new files appeared while the app was not running: add them to the graph.
    - If files were deleted: remove their chunks from the graph.

    This is analogous to the Simple RAG FileRegistry-based sync for the vector DB.
    """
    _init_graph(g)
    data_dir = Path(data_dir)
    current_files = {str(p) for p in list_documents(data_dir)}

    # Collect all source_path values currently represented in the graph.
    graph_paths = {
        c.get("source_path")
        for c in g.graph["chunks"].values()
        if c.get("source_path") is not None
    }

    # New files: present on disk, not yet in graph.
    new_files = sorted(current_files - graph_paths)
    # Deleted files: present in graph, not on disk.
    deleted_files = sorted(graph_paths - current_files)

    for sp in deleted_files:
        g = update_graph_with_file(
            g,
            file_path=sp,
            store=store,
            spacy_model=spacy_model,
            embedding_model=embedding_model,
            semantic_threshold=semantic_threshold,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )

    for sp in new_files:
        g = update_graph_with_file(
            g,
            file_path=sp,
            store=store,
            spacy_model=spacy_model,
            embedding_model=embedding_model,
            semantic_threshold=semantic_threshold,
            chunk_max_chars=chunk_max_chars,
            chunk_overlap_chars=chunk_overlap_chars,
        )

    return g


def update_graph_with_file(
    g: nx.Graph,
    *,
    file_path: str | Path,
    store: GraphStore,
    spacy_model: str = "en_core_web_sm",
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
    semantic_threshold: float = 0.78,
    chunk_max_chars: int = 1200,
    chunk_overlap_chars: int = 200,
) -> nx.Graph:
    """
    Incremental update: remove all chunks from a file and re-add them.
    """
    _init_graph(g)
    file_path = str(Path(file_path))

    # Remove chunks
    to_delete = [cid for cid, c in g.graph["chunks"].items() if c.get("source_path") == file_path]
    to_delete_set = set(to_delete)
    for cid in to_delete:
        del g.graph["chunks"][cid]

    # Remove chunk references from nodes
    for _, data in g.nodes(data=True):
        if "chunk_ids" in data:
            data["chunk_ids"] = {cid for cid in data["chunk_ids"] if cid not in to_delete_set}
        if "sources" in data and file_path in data["sources"]:
            # drop conservative
            data["sources"].discard(file_path)

    # Re-add chunks/edges
    p = Path(file_path)
    if not p.exists():
        store.save(g)
        return g

    doc = read_document(p)
    parts = chunk_text(doc.text, max_chars=chunk_max_chars, overlap_chars=chunk_overlap_chars)
    chunks: list[Chunk] = []
    for idx, t in enumerate(parts):
        chunks.append(
            Chunk(
                chunk_id=f"{p.name}-{idx}",
                doc_id=doc.doc_id,
                source_path=doc.source_path,
                text=t,
            )
        )

    g = _add_chunks_and_edges(
        g,
        chunks,
        spacy_model=spacy_model,
        embedding_model=embedding_model,
        semantic_threshold=semantic_threshold,
    )
    store.save(g)
    return g

