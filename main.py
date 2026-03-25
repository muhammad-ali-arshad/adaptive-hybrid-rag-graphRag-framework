from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from evaluation.metrics import RunMetrics, TokenUsage, append_result_csv
from rag.simple_rag import SimpleRAG, SimpleRAGConfig
from utils.file_loader import SUPPORTED_EXTS
from utils.openai_llm import OpenAIAnswerer
from utils.watcher import FolderWatcher


console = Console()


def _paths() -> tuple[Path, Path, Path, Path]:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    vectordb_dir = root / "vectordb" / "simple_chroma"
    graph_path = root / "graph" / "graph.pkl"
    registry_dir = root / "metadata"
    data_dir.mkdir(parents=True, exist_ok=True)
    vectordb_dir.mkdir(parents=True, exist_ok=True)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    registry_dir.mkdir(parents=True, exist_ok=True)
    return root, data_dir, vectordb_dir, graph_path


def _print_metrics(m: RunMetrics) -> None:
    console.print("=" * 30)
    console.print(f"[bold]Approach:[/bold] {m.approach}")
    console.print("[bold]Answer:[/bold]")
    console.print(m.answer)
    console.print("")
    console.print(f"[bold]Time Taken:[/bold] {m.time_taken_s:.2f} seconds")
    console.print(
        f"[bold]Tokens Used:[/bold] {m.tokens.total_tokens} "
        f"(prompt={m.tokens.prompt_tokens}, completion={m.tokens.completion_tokens})"
    )
    console.print("=" * 30)
    console.print("")


def run_cli() -> None:
    load_dotenv()

    root, data_dir, vectordb_dir, graph_path = _paths()

    # Initialize Simple RAG (always available).
    simple = SimpleRAG(
        SimpleRAGConfig(
            data_dir=data_dir,
            persist_dir=vectordb_dir,
            registry_path=root / "metadata" / "simple_rag_registry.json",
            chunk_max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1200")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "200")),
            top_k=int(os.getenv("SIMPLE_TOP_K", "6")),
        )
    )

    console.print("Loading/building knowledge structures from `data/` ...")
    simple.sync()

    console.print(f"[bold]Data folder:[/bold] {data_dir}")
    console.print(f"[bold]Supported types:[/bold] {', '.join(sorted(SUPPORTED_EXTS))}")
    console.print(f"[bold]Simple RAG store:[/bold] {vectordb_dir}")
    console.print(f"[bold]GraphRAG store:[/bold] {graph_path} (loaded on-demand)")
    console.print("")

    lock = threading.Lock()
    # GraphRAG is lazy-loaded so Simple RAG can run even if spaCy is unavailable.
    state: dict = {"graph": None, "graph_engine": None, "kg_store": None}

    def ensure_graphrag_loaded() -> bool:
        """
        Load GraphRAG components on demand.
        Returns True if GraphRAG is available, False otherwise.
        """
        if state.get("graph_engine") is not None:
            return True
        try:
            from graphrag.graph_builder import GraphStore as KGStore
            from graphrag.graph_builder import build_or_load_graph, sync_graph_with_data
            from graphrag.graph_query import GraphRAGQueryEngine
        except Exception as exc:  # noqa: BLE001
            console.print(
                "[bold red]GraphRAG unavailable in this environment.[/bold red]\n"
                f"Reason: {exc}\n\n"
                "Fix: install/use Python 3.11/3.12 (spaCy is currently incompatible with Python 3.14+)."
            )
            return False

        kg_store = KGStore(graph_path)
        graph = build_or_load_graph(
            data_dir=data_dir,
            graph_path=graph_path,
            semantic_threshold=float(os.getenv("SEMANTIC_EDGE_THRESHOLD", "0.78")),
            chunk_max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1200")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "200")),
        )
        # If a graph already exists, this keeps it and only adds/removes chunks for
        # files that changed while the app was not running.
        graph = sync_graph_with_data(
            graph,
            data_dir=data_dir,
            store=kg_store,
            semantic_threshold=float(os.getenv("SEMANTIC_EDGE_THRESHOLD", "0.78")),
            chunk_max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1200")),
            chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "200")),
        )
        state["kg_store"] = kg_store
        state["graph"] = graph
        state["graph_engine"] = GraphRAGQueryEngine(graph)
        return True

    def on_created_or_modified(path: Path) -> None:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS:
            return
        with lock:
            simple.sync()
            # Only update GraphRAG if it's already loaded (avoid spaCy import errors on Py3.14+).
            if state.get("graph_engine") is not None:
                from graphrag.graph_builder import update_graph_with_file
                from graphrag.graph_query import GraphRAGQueryEngine

                state["graph"] = update_graph_with_file(
                    state["graph"],
                    file_path=path,
                    store=state["kg_store"],
                    semantic_threshold=float(os.getenv("SEMANTIC_EDGE_THRESHOLD", "0.78")),
                    chunk_max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1200")),
                    chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "200")),
                )
                state["graph_engine"] = GraphRAGQueryEngine(state["graph"])

    def on_deleted(path: Path) -> None:
        with lock:
            simple.sync()
            if state.get("graph_engine") is not None:
                from graphrag.graph_builder import update_graph_with_file
                from graphrag.graph_query import GraphRAGQueryEngine

                state["graph"] = update_graph_with_file(state["graph"], file_path=path, store=state["kg_store"])
                state["graph_engine"] = GraphRAGQueryEngine(state["graph"])

    watcher = FolderWatcher(
        data_dir,
        on_created_or_modified=on_created_or_modified,
        on_deleted=on_deleted,
    )
    watcher.start()
    console.print("Folder watcher started. Add/modify files in `data/` to auto-update.\n")

    llm = OpenAIAnswerer()
    csv_path = root / "experiment_results.csv"
    enable_csv = os.getenv("LOG_TO_CSV", "1").strip() not in {"0", "false", "no"}

    while True:
        console.print("[bold]Enter your query:[/bold] (or `exit`)")
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit", ":q"}:
            break

        console.print("\n[bold]Select Retrieval Approach:[/bold]")
        console.print("1. Simple RAG")
        console.print("2. Graph RAG")
        console.print("3. Run Both (for comparison)")
        choice = input("> ").strip()
        if choice not in {"1", "2", "3"}:
            console.print("Invalid choice.\n")
            continue

        runs: list[RunMetrics] = []

        if choice in {"1", "3"}:
            start = time.perf_counter()
            with lock:
                context = simple.retrieve_context(q)
            answer, tokens = llm.answer(context=context, question=q)
            elapsed = time.perf_counter() - start
            m = RunMetrics(query=q, approach="Simple RAG", answer=answer, time_taken_s=elapsed, tokens=tokens)
            runs.append(m)

        if choice in {"2", "3"}:
            with lock:
                ok = ensure_graphrag_loaded()
            if not ok:
                # If user picked "Graph RAG" only, skip. If "Both", Simple RAG already ran above.
                if choice == "2":
                    console.print("")
                for m in runs:
                    _print_metrics(m)
                    if enable_csv:
                        append_result_csv(csv_path, m)
                continue

            start = time.perf_counter()
            with lock:
                engine = state["graph_engine"]
                context = engine.retrieve_context(
                    q,
                    seed_top_k_nodes=int(os.getenv("SEED_TOP_K_NODES", "8")),
                    neighbor_hops=int(os.getenv("NEIGHBOR_HOPS", "1")),
                    max_chunks=int(os.getenv("MAX_CHUNKS", "8")),
                )
            answer, tokens = llm.answer(context=context, question=q)
            elapsed = time.perf_counter() - start
            m = RunMetrics(query=q, approach="Graph RAG", answer=answer, time_taken_s=elapsed, tokens=tokens)
            runs.append(m)

        for m in runs:
            _print_metrics(m)
            if enable_csv:
                append_result_csv(csv_path, m)

    watcher.stop()


if __name__ == "__main__":
    run_cli()

