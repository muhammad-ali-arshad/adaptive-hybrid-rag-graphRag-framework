from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

from dotenv import load_dotenv

from graphrag.graph_builder import GraphStore, build_or_load_graph, sync_graph_with_data
from graphrag.graph_query import GraphRAGQueryEngine
from rag.simple_rag import SimpleRAG, SimpleRAGConfig
from utils.openai_llm import OpenAIAnswerer


RunType = Literal["RUN1_SIMPLE_ONLY", "RUN2_GRAPH_ONLY", "RUN3_MIXED"]
Approach = Literal["Simple RAG", "Graph RAG"]
ClassifierLabel = Literal["simple", "complex"]


@dataclass(frozen=True)
class PerQueryResult:
    run_type: RunType
    query_no: int
    query: str
    approach_used: Approach
    classifier_prediction: ClassifierLabel
    classifier_matches_run3: bool | None
    start_time: float
    end_time: float
    elapsed_time: float
    response: str


def load_queries(path: str | Path = "queries.txt") -> list[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing `{path}` in project root.")
    queries = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    if not queries:
        raise ValueError(f"`{path}` contains no queries.")
    return queries


def _project_paths() -> tuple[Path, Path, Path, Path]:
    root = Path(__file__).resolve().parent
    data_dir = root / "data"
    vectordb_dir = root / "vectordb" / "simple_chroma"
    graph_path = root / "graph" / "graph.pkl"
    metadata_dir = root / "metadata"
    data_dir.mkdir(parents=True, exist_ok=True)
    vectordb_dir.mkdir(parents=True, exist_ok=True)
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    return root, data_dir, vectordb_dir, graph_path


_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


def _tokenize_words(text: str) -> list[str]:
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def classify_query_rule_based(query: str) -> ClassifierLabel:
    """
    Fast local rule-based query classifier.

    Returns ONLY:
      - "simple"  -> route to Simple RAG
      - "complex" -> route to Graph RAG

    Uses a weighted scoring system with multiple diverse signals (length, keywords,
    structure, multi-entity detection, and environmental-domain heuristics).
    """
    q_raw = (query or "").strip()
    q = q_raw.lower()
    words = _tokenize_words(q_raw)
    word_count = len(words)

    simple_score = 0
    complex_score = 0
    reasons: list[tuple[int, str]] = []  # (abs_weight, reason)

    def add_simple(weight: int, reason: str) -> None:
        nonlocal simple_score
        simple_score += weight
        reasons.append((weight, f"SIMPLE +{weight}: {reason}"))

    def add_complex(weight: int, reason: str) -> None:
        nonlocal complex_score
        complex_score += weight
        reasons.append((weight, f"COMPLEX +{weight}: {reason}"))

    # A) Query length signal
    if word_count <= 8:
        add_simple(4, "very short query (<= 8 words)")
    elif word_count > 15:
        add_complex(4, "long query (> 15 words)")
    elif word_count > 11:
        add_complex(2, "moderately long query (> 11 words)")

    # D) Definition / fact queries (strong SIMPLE)
    starts_simple = (
        "what is",
        "define",
        "who is",
        "when",
        "list",
        "what are",
        "what does",
        "what do",
        "purpose of",
        "meaning of",
    )
    if any(q.startswith(s) for s in starts_simple):
        add_simple(6, "definition/fact pattern at start")

    # B) Keyword-based complexity signals (strong COMPLEX)
    complex_terms = {
        "how",
        "why",
        "analyze",
        "analysis",
        "impact",
        "interaction",
        "interactions",
        "relationship",
        "relationships",
        "framework",
        "frameworks",
        "compare",
        "comparison",
        "evaluate",
        "evaluation",
        "factors",
        "process",
        "governance",
        "integration",
        "integrate",
        "system",
        "systems",
        "policy",
        "policies",
        "stakeholder",
        "stakeholders",
        "mechanism",
        "mechanisms",
        "institution",
        "institutions",
        "enforcement",
    }
    # Phrase-specific boosts
    if "policy interaction" in q:
        add_complex(5, "contains phrase 'policy interaction'")
    if "cause" in q or "effect" in q or "influence" in q:
        add_complex(3, "cause/effect language (cause/effect/influence)")
    if "compare" in q or "vs" in q or "versus" in q or "difference" in q or "between" in q:
        add_complex(5, "comparison language (compare/vs/difference/between)")

    term_hits = sum(1 for w in words if w in complex_terms)
    if term_hits >= 2:
        add_complex(4, f"multiple complexity keywords (hits={term_hits})")
    elif term_hits == 1:
        add_complex(2, "single complexity keyword present")

    # C) Multi-entity detection
    and_count = q.count(" and ")
    or_count = q.count(" or ")
    comma_count = q.count(",")
    if (and_count + or_count) >= 2:
        add_complex(4, "multiple conjunctions (and/or) suggesting multi-entity query")
    elif (and_count + or_count) == 1 and comma_count >= 1:
        add_complex(3, "conjunction + comma suggests multiple concepts/entities")
    elif comma_count >= 2:
        add_complex(3, "multiple comma-separated concepts")

    # F) Question structure / clause complexity
    clause_markers = (" that ", " which ", " while ", " whereas ", " because ", " therefore ", " in order to ", " how do ")
    if any(m in q for m in clause_markers):
        add_complex(3, "contains clause markers (multi-part reasoning)")
    if q.count("?") >= 2:
        add_complex(2, "multiple questions in one query")

    # E) Domain-specific rules (environmental governance / law)
    # - Simple: single named law/act + definitional framing
    law_markers = (" act ", " ordinance", " regulation", " rules", " law", " epa", " act")
    looks_like_single_law = any(m in f" {q} " for m in law_markers) and ("pakistan" in q or "bangladesh" in q)
    if looks_like_single_law and any(q.startswith(s) for s in ("what is", "purpose of", "what does")):
        add_simple(3, "single-law definitional query (likely answerable from one source)")

    # - Simple: acronym/definition style (ODS, UNEP, EIA, etc.)
    acronym_terms = {"ods", "unep", "eia", "ipcc", "unfccc"}
    if any(w in acronym_terms for w in words) and any(q.startswith(s) for s in ("what is", "define", "what are")):
        add_simple(3, "acronym/definition query")

    # - Complex: multi-system integration (laws + governance + policies + stakeholders)
    system_terms = {"laws", "law", "governance", "policy", "policies", "stakeholders", "institutions", "courts", "enforcement"}
    system_hits = sum(1 for w in words if w in system_terms)
    if system_hits >= 3:
        add_complex(4, f"multi-system governance/law terms (hits={system_hits})")

    # - Complex: cross-country comparisons
    countries = {"pakistan", "bangladesh", "india", "nepal", "sri", "lanka", "china", "afghanistan"}
    country_hits = {w for w in words if w in countries}
    if len(country_hits) >= 2:
        add_complex(5, f"multiple countries mentioned ({', '.join(sorted(country_hits))})")

    # - Complex: sustainability + integration + frameworks
    if ("sustainability" in q or "sustainable" in q) and ("integration" in q or "framework" in q or "governance" in q):
        add_complex(4, "sustainability + integration/framework/governance")

    # Tie-breaker: if clearly definitional and short, prefer simple
    if simple_score == complex_score and word_count <= 10 and any(q.startswith(s) for s in starts_simple):
        add_simple(1, "tie-breaker: short definitional query")

    label: ClassifierLabel = "complex" if complex_score > simple_score else "simple"

    # Optional debug logging (fast path when disabled)
    if os.getenv("RULE_CLASSIFIER_DEBUG", "0").strip().lower() in {"1", "true", "yes"}:
        top_reason = max(reasons, key=lambda x: x[0])[1] if reasons else "no rules triggered"
        print(f"Query: {q_raw}")
        print(f"Classified as: {label.upper()} (simple={simple_score}, complex={complex_score})")
        print(f"Reason: {top_reason}")
        print("")

    return label


def build_rag_runners() -> tuple[Callable[[str], str], Callable[[str], str]]:
    """
    Build and reuse persisted stores.
    IMPORTANT: Setup/loading time is intentionally excluded from timing measurements.
    """
    root, data_dir, vectordb_dir, graph_path = _project_paths()

    # Simple RAG: reuse Chroma + registry, only incremental sync.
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
    simple.sync()

    # Graph RAG: reuse graph.pkl if present, then sync to data/ for new/removed files.
    store = GraphStore(graph_path)
    graph = build_or_load_graph(
        data_dir=data_dir,
        graph_path=graph_path,
        semantic_threshold=float(os.getenv("SEMANTIC_EDGE_THRESHOLD", "0.78")),
        chunk_max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1200")),
        chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "200")),
    )
    graph = sync_graph_with_data(
        graph,
        data_dir=data_dir,
        store=store,
        semantic_threshold=float(os.getenv("SEMANTIC_EDGE_THRESHOLD", "0.78")),
        chunk_max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1200")),
        chunk_overlap_chars=int(os.getenv("CHUNK_OVERLAP_CHARS", "200")),
    )
    graph_engine = GraphRAGQueryEngine(graph)

    llm = OpenAIAnswerer()

    def run_simple_rag(query: str) -> str:
        context = simple.retrieve_context(query)
        answer, _tokens = llm.answer(context=context, question=query)
        return answer

    def run_graph_rag(query: str) -> str:
        context = graph_engine.retrieve_context(
            query,
            seed_top_k_nodes=int(os.getenv("SEED_TOP_K_NODES", "8")),
            neighbor_hops=int(os.getenv("NEIGHBOR_HOPS", "1")),
            max_chunks=int(os.getenv("MAX_CHUNKS", "8")),
        )
        answer, _tokens = llm.answer(context=context, question=query)
        return answer

    return run_simple_rag, run_graph_rag


def timed_query_to_answer(fn: Callable[[str], str], query: str) -> tuple[str, float, float, float]:
    """
    Measure ONLY query -> answer generation time (no printing, no setup).
    Returns (response, start, end, elapsed).
    """
    start = time.perf_counter()
    response = fn(query)
    end = time.perf_counter()
    return response, start, end, (end - start)


def summarize(results: list[PerQueryResult], run_type: RunType) -> tuple[float, float, list[float]]:
    rs = [r for r in results if r.run_type == run_type]
    times = [r.elapsed_time for r in rs]
    total = sum(times)
    avg = total / len(times) if times else 0.0
    return total, avg, times


def print_run_report(
    *,
    title: str,
    total: float,
    avg: float,
    per_query_times: list[float],
    systems_used: list[str] | None = None,
    classifier_accuracy: float | None = None,
) -> None:
    print(title)
    print(f"- Total Time: {total:.4f}s")
    print(f"- Average Time: {avg:.4f}s")
    print(f"- Per Query Times: {[round(t, 4) for t in per_query_times]}")
    if systems_used is not None:
        print(f"- System Used Per Query: {systems_used}")
    if classifier_accuracy is not None:
        print(f"- LLM Classifier Accuracy: {classifier_accuracy:.4f}")
    print("")


def main() -> None:
    load_dotenv()

    queries = load_queries("queries.txt")  # N queries (any length)
    run_simple_rag, run_graph_rag = build_rag_runners()

    results: list[PerQueryResult] = []

    # RUN 1: Simple only
    for i, q in enumerate(queries, start=1):
        pred = classify_query_rule_based(q)
        resp, st, en, el = timed_query_to_answer(run_simple_rag, q)
        results.append(
            PerQueryResult(
                run_type="RUN1_SIMPLE_ONLY",
                query_no=i,
                query=q,
                approach_used="Simple RAG",
                classifier_prediction=pred,
                classifier_matches_run3=None,
                start_time=st,
                end_time=en,
                elapsed_time=el,
                response=resp,
            )
        )

    # RUN 2: Graph only
    for i, q in enumerate(queries, start=1):
        pred = classify_query_rule_based(q)
        resp, st, en, el = timed_query_to_answer(run_graph_rag, q)
        results.append(
            PerQueryResult(
                run_type="RUN2_GRAPH_ONLY",
                query_no=i,
                query=q,
                approach_used="Graph RAG",
                classifier_prediction=pred,
                classifier_matches_run3=None,
                start_time=st,
                end_time=en,
                elapsed_time=el,
                response=resp,
            )
        )

    # RUN 3: Mixed (1-based odd/even index)
    correct = 0
    for i, q in enumerate(queries, start=1):
        pred = classify_query_rule_based(q)
        if i % 2 == 0:
            approach: Approach = "Simple RAG"
            fn = run_simple_rag
        else:
            approach = "Graph RAG"
            fn = run_graph_rag

        # Compare classifier decision with actual system used in RUN 3
        predicted_approach: Approach = "Simple RAG" if pred == "simple" else "Graph RAG"
        matches = predicted_approach == approach
        if matches:
            correct += 1

        resp, st, en, el = timed_query_to_answer(fn, q)
        results.append(
            PerQueryResult(
                run_type="RUN3_MIXED",
                query_no=i,
                query=q,
                approach_used=approach,
                classifier_prediction=pred,
                classifier_matches_run3=matches,
                start_time=st,
                end_time=en,
                elapsed_time=el,
                response=resp,
            )
        )

    total1, avg1, times1 = summarize(results, "RUN1_SIMPLE_ONLY")
    total2, avg2, times2 = summarize(results, "RUN2_GRAPH_ONLY")
    total3, avg3, times3 = summarize(results, "RUN3_MIXED")

    run3_systems_used = [
        r.approach_used for r in sorted([r for r in results if r.run_type == "RUN3_MIXED"], key=lambda x: x.query_no)
    ]
    run3_acc = correct / len(queries) if queries else 0.0

    print("===== RUN 1: SIMPLE RAG =====")
    print_run_report(title="", total=total1, avg=avg1, per_query_times=times1)

    print("===== RUN 2: GRAPH RAG =====")
    print_run_report(title="", total=total2, avg=avg2, per_query_times=times2)

    print("===== RUN 3: MIXED =====")
    print_run_report(
        title="",
        total=total3,
        avg=avg3,
        per_query_times=times3,
        systems_used=run3_systems_used,
        classifier_accuracy=run3_acc,
    )


if __name__ == "__main__":
    main()

