# Adaptive Hybrid RAG (Simple RAG + GraphRAG) - Research Project

This repository is a research prototype for comparing two retrieval-augmented generation (RAG) strategies:

1. **Simple RAG**: retrieve top-k relevant chunks from a vector store, then answer with an LLM.
2. **GraphRAG**: build a knowledge graph from document text (entities + noun phrases + semantic similarity), expand a query-aware neighborhood, then answer with an LLM.

The project also evaluates a **rule-based query classifier** to study when each approach may be more suitable.

## Entry point for experiments

- `unified_benchmark_classifier.py`

This script is the main entry for the unified research benchmark. It loads queries from `queries.txt` and reports timing + classifier accuracy across 3 runs.

## Related work / inspiration

- `adaptive-hybrid-rag-graphRag-framework` (GitHub): https://github.com/muhammad-ali-arshad/adaptive-hybrid-rag-graphRag-framework

## What’s in this repo

- `main.py`
  - Interactive CLI for asking questions.
  - Uses a folder watcher on `data/` to keep stores in sync.
  - Lets you choose: Simple RAG, Graph RAG, or both (for comparison).
- `unified_benchmark_classifier.py`
  - Research benchmark runner over `queries.txt`.
  - Runs:
    - RUN1: all queries through Simple RAG
    - RUN2: all queries through Graph RAG
    - RUN3: mixed (odd/even index) while evaluating the rule-based classifier
- `rag/simple_rag.py`
  - Document ingestion, chunking, OpenAI embeddings, Chroma-backed similarity search.
- `graphrag/graph_builder.py` and `graphrag/graph_query.py`
  - Knowledge graph construction + query-time neighborhood expansion + chunk scoring.
- `evaluation/metrics.py`
  - Token usage + optional CSV logging.

## Requirements

- Python 3.11+ recommended.
- A valid OpenAI API key.
- spaCy model `en_core_web_sm` (GraphRAG will attempt to download it automatically if missing).

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Create your environment file:

```powershell
Copy-Item .env.example .env
```

4. Put documents into `data/`:
   - Supported extensions: `.pdf`, `.txt`, `.md`, `.markdown`
   - On first run, the vector store and graph are built (and then updated incrementally).

5. Create `queries.txt` in the project root (one query per line) for benchmarking.

## Run the interactive system (optional)

```powershell
python .\main.py
```

Behavior:
- It loads/syncs Simple RAG from `data/`.
- It lazily loads GraphRAG components when you choose Graph RAG.
- It starts watching `data/` so changes you make while the process is running are incorporated.

## Run the unified research benchmark (recommended)

```powershell
python .\unified_benchmark_classifier.py
```

Outputs:
- Printed reports for RUN1 (Simple RAG), RUN2 (GraphRAG), and RUN3 (Mixed + classifier accuracy).

## Configuration (environment variables)

Your `.env` supports the following variables (defaults are visible in code):

- `OPENAI_API_KEY` (required)
- `OPENAI_MODEL` (default: `gpt-4o-mini`)
- `OPENAI_TEMPERATURE` (default: `0.2`)
- `EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- Chunking and retrieval tuning:
  - `CHUNK_MAX_CHARS` (default: `1200`)
  - `CHUNK_OVERLAP_CHARS` (default: `200`)
  - `SIMPLE_TOP_K` (default: `6`)
- GraphRAG tuning:
  - `SEMANTIC_EDGE_THRESHOLD` (default: `0.78`)
  - `SEED_TOP_K_NODES` (default: `8`)
  - `NEIGHBOR_HOPS` (default: `1`)
  - `MAX_CHUNKS` (default: `8`)
- Debug:
  - `RULE_CLASSIFIER_DEBUG` (default: `0`)

## Generated artifacts (do not commit)

These folders/files are derived from your documents and configuration:

- `vectordb/` (Chroma persistence)
- `graph/graph.pkl` (GraphRAG graph store)
- `metadata/` (file registry / incremental sync state)
- `experiment_results.csv` (only created by `main.py` when enabled)

They are intentionally excluded via `.gitignore`.

## Notes / limitations (research context)

- The “classifier” used in `unified_benchmark_classifier.py` is **rule-based** (not an LLM classifier). RUN3 measures how often that heuristic’s predicted approach matches the mixed-routing scheme used in the experiment (odd/even query indices).
- GraphRAG depends on spaCy for entity extraction; the first run may take longer due to graph building.
