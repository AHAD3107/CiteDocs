# CiteDocs

A 100% local, citation-verified hybrid RAG application built with Python, FastAPI, Streamlit, PyMuPDF, ChromaDB, `rank-bm25`, FlashRank, and Ollama—designed to run completely offline without Docker or cloud APIs.

## Architecture

```text
Streamlit UI -> FastAPI -> Hybrid Retriever (ChromaDB + BM25 + RRF) -> FlashRank Reranker (ms-marco-MiniLM-L-12-v2) -> Ollama (qwen2.5:3b)
```

1. **Ingestion (`src/citedocs/ingest.py`)**
   - Extracts PDF text page-by-page with PyMuPDF (`pymupdf`), preserving 1-based page numbers.
   - Splits text with a sliding window (`chunk_size=500`, `chunk_overlap=100`) preferring paragraph (`\n\n`), sentence (`. `), and space boundaries, with deterministic SHA-256 `doc_id` and `chunk_id` hashes for idempotent re-uploads.
   - Embeds in batches (`embed_batch_size=32`, `truncate=True`) via `nomic-embed-text` and upserts into ChromaDB (`hnsw:space="cosine"`) in bounded batches (`chroma_batch_size=500`), rebuilding a synchronized `BM25Okapi` pickle index after every ingest or delete.

2. **Hybrid Retrieval, Reranking & Adaptive Routing (`src/citedocs/retriever.py`, `src/citedocs/reranker.py`)**
   - Supports three retrieval modes: `dense`, `hybrid`, and `hybrid_rerank` (default).
   - Combines dense cosine similarity (`1.0 - distance`) and sparse BM25 ranks via Reciprocal Rank Fusion (`1 / (rrf_k + rank)`), allowing strong BM25 exact-code matches (`bm25_min_score >= 2.0`) to rescue queries that score below the dense `similarity_threshold` (`0.45`).
   - In `hybrid_rerank` mode, pools `rerank_candidate_k` (`15`) RRF candidates and scores them with a lazy-loaded FlashRank cross-encoder (`ms-marco-MiniLM-L-12-v2`), filtering low-scoring cross-document noise (`rerank_min_score=0.15`) while always retaining at least the top candidate.

3. **Citation-Verified Generation & Multi-Turn Memory (`src/citedocs/generator.py`)**
   - Rewrites follow-up questions against indexed PDFs (`temperature=0.0`) to resolve pronouns before retrieval, and compacts older assistant turns beyond the most recent user/assistant exchange to keep 3B-model context sharp.
   - Answers in-domain queries (`temperature=0.1`) with inline `[filename, p. X]` citations verified against retrieved chunks using alphanumeric-normalized filename matching, and adaptively routes out-of-domain prompts to general knowledge (or refuses strictly when `strict_pdf_only=True`).

4. **API & UI (`src/citedocs/api.py`, `ui/app.py`)**
   - FastAPI backend with lifespan initialization (`/health`, `/ingest`, `/query`, `/documents`, `/documents/{doc_id}`), exposing `citations`, `retrieved_contexts`, `source` (`grounded` vs. `general`), and `latency_ms`.
   - Streamlit chat interface with sidebar PDF upload, retrieval mode selector (`hybrid_rerank`, `hybrid`, `dense`), Top-K slider (`1–8`), `Strict PDF-only mode` toggle, `Clear Chat`, document manager, and expandable source cards.

## Key Engineering Decisions

- **Batched Ingestion for 900+ Page PDFs:** Bounded Ollama embedding batches (`32` chunks, `truncate=True`), chunked ChromaDB upserts (`<= 500` records, capped by `get_max_batch_size()`), and a `600s` UI upload timeout handle 13+ MB multi-hundred-page frameworks without memory spikes or timeouts.
- **Hyphen-Preserving BM25 Tokenization:** `tokenize()` preserves full hyphenated identifiers (`COST02-BP02`, `100-1`) alongside their split parts and stores a `tokenizer_version` inside `bm25.pkl` so stale indexes automatically rebuild from ChromaDB on startup without re-embedding.
- **Multi-Turn Query Rewriting & History Compaction:** Rewrites follow-ups into standalone search queries only when documents are indexed and history is non-empty, keeps the last turn intact (up to `1500` chars), truncates older assistant turns to `300` chars, and sets `ollama_keep_alive="15m"` to avoid cold-start reloads.
- **FlashRank Compatibility Pinning:** Pins `tokenizers<1.0.0` in `pyproject.toml` so FlashRank's ONNX/WordPiece tokenizer initializes cleanly alongside newer Python `uv` environments.

## Quickstart

### Prerequisites
- [uv](https://docs.astral.sh/uv/) and Python `>=3.11`
- [Ollama](https://ollama.com/) running locally at `http://localhost:11434`

### Setup & Run

```bash
# 1. Pull local Ollama models
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

# 2. Install dependencies into .venv
uv sync

# 3. Start the FastAPI backend
uv run uvicorn citedocs.api:app --host 0.0.0.0 --port 8000 --reload

# 4. Start the Streamlit UI (in a separate terminal)
uv run streamlit run ui/app.py
```

## Evaluation & Benchmarks

### DeepEval RAG Triad (`llama3:8b` Judge)

| Metric | `hybrid` | `hybrid_rerank` | Delta |
| --- | ---: | ---: | ---: |
| Faithfulness | 0.56 | 0.72 | +0.16 |
| Answer Relevancy | 0.81 | 0.89 | +0.08 |
| Contextual Relevancy | 0.66 | 0.74 | +0.08 |

### 24-Question Deterministic Retrieval Benchmark (`eval/run_eval.py`)

| Mode | Hit@4 | MRR | Refusal Accuracy | p50 Latency (ms) | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | — | — | — | — | — |
| hybrid | — | — | — | — | — |
| hybrid_rerank | — | — | — | — | — |

Reproduce both evaluations locally:

```bash
# 24-question deterministic benchmark (in-process, strict PDF-only mode)
uv run python eval/run_eval.py --local --strict --top-k 4

# DeepEval RAG Triad benchmark (requires running FastAPI server + llama3:8b in Ollama)
uv run python eval/run_deepeval.py
```

## Configuration

All settings use the `CITEDOCS_` environment prefix (defined in `src/citedocs/config.py`):

| Variable | Default | Description |
| --- | --- | --- |
| `CITEDOCS_DATA_DIR` | `data` | Persistent storage directory for ChromaDB, BM25 pickle, and FlashRank cache |
| `CITEDOCS_OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `CITEDOCS_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CITEDOCS_LLM_MODEL` | `qwen2.5:3b` | Ollama chat model |
| `CITEDOCS_CHUNK_SIZE` | `500` | Sliding-window chunk size in characters |
| `CITEDOCS_CHUNK_OVERLAP` | `100` | Sliding-window overlap in characters |
| `CITEDOCS_EMBED_BATCH_SIZE` | `32` | Max texts per Ollama embedding request |
| `CITEDOCS_CHROMA_BATCH_SIZE` | `500` | Max chunks per ChromaDB upsert batch |
| `CITEDOCS_CANDIDATE_K` | `10` | Candidate pool size for `dense` and `hybrid` modes |
| `CITEDOCS_RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `CITEDOCS_SIMILARITY_THRESHOLD` | `0.45` | Dense cosine similarity threshold for gating |
| `CITEDOCS_BM25_MIN_SCORE` | `2.0` | Minimum BM25 score to rescue low-dense-similarity queries in hybrid modes |
| `CITEDOCS_RERANK_MODEL` | `ms-marco-MiniLM-L-12-v2` | FlashRank cross-encoder reranking model |
| `CITEDOCS_RERANK_CANDIDATE_K` | `15` | RRF candidate pool passed to FlashRank in `hybrid_rerank` mode |
| `CITEDOCS_RERANK_MIN_SCORE` | `0.15` | Minimum FlashRank score retained after reranking |
| `CITEDOCS_MAX_HISTORY_MESSAGES` | `6` | Maximum recent chat messages forwarded to generation |
| `CITEDOCS_OLLAMA_KEEP_ALIVE` | `15m` | Ollama model keep-alive duration |

## Development

```bash
uv run ruff check .
uv run pytest -v
```
