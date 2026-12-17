<div align="center">

<img src="assets/hero-banner.svg" alt="CiteDocs — Local Citation-Verified Hybrid RAG" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9?style=for-the-badge&logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Cosine_HNSW-FC6D26?style=for-the-badge)](https://www.trychroma.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Tests](https://img.shields.io/badge/Pytest-22_Passed-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](#development--testing)
[![Ruff](https://img.shields.io/badge/Ruff-Clean-261230?style=for-the-badge&logo=ruff&logoColor=D7FF64)](#development--testing)

<br/>

**[Architecture](#architecture)** · **[Demo](#video-demo)** · **[Benchmarks](#evaluation--benchmarks)** · **[Engineering](#key-engineering-decisions)** · **[Quickstart](#quickstart)** · **[API](#api-reference)** · **[Config](#configuration)**

</div>

---

> [!IMPORTANT]
> **100% Local Execution:** No Docker required, no cloud LLM APIs, and no LangChain/LlamaIndex wrappers. Every embedding, BM25 token, cross-encoder rerank score, and grounded LLM generation runs locally on your machine via **Ollama**, **ChromaDB**, **rank-bm25**, and **FlashRank**.

## Architecture

```text
Streamlit UI -> FastAPI -> Hybrid Retriever (ChromaDB + BM25 + RRF) -> FlashRank Reranker (ms-marco-MiniLM-L-12-v2) -> Ollama (qwen2.5:3b)
```

<div align="center">
  <img src="assets/pipeline-animated.svg" alt="CiteDocs Animated Hybrid RAG Pipeline" width="100%"/>
</div>

<details>
<summary><b>Interactive Sequence Diagram: Multi-Turn Query Rewrite, Hybrid Rescue &amp; Citation Verification</b> (click to expand)</summary>

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI (/query)
    participant LLM as Ollama (qwen2.5:3b)
    participant RET as HybridRetriever
    participant RER as FlashRank (MiniLM-L-12)

    User->>UI: Ask follow-up + recent chat history (last 6 msgs)
    UI->>API: POST /query {question, mode, top_k, strict_pdf_only, history}

    alt Indexed docs > 0 and history is non-empty
        API->>LLM: rewrite_query(question, trimmed_history, T=0.0)
        LLM-->>API: Standalone search query
    end

    API->>RET: retrieve(search_query, top_k, mode)
    par Dense + Sparse Candidates
        RET->>RET: ChromaDB cosine similarity (1 - distance)
        RET->>RET: BM25Okapi exact/hyphenated token scoring
    end

    alt max_dense < 0.45 AND (dense mode OR top_bm25 < 2.0)
        alt strict_pdf_only = true
            API-->>UI: Refusal ("I cannot answer this based on the provided documents.")
        else strict_pdf_only = false (Adaptive Routing)
            API->>LLM: generate_general(question, compacted_history, T=0.3)
            LLM-->>API: General Knowledge Answer (source="general")
        end
    else In-Domain Match (or BM25 Rescued)
        RET->>RET: Reciprocal Rank Fusion 1/(60 + rank)
        opt mode == "hybrid_rerank"
            RET->>RER: Rerank 15 RRF candidates, filter < 0.15 (keep >= top 1)
            RER-->>RET: Top-K reranked chunks
        end
        API->>LLM: generate_grounded(question, chunks, history, T=0.1)
        LLM-->>API: Answer with [filename, p. X] citations
        API->>API: verify_citations (alphanumeric-normalized filename match)
        API-->>UI: QueryResponse (source="grounded", citations, retrieved_contexts)
    end
```

</details>

---

## Video Demo

> [!TIP]
> **5-Minute Walkthrough:** Watch CiteDocs ingest multi-hundred-page PDFs, resolve exact control codes (`COST02-BP02`) via BM25 + FlashRank, handle multi-turn follow-ups, and switch between `PDF Grounded` and `General Knowledge` / `Strict PDF-Only` modes.
>
> 🔗 **[YouTube Demo Video — Coming Soon]** *(replace with your YouTube URL after uploading)*

---

## Evaluation & Benchmarks

### DeepEval RAG Triad (`llama3:8b` Judge)

<div align="center">
  <img src="assets/deepeval-triad.svg" alt="DeepEval RAG Triad Before vs After FlashRank" width="100%"/>
</div>

| Metric | `hybrid` (RRF) | `hybrid_rerank` (FlashRank) | Delta |
| --- | ---: | ---: | ---: |
| **Faithfulness** | `0.56` | **`0.72`** | **`+0.16`** |
| **Answer Relevancy** | `0.81` | **`0.89`** | **`+0.08`** |
| **Contextual Relevancy** | `0.66` | **`0.74`** | **`+0.08`** |

### 24-Question Deterministic Retrieval Benchmark (`eval/run_eval.py`)

| Mode | Hit@4 | MRR | Refusal Accuracy | p50 Latency (ms) | p95 Latency (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dense` | — | — | — | — | — |
| `hybrid` | — | — | — | — | — |
| `hybrid_rerank` | — | — | — | — | — |

<details>
<summary><b>Commands to Reproduce Both Benchmarks Locally</b></summary>

```bash
# 24-question deterministic benchmark (in-process, strict PDF-only mode)
uv run python eval/run_eval.py --local --strict --top-k 4

# DeepEval RAG Triad benchmark (requires running FastAPI server + llama3:8b in Ollama)
uv run python eval/run_deepeval.py
```

</details>

---

## Key Engineering Decisions

<details open>
<summary><b>1. Batched Ingestion for 900+ Page PDFs (13+ MB Documents)</b></summary>

- **PyMuPDF Page Extraction & Sliding Window:** Extracts 1-based pages (`pymupdf`) and splits into `500`-char chunks (`100`-char overlap) preferring `\n\n`, `. `, then space boundaries.
- **Idempotent Re-Uploads:** Deterministic SHA-256 `doc_id` and `chunk_id` hashes guard against duplicates; existing `doc_id` chunks are safely deleted before re-indexing.
- **Bounded Batching:** Ollama embeddings run in batches of `32` with `truncate=True` (preventing context overflows on dense tables), ChromaDB upserts run in batches of `min(500, get_max_batch_size())`, and the UI upload timeout is set to `600s`.

</details>

<details>
<summary><b>2. Hyphen-Preserving BM25 Tokenization &amp; Auto-Sync</b></summary>

- Standard alphanumeric tokenizers split `COST02-BP02` into `cost02` and `bp02`, causing generic pages mentioning `COST02` or `BP02` to outrank exact matches.
- `tokenize()` in `src/citedocs/ingest.py` emits both the full hyphenated token (`cost02-bp02`, `100-1`) and its parts, plus embeds a `tokenizer_version` inside `data/bm25.pkl` so stale indexes rebuild automatically from ChromaDB on startup without re-embedding PDFs.

</details>

<details>
<summary><b>3. Pre-Fusion BM25 Rescue &amp; Cross-Encoder Reranking</b></summary>

- In `hybrid` and `hybrid_rerank` modes, BM25 runs before gating so exact control-code queries scoring `< 0.45` densely are rescued when `top_bm25_score >= 2.0`.
- In `hybrid_rerank`, `15` RRF candidates are passed to a lazy-loaded FlashRank cross-encoder (`ms-marco-MiniLM-L-12-v2`), filtering out cross-document noise below `0.15` while always preserving at least the top-1 chunk.

</details>

<details>
<summary><b>4. Multi-Turn Query Rewriting, History Compaction &amp; Citation Normalization</b></summary>

- Follow-up queries against indexed PDFs trigger `rewrite_query()` (`T=0.0`) to resolve pronouns (`it`, `that`, `them`) before retrieval.
- `_format_history()` keeps the newest `6` messages, preserves the last user/assistant turn up to `1500` chars, and compacts older assistant replies to `300` chars (`... [truncated]`) so earlier code blocks don't hijack a 3B model on topic switches.
- `verify_citations()` normalizes filenames (`re.sub(r"[^a-z0-9]", "", name.lower())`) so punctuation differences still verify cleanly, and `QueryResponse.retrieved_contexts` exposes exact LLM context for DeepEval.

</details>

<details>
<summary><b>5. FlashRank Dependency Compatibility</b></summary>

- Pins `tokenizers<1.0.0` in `pyproject.toml` so FlashRank's ONNX/WordPiece tokenizer initializes cleanly alongside modern Python `uv` environments.

</details>

---

## Quickstart

### Prerequisites
- **[uv](https://docs.astral.sh/uv/)** and **Python >= 3.11**
- **[Ollama](https://ollama.com/)** running locally at `http://localhost:11434`

```bash
# 1. Pull required local models
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

# 2. Install dependencies into .venv
uv sync

# 3. Start the FastAPI backend
uv run uvicorn citedocs.api:app --host 0.0.0.0 --port 8000 --reload

# 4. Start the Streamlit UI (in a second terminal)
uv run streamlit run ui/app.py
```

---

## API Reference

<details>
<summary><b>FastAPI Endpoints (`/health`, `/ingest`, `/query`, `/documents`)</b></summary>

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Returns service status, indexed document count, and total chunk count |
| `POST` | `/ingest` | Validates and ingests a `.pdf` upload idempotently (`200` / `400` / `500`) |
| `POST` | `/query` | Runs `dense`, `hybrid`, or `hybrid_rerank` retrieval + adaptive generation (`503` on Ollama error) |
| `GET` | `/documents` | Lists indexed documents (`doc_id`, `filename`, `chunks`) |
| `DELETE` | `/documents/{doc_id}` | Removes document chunks from ChromaDB and rebuilds `bm25.pkl` |

</details>

---

## Configuration

<details>
<summary><b>All <code>CITEDOCS_*</code> Environment Variables (<code>src/citedocs/config.py</code>)</b></summary>

| Variable | Default | Description |
| --- | --- | --- |
| `CITEDOCS_DATA_DIR` | `data` | Persistent storage for ChromaDB, `bm25.pkl`, and FlashRank cache |
| `CITEDOCS_OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `CITEDOCS_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CITEDOCS_LLM_MODEL` | `qwen2.5:3b` | Ollama chat & query-rewriting model |
| `CITEDOCS_CHUNK_SIZE` | `500` | Sliding-window chunk size in characters |
| `CITEDOCS_CHUNK_OVERLAP` | `100` | Sliding-window overlap in characters |
| `CITEDOCS_EMBED_BATCH_SIZE` | `32` | Max texts per Ollama embedding request |
| `CITEDOCS_CHROMA_BATCH_SIZE` | `500` | Max chunks per ChromaDB upsert batch |
| `CITEDOCS_CANDIDATE_K` | `10` | Candidate pool size for `dense` and `hybrid` modes |
| `CITEDOCS_RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `CITEDOCS_SIMILARITY_THRESHOLD` | `0.45` | Dense cosine similarity threshold for gating |
| `CITEDOCS_BM25_MIN_SCORE` | `2.0` | Minimum BM25 score to rescue low-dense queries in hybrid modes |
| `CITEDOCS_RERANK_MODEL` | `ms-marco-MiniLM-L-12-v2` | FlashRank cross-encoder reranking model |
| `CITEDOCS_RERANK_CANDIDATE_K` | `15` | RRF candidate pool passed to FlashRank in `hybrid_rerank` |
| `CITEDOCS_RERANK_MIN_SCORE` | `0.15` | Minimum FlashRank score retained after reranking |
| `CITEDOCS_MAX_HISTORY_MESSAGES` | `6` | Maximum recent chat messages forwarded to generation |
| `CITEDOCS_OLLAMA_KEEP_ALIVE` | `15m` | Ollama model keep-alive duration |

</details>

---

## Development & Testing

<details>
<summary><b>Project Structure &amp; Offline Test Suite (22 Passed)</b></summary>

```text
LocalRAG/
├── assets/                 # Animated SVG hero, pipeline diagram, and DeepEval chart
├── eval/
│   ├── build_eval_set.py   # Ground-truth dataset builder from indexed ChromaDB chunks
│   ├── eval_set.json       # 24-question benchmark (answerable + out-of-domain)
│   ├── run_deepeval.py     # DeepEval RAG Triad runner (llama3:8b judge)
│   └── run_eval.py         # Deterministic dense vs. hybrid vs. hybrid_rerank benchmark
├── src/citedocs/
│   ├── api.py              # FastAPI endpoints with lifespan init & 503/500 error handling
│   ├── config.py           # Pydantic BaseSettings (CITEDOCS_* prefix)
│   ├── generator.py        # Grounded/general generation, rewrite_query, citation verifier
│   ├── ingest.py           # PyMuPDF extraction, batched embeddings/upserts, BM25 sync
│   ├── reranker.py         # Lazy-loading FlashRank cross-encoder reranker
│   ├── retriever.py        # Dense, BM25 rescue gate, RRF fusion, hybrid_rerank
│   └── schemas.py          # Pydantic v2 request/response schemas
├── tests/                  # Offline pytest suite (mocked Ollama & FlashRank)
│   ├── test_api.py
│   ├── test_chunking.py
│   ├── test_reranker.py
│   └── test_rrf.py
├── ui/app.py               # Streamlit chat UI, mode controls & document manager
└── pyproject.toml          # uv dependencies, pytest, and ruff configuration
```

```bash
uv run ruff check .
uv run pytest -v
```

</details>
