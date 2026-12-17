<div align="center">

<img src="assets/hero-banner.svg" alt="CiteDocs — Local Citation-Verified Hybrid RAG" width="100%"/>

<br/>

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/uv-Package_Manager-DE5FE9?style=for-the-badge&logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Cosine_HNSW-FC6D26?style=for-the-badge)](https://www.trychroma.com/)
[![FlashRank](https://img.shields.io/badge/FlashRank-MiniLM--L--12-F59E0B?style=for-the-badge)](https://github.com/PrithivirajDamodaran/FlashRank)
[![Ollama](https://img.shields.io/badge/Ollama-qwen2.5:3b-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.com/)
[![Pytest](https://img.shields.io/badge/Pytest-22_Passed-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](#development--testing)
[![Ruff](https://img.shields.io/badge/Ruff-All_Checks_Passed-261230?style=for-the-badge&logo=ruff&logoColor=D7FF64)](#development--testing)

<br/>

**[Overview](#overview)** · **[Capabilities](#key-capabilities)** · **[Architecture](#system-architecture)** · **[Workflow](#end-to-end-workflow)** · **[Benchmarks](#evaluation--benchmarks)** · **[Engineering](#engineering-decisions)** · **[Structure](#project-structure)** · **[Quickstart](#quickstart)**

</div>

---

## Overview

**CiteDocs** is a 100% local, citation-verified hybrid RAG application engineered from scratch without Docker, cloud LLM APIs, or heavy orchestration wrappers (no LangChain/LlamaIndex). It combines dense semantic retrieval (**ChromaDB + `nomic-embed-text`**), hyphen-preserving sparse keyword search (**`BM25Okapi`**), **Reciprocal Rank Fusion (RRF)**, and local **FlashRank** cross-encoder reranking before generating inline-cited answers with **Ollama (`qwen2.5:3b`)**.

> [!IMPORTANT]
> **Built for Verifiability & Scale:** Tested against multi-hundred-page technical PDFs (including the 1,100+ page AWS Well-Architected Framework and NIST AI RMF 1.0), CiteDocs verifies every inline `[filename, p. X]` tag against retrieved chunks and exposes `retrieved_contexts` for automated RAG Triad evaluation.

---

## Key Capabilities

| Capability | Implementation | Engineering Impact |
| :--- | :--- | :--- |
| **Hybrid Retrieval + RRF** | ChromaDB cosine similarity (`1 - distance`) + `BM25Okapi` fused via `1 / (60 + rank)` | Balances semantic recall with exact alphanumeric control-code precision |
| **BM25 Rescue Gate** | Runs BM25 before gating in hybrid modes (`bm25_min_score = 2.0`) | Prevents dense threshold (`0.45`) from dropping exact IDs like `COST02-BP02` |
| **Cross-Encoder Reranking** | Lazy-loaded FlashRank `ms-marco-MiniLM-L-12-v2` on top `15` RRF candidates | Filters cross-document noise (`< 0.15`), boosting DeepEval Faithfulness by `+0.16` |
| **Citation Verification** | Regex `\[([^,\]]+),\s*p\.\s*(\d+)\]` + alphanumeric filename normalization | Matches `[NIST AI 100-1 (1).pdf, p. 12]` to `nist.ai.100-1 (1).pdf` reliably |
| **Adaptive Routing** | `grounded` vs. `general` fallback + `Strict PDF-only mode` toggle | Answers everyday/coding prompts naturally or enforces strict PDF refusal |
| **Multi-Turn Memory** | Standalone `rewrite_query()` (`T=0.0`) + compacted history (`6` msgs, `300`-char cap on older turns) | Keeps `qwen2.5:3b` focused during topic switches without context hijack |
| **Large-PDF Batching** | `embed_batch_size=32` (`truncate=True`), `chroma_batch_size=500`, `600s` UI timeout | Indexes 13+ MB / 900+ page PDFs idempotently without OOMs or timeouts |

---

## System Architecture

```text
Streamlit UI -> FastAPI -> Hybrid Retriever (ChromaDB + BM25 + RRF) -> FlashRank Reranker (ms-marco-MiniLM-L-12-v2) -> Ollama (qwen2.5:3b)
```

<div align="center">
  <img src="assets/system-architecture.svg" alt="CiteDocs Layered System Architecture" width="100%"/>
</div>

---

## End-to-End Workflow

<div align="center">
  <img src="assets/pipeline-animated.svg" alt="CiteDocs Animated End-to-End Workflow" width="100%"/>
</div>

<details>
<summary><b>Interactive Sequence Diagram: Query Rewriting, Hybrid Rescue &amp; Citation Verification</b> (click to expand)</summary>

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant UI as Streamlit UI
    participant API as FastAPI (/query)
    participant LLM as Ollama (qwen2.5:3b)
    participant RET as HybridRetriever
    participant RER as FlashRank (MiniLM-L-12)

    User->>UI: Prompt + recent chat history (last 6 messages)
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
> **5-Minute Live Walkthrough:** Demonstrates large-PDF indexing, `COST02-BP02` hybrid+rerank lookup, multi-turn follow-ups, `Strict PDF-only` refusal vs. general fallback, and automated test/DeepEval verification.
>
> 🔗 **[YouTube Demo Video — Coming Soon]** *(replace with your YouTube URL once uploaded)*

---

## Evaluation & Benchmarks

### 1. DeepEval RAG Triad (`llama3:8b` Judge)

<div align="center">
  <img src="assets/deepeval-triad.svg" alt="DeepEval RAG Triad Before vs After FlashRank" width="100%"/>
</div>

| Metric | `hybrid` (RRF) | `hybrid_rerank` (FlashRank) | Delta |
| :--- | :---: | :---: | :---: |
| **Faithfulness** | `0.56` | **`0.72`** | **`+0.16`** |
| **Answer Relevancy** | `0.81` | **`0.89`** | **`+0.08`** |
| **Contextual Relevancy** | `0.66` | **`0.74`** | **`+0.08`** |

### 2. 24-Question Deterministic Retrieval Benchmark (`eval/run_eval.py`)

| Mode | Hit@4 | MRR | Refusal Accuracy | p50 Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | — | — | — | — | — |
| `hybrid` | — | — | — | — | — |
| `hybrid_rerank` | — | — | — | — | — |

<details>
<summary><b>Commands to Reproduce Both Evaluations Locally</b></summary>

```bash
# 24-question deterministic benchmark (in-process, strict PDF-only mode)
uv run python eval/run_eval.py --local --strict --top-k 4

# DeepEval RAG Triad benchmark (requires running FastAPI server + llama3:8b in Ollama)
uv run python eval/run_deepeval.py
```

</details>

---

## Engineering Decisions

| Challenge | Solution Implemented | Location |
| :--- | :--- | :--- |
| **900+ page PDFs timing out or OOMing** | Chunked `embed()` in batches of `32` (`truncate=True`), chunked ChromaDB `upsert()` (`<= 500`), and `600s` UI timeout | [`src/citedocs/ingest.py`](src/citedocs/ingest.py) |
| **Hyphenated IDs (`COST02-BP02`) splitting poorly** | Preserve whole hyphenated tokens alongside split parts + versioned `bm25.pkl` auto-rebuild from ChromaDB on startup | [`src/citedocs/ingest.py`](src/citedocs/ingest.py) |
| **Multi-turn topic switching on a 3B model** | Rewrite follow-ups when docs exist (`T=0.0`), keep newest `6` messages, compact older assistant turns > `300` chars | [`src/citedocs/generator.py`](src/citedocs/generator.py) |
| **Strict filename tag mismatches** | Strip non-alphanumerics during citation matching (`[NIST AI 100-1 (1).pdf, p. 12]` -> `nist.ai.100-1 (1).pdf`) | [`src/citedocs/generator.py`](src/citedocs/generator.py) |
| **FlashRank tokenizer compatibility** | Pinned `tokenizers<1.0.0` in `pyproject.toml` and lazy-loaded `Ranker` under `data/flashrank` | [`pyproject.toml`](pyproject.toml), [`src/citedocs/reranker.py`](src/citedocs/reranker.py) |

---

## Project Structure

```text
LocalRAG/
├── assets/
│   ├── deepeval-triad.svg        # Animated DeepEval RAG Triad comparison chart
│   ├── hero-banner.svg           # Animated hero banner
│   ├── pipeline-animated.svg     # Animated end-to-end query & citation flow
│   └── system-architecture.svg   # Layered system architecture diagram
├── eval/
│   ├── build_eval_set.py         # Ground-truth eval builder from indexed ChromaDB chunks
│   ├── eval_set.json             # 24-question benchmark (answerable + out-of-domain)
│   ├── run_deepeval.py           # DeepEval RAG Triad runner (llama3:8b judge)
│   └── run_eval.py               # Dense vs. hybrid vs. hybrid_rerank CLI benchmark
├── src/citedocs/
│   ├── __init__.py
│   ├── api.py                    # FastAPI lifespan + /health, /ingest, /query, /documents
│   ├── config.py                 # Pydantic BaseSettings (CITEDOCS_* env prefix)
│   ├── generator.py              # Grounded/general Ollama chat, rewrite_query & verifier
│   ├── ingest.py                 # PyMuPDF extraction, chunking, batched ChromaDB + BM25
│   ├── reranker.py               # Lazy-loading FlashRank cross-encoder reranker
│   ├── retriever.py              # Cosine + BM25 rescue gate + RRF + FlashRank pooling
│   └── schemas.py                # Pydantic v2 request/response schemas
├── tests/                        # Offline pytest suite (mocked Ollama & FlashRank)
│   ├── test_api.py
│   ├── test_chunking.py
│   ├── test_reranker.py
│   └── test_rrf.py
├── ui/
│   └── app.py                    # Streamlit chat UI, mode controls & document manager
├── .gitignore
├── pyproject.toml                # uv dependencies, hatchling build, pytest & ruff config
├── uv.lock
└── README.md
```

---

## Quickstart

### Prerequisites
- **[uv](https://docs.astral.sh/uv/)** and **Python >= 3.11**
- **[Ollama](https://ollama.com/)** running locally at `http://localhost:11434`

```bash
# 1. Pull required local Ollama models
ollama pull nomic-embed-text
ollama pull qwen2.5:3b

# 2. Install all dependencies into .venv
uv sync

# 3. Start the FastAPI backend
uv run uvicorn citedocs.api:app --host 0.0.0.0 --port 8000 --reload

# 4. Start the Streamlit UI (in a separate terminal)
uv run streamlit run ui/app.py
```

---

## API Reference & Configuration

<details>
<summary><b>REST API Endpoints (<code>src/citedocs/api.py</code>)</b></summary>

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns `{"status": "ok", "documents": ..., "chunks": ...}` |
| `POST` | `/ingest` | Validates and indexes a `.pdf` file idempotently (`400` bad PDF, `500` ingestion error) |
| `POST` | `/query` | Executes `dense`, `hybrid`, or `hybrid_rerank` retrieval + adaptive generation (`503` on Ollama error) |
| `GET` | `/documents` | Lists all indexed documents (`doc_id`, `filename`, `chunks`) |
| `DELETE` | `/documents/{doc_id}` | Deletes document chunks from ChromaDB and rebuilds `bm25.pkl` |

</details>

<details>
<summary><b>Environment Configuration (<code>CITEDOCS_*</code> Variables)</b></summary>

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CITEDOCS_DATA_DIR` | `data` | Persistent directory for ChromaDB, `bm25.pkl`, and FlashRank cache |
| `CITEDOCS_OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `CITEDOCS_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CITEDOCS_LLM_MODEL` | `qwen2.5:3b` | Ollama chat & query-rewriting model |
| `CITEDOCS_CHUNK_SIZE` | `500` | Sliding-window chunk size in characters |
| `CITEDOCS_CHUNK_OVERLAP` | `100` | Sliding-window overlap in characters |
| `CITEDOCS_EMBED_BATCH_SIZE` | `32` | Max texts per Ollama embedding call |
| `CITEDOCS_CHROMA_BATCH_SIZE` | `500` | Max chunks per ChromaDB upsert batch |
| `CITEDOCS_CANDIDATE_K` | `10` | Candidate pool size for `dense` and `hybrid` modes |
| `CITEDOCS_RRF_K` | `60` | Reciprocal Rank Fusion smoothing constant |
| `CITEDOCS_SIMILARITY_THRESHOLD` | `0.45` | Dense cosine similarity gating threshold |
| `CITEDOCS_BM25_MIN_SCORE` | `2.0` | Minimum BM25 score to rescue low-dense queries in hybrid modes |
| `CITEDOCS_RERANK_MODEL` | `ms-marco-MiniLM-L-12-v2` | FlashRank cross-encoder reranking model |
| `CITEDOCS_RERANK_CANDIDATE_K` | `15` | RRF candidate pool passed to FlashRank in `hybrid_rerank` |
| `CITEDOCS_RERANK_MIN_SCORE` | `0.15` | Minimum FlashRank score retained after reranking |
| `CITEDOCS_MAX_HISTORY_MESSAGES` | `6` | Maximum recent chat messages forwarded to generation |
| `CITEDOCS_OLLAMA_KEEP_ALIVE` | `15m` | Ollama model keep-alive duration |

</details>

<details>
<summary><b>Development &amp; Testing (Offline Verification)</b></summary>

```bash
# Lint all modules, tests, eval scripts, and Streamlit UI
uv run ruff check .

# Run full offline unit & API integration suite (22 tests, mocked Ollama & FlashRank)
uv run pytest -v
```

</details>
