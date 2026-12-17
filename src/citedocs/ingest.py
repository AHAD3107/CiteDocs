"""PDF extraction, sliding-window chunking, and synchronized ChromaDB + BM25 indexing."""

from __future__ import annotations

import hashlib
import logging
import pickle
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import ollama
import pymupdf as fitz
from rank_bm25 import BM25Okapi

from citedocs.config import Settings
from citedocs.schemas import DocumentInfo, IngestResponse

logger = logging.getLogger(__name__)
COLLECTION_NAME = "citedocs"
BM25_TOKENIZER_VERSION = 2
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercased tokens, keeping hyphenated codes and split parts."""
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(part for part in tok.split("-") if part)
    return tokens


def make_doc_id(filename: str) -> str:
    """Return a deterministic SHA-256 document ID derived from the filename."""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()


def make_chunk_id(filename: str, page: int, chunk_idx: int) -> str:
    """Return a deterministic SHA-256 chunk ID derived from filename, page, and chunk index."""
    raw = f"{filename}:{page}:{chunk_idx}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract_pdf_pages(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """Extract text page-by-page from PDF bytes with 1-based page numbers."""
    if not pdf_bytes:
        raise ValueError("Empty PDF payload.")

    pages: list[tuple[int, str]] = []
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for idx, page in enumerate(doc, start=1):
            text = page.get_text("text") or ""
            pages.append((idx, text))
    return pages


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """Split text using a sliding window, preferring paragraph, sentence, then space splits."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative.")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    total_len = len(cleaned)
    effective_overlap = min(chunk_overlap, chunk_size - 1)

    while start < total_len:
        end = min(start + chunk_size, total_len)

        if end == total_len:
            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(piece)
            break

        window = cleaned[start:end]
        split_end = end

        for delim, keep_len in (("\n\n", 0), (". ", 1), (" ", 0)):
            pos = window.rfind(delim)
            if pos != -1 and (pos + keep_len) > effective_overlap:
                split_end = start + pos + keep_len
                break

        piece = cleaned[start:split_end].strip()
        if piece:
            chunks.append(piece)

        next_start = split_end - effective_overlap
        if next_start <= start:
            next_start = start + 1
        while next_start < total_len and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


@dataclass
class BM25Index:
    """In-memory representation of the persisted BM25 index and aligned chunk records."""

    bm25: BM25Okapi | None
    chunk_ids: list[str]
    documents: list[str]
    metadatas: list[dict[str, Any]]


class IndexStore:
    """Manages synchronized ChromaDB vector storage and pickled BM25 sparse index."""

    def __init__(
        self,
        settings: Settings | None = None,
        ollama_client: Any | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.ollama_client = ollama_client or ollama.Client(host=self.settings.ollama_host)

        Path(self.settings.data_dir).mkdir(parents=True, exist_ok=True)
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))
        self._chroma = self.chroma_client
        self.collection = self.chroma_client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        self._sync_bm25_on_startup()

    def _sync_bm25_on_startup(self) -> None:
        """Rebuild stale or missing BM25 pickle from ChromaDB without re-embedding."""
        if self.settings.bm25_path.exists():
            try:
                with self.settings.bm25_path.open("rb") as fh:
                    payload = pickle.load(fh)
                if payload.get("tokenizer_version") == BM25_TOKENIZER_VERSION:
                    return
            except Exception:
                logger.warning("Existing BM25 index unreadable; rebuilding from ChromaDB.")
            logger.info("Rebuilding BM25 index from ChromaDB for updated tokenization.")
            self.rebuild_bm25()
        elif self.collection.count() > 0:
            logger.info("Building missing BM25 index from existing ChromaDB chunks.")
            self.rebuild_bm25()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches using Ollama with ``truncate=True``."""
        if not texts:
            return []

        embeddings: list[list[float]] = []
        batch_size = max(1, self.settings.embed_batch_size)
        total_batches = (len(texts) + batch_size - 1) // batch_size

        for batch_idx, offset in enumerate(range(0, len(texts), batch_size), start=1):
            batch = texts[offset : offset + batch_size]
            logger.info(
                "Embedding batch %d/%d (%d texts)",
                batch_idx,
                total_batches,
                len(batch),
            )
            response = self.ollama_client.embed(
                model=self.settings.embed_model,
                input=batch,
                truncate=True,
            )
            batch_vectors = (
                response["embeddings"]
                if isinstance(response, dict)
                else response.embeddings
            )
            embeddings.extend(list(vec) for vec in batch_vectors)
        return embeddings

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Backward-compatible alias for :meth:`embed`."""
        return self.embed(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        vectors = self.embed([text])
        if not vectors:
            raise ValueError("Embedding model returned no vector for query.")
        return vectors[0]

    def ingest_pdf(self, filename: str, pdf_bytes: bytes) -> IngestResponse:
        """Extract, chunk, embed, and index a PDF document idempotently."""
        pages = extract_pdf_pages(pdf_bytes)
        doc_id = make_doc_id(filename)

        chunk_ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for page_num, page_text in pages:
            page_chunks = chunk_text(
                page_text,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
            for chunk_idx, chunk in enumerate(page_chunks):
                chunk_ids.append(make_chunk_id(filename, page_num, chunk_idx))
                documents.append(chunk)
                metadatas.append(
                    {
                        "doc_id": doc_id,
                        "filename": filename,
                        "page": page_num,
                        "chunk_idx": chunk_idx,
                    }
                )

        logger.info("Ingesting '%s': %d pages, %d chunks", filename, len(pages), len(documents))

        # Guard delete when collection is empty or doc_id does not yet exist.
        if self.collection.count() > 0:
            existing = self.collection.get(where={"doc_id": doc_id}, include=[])
            if existing.get("ids"):
                self.collection.delete(where={"doc_id": doc_id})

        if documents:
            embeddings = self.embed(documents)
            max_chroma_batch = (
                self.chroma_client.get_max_batch_size()
                if hasattr(self.chroma_client, "get_max_batch_size")
                else self.settings.chroma_batch_size
            )
            upsert_batch_size = max(1, min(self.settings.chroma_batch_size, max_chroma_batch))
            total_batches = (len(documents) + upsert_batch_size - 1) // upsert_batch_size

            for batch_idx, offset in enumerate(
                range(0, len(documents), upsert_batch_size),
                start=1,
            ):
                end = min(offset + upsert_batch_size, len(documents))
                logger.info(
                    "Upserting ChromaDB batch %d/%d (%d chunks) for '%s'",
                    batch_idx,
                    total_batches,
                    end - offset,
                    filename,
                )
                self.collection.upsert(
                    ids=chunk_ids[offset:end],
                    documents=documents[offset:end],
                    embeddings=embeddings[offset:end],
                    metadatas=metadatas[offset:end],
                )

        self.rebuild_bm25()
        logger.info(
            "Finished indexing '%s' (%d pages, %d chunks)",
            filename,
            len(pages),
            len(documents),
        )

        return IngestResponse(
            doc_id=doc_id,
            filename=filename,
            pages=len(pages),
            chunks=len(documents),
        )

    def delete_document(self, doc_id: str) -> bool:
        """Delete all chunks for ``doc_id`` and rebuild BM25. Returns True if any existed."""
        existing = self.collection.get(where={"doc_id": doc_id}, include=[])
        if not existing["ids"]:
            return False

        self.collection.delete(where={"doc_id": doc_id})
        self.rebuild_bm25()
        return True

    def list_documents(self) -> list[DocumentInfo]:
        """Return summary metadata for every indexed document."""
        if self.collection.count() == 0:
            return []

        records = self.collection.get(include=["metadatas"])
        counts: dict[str, dict[str, Any]] = {}
        for meta in records.get("metadatas") or []:
            if not meta:
                continue
            doc_id = str(meta["doc_id"])
            if doc_id not in counts:
                counts[doc_id] = {"filename": str(meta["filename"]), "chunks": 0}
            counts[doc_id]["chunks"] += 1

        docs = [
            DocumentInfo(doc_id=doc_id, filename=info["filename"], chunks=info["chunks"])
            for doc_id, info in counts.items()
        ]
        docs.sort(key=lambda d: d.filename.lower())
        return docs

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return self.collection.count()

    def rebuild_bm25(self) -> BM25Index:
        """Rebuild and pickle the BM25 index from all chunks currently in ChromaDB."""
        if self.collection.count() == 0:
            payload: dict[str, Any] = {
                "tokenizer_version": BM25_TOKENIZER_VERSION,
                "bm25": None,
                "chunk_ids": [],
                "documents": [],
                "metadatas": [],
            }
        else:
            records = self.collection.get(include=["documents", "metadatas"])
            chunk_ids = list(records.get("ids") or [])
            documents = list(records.get("documents") or [])
            metadatas = [dict(m) for m in (records.get("metadatas") or [])]

            tokenized = [tokenize(doc) for doc in documents]
            bm25 = BM25Okapi(tokenized) if tokenized else None
            payload = {
                "tokenizer_version": BM25_TOKENIZER_VERSION,
                "bm25": bm25,
                "chunk_ids": chunk_ids,
                "documents": documents,
                "metadatas": metadatas,
            }

        self.settings.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        with self.settings.bm25_path.open("wb") as fh:
            pickle.dump(payload, fh)

        return BM25Index(
            bm25=payload["bm25"],
            chunk_ids=payload["chunk_ids"],
            documents=payload["documents"],
            metadatas=payload["metadatas"],
        )

    def load_bm25(self) -> BM25Index:
        """Load the pickled BM25 index, rebuilding from ChromaDB if missing or stale."""
        if not self.settings.bm25_path.exists():
            return self.rebuild_bm25()

        with self.settings.bm25_path.open("rb") as fh:
            payload = pickle.load(fh)

        if payload.get("tokenizer_version") != BM25_TOKENIZER_VERSION:
            return self.rebuild_bm25()

        return BM25Index(
            bm25=payload.get("bm25"),
            chunk_ids=list(payload.get("chunk_ids") or []),
            documents=list(payload.get("documents") or []),
            metadatas=list(payload.get("metadatas") or []),
        )
