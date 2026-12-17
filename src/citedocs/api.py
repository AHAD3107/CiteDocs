"""FastAPI backend exposing CiteDocs ingestion, retrieval, query, and document routes."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pymupdf as fitz
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status

from citedocs.config import Settings
from citedocs.generator import (
    OLLAMA_EXCEPTIONS,
    REFUSAL_TEXT,
    GroundedGenerator,
    OllamaServiceError,
)
from citedocs.ingest import IndexStore
from citedocs.reranker import CrossEncoderReranker
from citedocs.retriever import HybridRetriever
from citedocs.schemas import DocumentInfo, IngestResponse, QueryRequest, QueryResponse

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    ollama_client: Any | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    runtime_settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        store = IndexStore(settings=runtime_settings, ollama_client=ollama_client)
        runtime_reranker = reranker or CrossEncoderReranker(settings=runtime_settings)
        retriever = HybridRetriever(
            store=store,
            settings=runtime_settings,
            reranker=runtime_reranker,
        )
        generator = GroundedGenerator(settings=runtime_settings, ollama_client=ollama_client)

        fastapi_app.state.settings = runtime_settings
        fastapi_app.state.store = store
        fastapi_app.state.reranker = runtime_reranker
        fastapi_app.state.retriever = retriever
        fastapi_app.state.generator = generator
        yield

    fastapi_app = FastAPI(
        title="CiteDocs API",
        version="0.1.0",
        description="Local, citation-verified hybrid RAG API.",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        store: IndexStore = request.app.state.store
        return {
            "status": "ok",
            "documents": len(store.list_documents()),
            "chunks": store.count(),
        }

    @fastapi_app.post("/ingest", response_model=IngestResponse)
    async def ingest(request: Request, file: UploadFile = File(...)) -> IngestResponse:
        if not file.filename:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file must have a filename.",
            )

        safe_name = Path(file.filename).name
        if not safe_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files (.pdf) are supported.",
            )

        pdf_bytes = await file.read()
        if not pdf_bytes or not pdf_bytes.lstrip().startswith(b"%PDF"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty or not a valid PDF.",
            )

        store: IndexStore = request.app.state.store
        try:
            return store.ingest_pdf(safe_name, pdf_bytes)
        except fitz.FileDataError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Failed to parse PDF: {exc}",
            ) from exc
        except Exception as exc:
            logger.exception("Ingestion error for '%s'", safe_name)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Ingestion error: {exc}",
            ) from exc

    @fastapi_app.post("/query", response_model=QueryResponse)
    def query(request: Request, payload: QueryRequest) -> QueryResponse:
        start = time.perf_counter()
        store: IndexStore = request.app.state.store
        retriever: HybridRetriever = request.app.state.retriever
        generator: GroundedGenerator = request.app.state.generator

        try:
            if store.collection.count() > 0 and payload.history:
                search_query = generator.rewrite_query(payload.question, payload.history)
            else:
                search_query = payload.question

            retrieval = retriever.retrieve(
                question=search_query,
                top_k=payload.top_k,
                mode=payload.mode,
            )

            if retrieval.refused:
                if payload.strict_pdf_only:
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    return QueryResponse(
                        answer=REFUSAL_TEXT,
                        refused=True,
                        source="general",
                        citations=[],
                        retrieved_contexts=[],
                        latency_ms=latency_ms,
                    )
                answer, citations = generator.generate_general(
                    payload.question,
                    history=payload.history,
                )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                return QueryResponse(
                    answer=answer,
                    refused=False,
                    source="general",
                    citations=citations,
                    retrieved_contexts=[],
                    latency_ms=latency_ms,
                )

            generation = generator.generate(
                question=payload.question,
                chunks=retrieval.chunks,
                strict_pdf_only=payload.strict_pdf_only,
                history=payload.history,
            )
        except (OllamaServiceError, *OLLAMA_EXCEPTIONS) as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc) or type(exc).__name__,
            ) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        retrieved_contexts = (
            [c.text for c in retrieval.chunks]
            if not generation.refused and generation.source == "grounded"
            else []
        )

        return QueryResponse(
            answer=generation.answer,
            refused=generation.refused,
            source=generation.source,
            citations=generation.citations,
            retrieved_contexts=retrieved_contexts,
            latency_ms=latency_ms,
        )

    @fastapi_app.get("/documents", response_model=list[DocumentInfo])
    def list_documents(request: Request) -> list[DocumentInfo]:
        store: IndexStore = request.app.state.store
        return store.list_documents()

    @fastapi_app.delete("/documents/{doc_id}")
    def delete_document(request: Request, doc_id: str) -> dict[str, Any]:
        store: IndexStore = request.app.state.store
        deleted = store.delete_document(doc_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        return {"deleted": True, "doc_id": doc_id}

    return fastapi_app


app = create_app()
