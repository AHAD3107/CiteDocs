"""Pydantic v2 request and response schemas for CiteDocs."""

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Single conversational turn in multi-turn chat history."""

    role: Literal["user", "assistant"]
    content: str


class Citation(BaseModel):
    """A verified source citation linked to an indexed document page."""

    filename: str
    page: int = Field(..., ge=1)
    snippet: str
    score: float


class IngestResponse(BaseModel):
    """Response returned after indexing a PDF document."""

    doc_id: str
    filename: str
    pages: int = Field(..., ge=0)
    chunks: int = Field(..., ge=0)


class DocumentInfo(BaseModel):
    """Summary metadata for an indexed document."""

    doc_id: str
    filename: str
    chunks: int = Field(..., ge=0)


class QueryRequest(BaseModel):
    """Query payload submitted to the RAG endpoint."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)
    mode: Literal["dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    strict_pdf_only: bool = False
    history: list[ChatMessage] = Field(default_factory=list)


class QueryResponse(BaseModel):
    """Answer payload with adaptive source routing, citations, and latency."""

    answer: str
    refused: bool = False
    source: Literal["grounded", "general"] = "general"
    citations: list[Citation] = Field(default_factory=list)
    retrieved_contexts: list[str] = Field(default_factory=list)
    latency_ms: float = Field(..., ge=0.0)
