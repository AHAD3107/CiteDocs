"""Adaptive grounded and general LLM generation via Ollama with citation verification."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import httpx
import ollama

from citedocs.config import Settings
from citedocs.retriever import RetrievalResult, RetrievedChunk
from citedocs.schemas import ChatMessage, Citation

OLLAMA_EXCEPTIONS = (
    ollama.RequestError,
    ollama.ResponseError,
    httpx.HTTPError,
    ConnectionError,
    TimeoutError,
    OSError,
)


class OllamaServiceError(Exception):
    """Raised when the local Ollama client fails due to connection or model errors."""


INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"
REFUSAL_TEXT = "I cannot answer this based on the provided documents."
CITATION_RE = re.compile(r"\[([^,\]]+),\s*p\.\s*(\d+)\]")

GROUNDED_SYSTEM_PROMPT = (
    "You are CiteDocs, a strictly grounded document assistant.\n"
    "Answer the user's question using ONLY the provided context snippets.\n"
    "Rules:\n"
    "1. Cite every factual claim inline using the exact tag format [filename, p. X] "
    "matching the source header.\n"
    "2. Do not use outside knowledge, assumptions, or unstated facts.\n"
    "3. If the provided context does not contain enough information to answer the question, "
    f'reply with this exact token and nothing else: "{INSUFFICIENT_CONTEXT}"\n'
    "4. Only put the exact PDF filename from the context header inside [filename, p. X]—"
    "never put section IDs or control codes (such as COST02-BP02) in place of the filename."
)

GENERAL_SYSTEM_PROMPT = (
    "You are CiteDocs, a helpful, concise AI assistant.\n"
    "Answer the user's question clearly and directly using your general knowledge.\n"
    "When the user uses pronouns like 'it', 'this', or 'that', always resolve them to the "
    "topic of the immediately preceding turn unless the user specifies otherwise.\n"
    "Do not fabricate document citations."
)

REWRITE_SYSTEM_PROMPT = (
    "Rewrite the latest user question into a single concise, standalone search query by "
    "resolving pronouns (such as 'it', 'that', 'they', or 'them') using the recent chat "
    "history. Return ONLY the rewritten query string with no explanation or quotes."
)


@dataclass
class GenerationResult:
    """Result of adaptive answer generation and citation verification."""

    answer: str
    refused: bool
    citations: list[Citation]
    source: Literal["grounded", "general"] = "general"


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with ``[filename, p. X]`` headers for the prompt."""
    sections: list[str] = []
    for chunk in chunks:
        sections.append(f"[{chunk.filename}, p. {chunk.page}]\n{chunk.text}")
    return "\n\n---\n\n".join(sections)


def _normalize_filename(name: str) -> str:
    """Normalize a filename by lowercasing and stripping non-alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def verify_citations(answer: str, chunks: list[RetrievedChunk]) -> list[Citation]:
    """Extract ``[filename, p. X]`` tags and verify against retrieved chunks.

    Falls back to returning all retrieved chunks if regex verification finds zero matches.
    """
    source_map: dict[tuple[str, int], RetrievedChunk] = {}
    for chunk in chunks:
        key = (_normalize_filename(chunk.filename), chunk.page)
        if key not in source_map:
            source_map[key] = chunk

    verified: list[Citation] = []
    seen: set[tuple[str, int]] = set()

    for match in CITATION_RE.finditer(answer):
        filename = match.group(1).strip()
        page = int(match.group(2))
        key = (_normalize_filename(filename), page)
        if key in source_map and key not in seen:
            seen.add(key)
            chunk = source_map[key]
            verified.append(
                Citation(
                    filename=chunk.filename,
                    page=chunk.page,
                    snippet=chunk.text,
                    score=chunk.score,
                )
            )

    if not verified and chunks:
        return [
            Citation(
                filename=chunk.filename,
                page=chunk.page,
                snippet=chunk.text,
                score=chunk.score,
            )
            for chunk in chunks
        ]

    return verified


def _extract_content(response: Any) -> str:
    """Extract assistant message content from an Ollama chat response object or dict."""
    try:
        if isinstance(response, dict):
            return str(response["message"]["content"]).strip()
        return str(response.message.content).strip()
    except (AttributeError, KeyError, TypeError) as exc:
        raise OllamaServiceError(f"Unexpected Ollama response format: {exc}") from exc


HistoryInput = Sequence[ChatMessage | dict[str, Any]] | None


class GroundedGenerator:
    """Generates grounded PDF-cited answers with adaptive general-knowledge fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        ollama_client: Any | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.ollama_client = ollama_client or ollama.Client(host=self.settings.ollama_host)

    def _format_history(self, history: HistoryInput) -> list[dict[str, str]]:
        """Slice the newest ``max_history_messages`` and compact older assistant turns."""
        if not history or self.settings.max_history_messages <= 0:
            return []
        recent = list(history)[-self.settings.max_history_messages :]
        cutoff = max(0, len(recent) - 2)
        formatted: list[dict[str, str]] = []
        for idx, msg in enumerate(recent):
            if isinstance(msg, dict):
                role = str(msg["role"])
                content = str(msg["content"])
            else:
                role = msg.role
                content = msg.content

            if idx >= cutoff:
                if len(content) > 1500:
                    content = content[:1500]
            elif role == "assistant" and len(content) > 300:
                content = f"{content[:300]}... [truncated]"

            formatted.append({"role": role, "content": content})
        return formatted

    def _chat(self, messages: list[dict[str, str]], temperature: float) -> str:
        """Invoke Ollama chat and wrap transport/model errors as ``OllamaServiceError``."""
        try:
            response = self.ollama_client.chat(
                model=self.settings.llm_model,
                messages=messages,
                options={"temperature": temperature},
                keep_alive=self.settings.ollama_keep_alive,
            )
        except OLLAMA_EXCEPTIONS as exc:
            message = str(exc) or type(exc).__name__
            raise OllamaServiceError(message) from exc
        return _extract_content(response)

    def rewrite_query(self, question: str, history: HistoryInput) -> str:
        """Rewrite a follow-up question into a standalone search query using recent history."""
        trimmed_history = self._format_history(history)
        if not trimmed_history:
            return question

        history_lines = "\n".join(
            f"{msg['role'].capitalize()}: {msg['content']}" for msg in trimmed_history
        )
        rewritten = self._chat(
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Chat history:\n{history_lines}\n\n"
                        f"Follow-up question: {question}\n\n"
                        "Standalone search query:"
                    ),
                },
            ],
            temperature=0.0,
        )
        cleaned = rewritten.strip().strip('"').strip("'")
        return cleaned or question

    def generate_grounded(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: HistoryInput = None,
    ) -> tuple[str, list[Citation]]:
        """Generate a PDF-grounded answer with inline ``[filename, p. X]`` citations."""
        context_block = format_context(chunks)
        user_prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {question}\n\n"
            "Answer (with inline [filename, p. X] citations):"
        )
        trimmed_history = self._format_history(history)

        raw_answer = self._chat(
            messages=[
                {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                *trimmed_history,
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        if (
            not raw_answer
            or INSUFFICIENT_CONTEXT in raw_answer
            or REFUSAL_TEXT in raw_answer
        ):
            return INSUFFICIENT_CONTEXT, []

        citations = verify_citations(raw_answer, chunks)
        return raw_answer, citations

    def generate_general(
        self,
        question: str,
        history: HistoryInput = None,
    ) -> tuple[str, list[Citation]]:
        """Generate a direct general-knowledge answer without document context."""
        trimmed_history = self._format_history(history)
        raw_answer = self._chat(
            messages=[
                {"role": "system", "content": GENERAL_SYSTEM_PROMPT},
                *trimmed_history,
                {"role": "user", "content": question},
            ],
            temperature=0.3,
        )
        return raw_answer, []

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk] | RetrievalResult,
        strict_pdf_only: bool = False,
        history: HistoryInput = None,
    ) -> GenerationResult:
        """Route between PDF-grounded answering and general fallback (or strict refusal)."""
        chunk_list = (
            ([] if chunks.refused else chunks.chunks)
            if isinstance(chunks, RetrievalResult)
            else chunks
        )

        if not chunk_list:
            if strict_pdf_only:
                return GenerationResult(
                    answer=REFUSAL_TEXT,
                    refused=True,
                    citations=[],
                    source="general",
                )
            answer, _ = self.generate_general(question, history=history)
            return GenerationResult(
                answer=answer,
                refused=False,
                citations=[],
                source="general",
            )

        grounded_answer, citations = self.generate_grounded(
            question,
            chunk_list,
            history=history,
        )
        if grounded_answer == INSUFFICIENT_CONTEXT:
            if strict_pdf_only:
                return GenerationResult(
                    answer=REFUSAL_TEXT,
                    refused=True,
                    citations=[],
                    source="general",
                )
            answer, _ = self.generate_general(question, history=history)
            return GenerationResult(
                answer=answer,
                refused=False,
                citations=[],
                source="general",
            )

        return GenerationResult(
            answer=grounded_answer,
            refused=False,
            citations=citations,
            source="grounded",
        )
