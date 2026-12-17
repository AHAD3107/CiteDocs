"""Tests for RRF math, dense vs. hybrid retrieval, refusal gate, and adaptive routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf as fitz
import pytest

from citedocs.config import Settings
from citedocs.generator import (
    INSUFFICIENT_CONTEXT,
    REFUSAL_TEXT,
    GroundedGenerator,
    verify_citations,
)
from citedocs.ingest import IndexStore
from citedocs.retriever import HybridRetriever, RetrievedChunk, reciprocal_rank_fusion


class KeywordVectorFakeOllama:
    """Fake Ollama embedder + chat for controllable dense, BM25, and adaptive routing tests."""

    def __init__(
        self,
        grounded_reply: str = "Matched fact [manual.pdf, p. 3].",
        general_reply: str = "General knowledge answer.",
    ) -> None:
        self.grounded_reply = grounded_reply
        self.general_reply = general_reply
        self.chat_calls = 0

    def embed(
        self,
        model: str,
        input: list[str],
        truncate: bool = True,
    ) -> dict[str, list[list[float]]]:
        vectors: list[list[float]] = []
        for text in input:
            lowered = text.lower()
            if (
                "unrelated" in lowered
                or "mars" in lowered
                or ("zxq-9941" in lowered and "error code" not in lowered)
            ):
                vectors.append([0.0, 0.0, 1.0])
            elif "dense-top" in lowered or "overview" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "hybrid" in lowered or "zxq-99" in lowered:
                vectors.append([0.85, 0.52, 0.0])
            else:
                vectors.append([0.75, 0.66, 0.0])
        return {"embeddings": vectors}

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> dict[str, Any]:
        self.chat_calls += 1
        user_content = messages[-1]["content"]
        if user_content.startswith("Context:\n"):
            return {"message": {"content": self.grounded_reply}}
        return {"message": {"content": self.general_reply}}


def _pdf_from_pages(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_reciprocal_rank_fusion_math() -> None:
    dense = ["doc_a", "doc_b", "doc_c"]
    sparse = ["doc_b", "doc_d", "doc_a"]

    fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60)
    score_map = dict(fused)

    assert score_map["doc_b"] == pytest.approx(1 / 62 + 1 / 61)
    assert score_map["doc_a"] == pytest.approx(1 / 61 + 1 / 63)
    assert score_map["doc_c"] == pytest.approx(1 / 63)
    assert score_map["doc_d"] == pytest.approx(1 / 62)

    assert fused[0][0] == "doc_b"
    assert fused[1][0] == "doc_a"


def test_empty_index_adaptive_routing(tmp_path: Path) -> None:
    fake_ollama = KeywordVectorFakeOllama()
    settings = Settings(data_dir=tmp_path)
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    retriever = HybridRetriever(store=store, settings=settings)
    generator = GroundedGenerator(settings=settings, ollama_client=fake_ollama)

    retrieval = retriever.retrieve("Hello, who are you?", top_k=4, mode="hybrid")
    assert retrieval.refused is True
    assert retrieval.chunks == []
    assert retrieval.max_dense_similarity == 0.0

    # Adaptive fallback answers general prompt when strict_pdf_only=False
    gen_res = generator.generate("Hello, who are you?", retrieval.chunks, strict_pdf_only=False)
    assert gen_res.refused is False
    assert gen_res.source == "general"
    assert gen_res.answer == "General knowledge answer."

    # Strict PDF-only mode refuses without calling LLM
    calls_before = fake_ollama.chat_calls
    strict_res = generator.generate("Hello, who are you?", retrieval.chunks, strict_pdf_only=True)
    assert strict_res.refused is True
    assert strict_res.answer == REFUSAL_TEXT
    assert fake_ollama.chat_calls == calls_before


def test_refusal_gate_and_general_fallback(tmp_path: Path) -> None:
    fake_ollama = KeywordVectorFakeOllama()
    settings = Settings(data_dir=tmp_path, similarity_threshold=0.45)
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    store.ingest_pdf("guide.pdf", _pdf_from_pages(["dense-top overview of local indexing."]))

    retriever = HybridRetriever(store=store, settings=settings)
    generator = GroundedGenerator(settings=settings, ollama_client=fake_ollama)

    # Orthogonal vector [0, 0, 1] vs [1, 0, 0] -> cosine similarity ~ 0.0 < 0.45
    retrieval = retriever.retrieve("Tell me about mars colonies", top_k=4, mode="hybrid")
    assert retrieval.refused is True
    assert retrieval.chunks == []
    assert retrieval.max_dense_similarity < 0.45

    fallback = generator.generate(
        "Tell me about mars colonies",
        retrieval.chunks,
        strict_pdf_only=False,
    )
    assert fallback.refused is False
    assert fallback.source == "general"

    strict = generator.generate(
        "Tell me about mars colonies",
        retrieval.chunks,
        strict_pdf_only=True,
    )
    assert strict.refused is True
    assert strict.answer == REFUSAL_TEXT


def test_dense_vs_hybrid_ranking_and_grounded_source(tmp_path: Path) -> None:
    fake_ollama = KeywordVectorFakeOllama(
        grounded_reply="Fallback indexing uses [manual.pdf, p. 3]."
    )
    settings = Settings(data_dir=tmp_path, similarity_threshold=0.45, candidate_k=10, rrf_k=60)
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    store.ingest_pdf(
        "manual.pdf",
        _pdf_from_pages(
            [
                "dense-top general system architecture summary.",
                "unrelated filler appendix with background notes.",
                "Specific error code zxq-99 triggers fallback indexing.",
            ]
        ),
    )

    retriever = HybridRetriever(store=store, settings=settings)
    generator = GroundedGenerator(settings=settings, ollama_client=fake_ollama)

    query = "overview for error code zxq-99"
    dense_res = retriever.retrieve(query, top_k=2, mode="dense")
    hybrid_res = retriever.retrieve(query, top_k=2, mode="hybrid")

    assert dense_res.refused is False
    assert dense_res.chunks[0].page == 1

    assert hybrid_res.refused is False
    assert len(hybrid_res.chunks) == 2
    assert hybrid_res.chunks[0].page == 3
    assert hybrid_res.chunks[0].score == pytest.approx(1 / 62 + 1 / 61)

    grounded = generator.generate(query, hybrid_res.chunks, strict_pdf_only=False)
    assert grounded.refused is False
    assert grounded.source == "grounded"
    assert len(grounded.citations) == 1
    assert grounded.citations[0].filename == "manual.pdf"
    assert grounded.citations[0].page == 3

    # When grounded model returns INSUFFICIENT_CONTEXT, adaptive routing falls back to general.
    fake_ollama.grounded_reply = INSUFFICIENT_CONTEXT
    mid_fallback = generator.generate(query, hybrid_res.chunks, strict_pdf_only=False)
    assert mid_fallback.refused is False
    assert mid_fallback.source == "general"
    assert mid_fallback.citations == []


def test_hybrid_rescues_low_dense_similarity_via_bm25(tmp_path: Path) -> None:
    fake_ollama = KeywordVectorFakeOllama()
    settings = Settings(
        data_dir=tmp_path,
        similarity_threshold=0.45,
        bm25_min_score=2.0,
        candidate_k=10,
        rrf_k=60,
    )
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    store.ingest_pdf(
        "manual.pdf",
        _pdf_from_pages(
            [
                "dense-top general overview of platform.",
                "dense-top deployment topology and networking.",
                "dense-top storage layout and backup schedules.",
                "Error code ZXQ-9941 requires immediate rollback and audit verification.",
                "dense-top authentication and token lifetimes.",
                "dense-top observability metrics and dashboards.",
            ]
        ),
    )

    retriever = HybridRetriever(store=store, settings=settings)

    # Query embeds to [0, 0, 1] while all indexed pages embed to [1, 0, 0] or [0.75, 0.66, 0],
    # giving max_dense_similarity == 0.0 < 0.45.
    query = "ZXQ-9941 rollback audit verification"

    dense_res = retriever.retrieve(query, top_k=3, mode="dense")
    assert dense_res.refused is True
    assert dense_res.max_dense_similarity < 0.45

    hybrid_res = retriever.retrieve(query, top_k=3, mode="hybrid")
    assert hybrid_res.refused is False
    assert hybrid_res.max_dense_similarity < 0.45
    assert len(hybrid_res.chunks) >= 1
    assert hybrid_res.chunks[0].page == 4


def test_verify_citations_case_insensitive_filename() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="nist.ai.100-1 (1).pdf",
            page=12,
            text="Risk management requires continuous monitoring.",
            score=0.03,
        ),
        RetrievedChunk(
            chunk_id="c2",
            doc_id="d1",
            filename="nist.ai.100-1 (1).pdf",
            page=13,
            text="Secondary chunk on governance.",
            score=0.02,
        ),
    ]
    # Strips non-alphanumerics so [NIST AI 100-1 (1).pdf, p. 12] matches nist.ai.100-1 (1).pdf
    verified = verify_citations(
        "Organizations should monitor risks [NIST AI 100-1 (1).pdf, p. 12].",
        chunks,
    )
    assert len(verified) == 1
    assert verified[0].filename == "nist.ai.100-1 (1).pdf"
    assert verified[0].page == 12

    # Fallback returns all retrieved chunks when regex verification finds zero matches
    fallback = verify_citations(
        "Organizations should monitor risks continuously without tags.",
        chunks,
    )
    assert len(fallback) == 2
    assert [c.page for c in fallback] == [12, 13]


def test_bm25_ranks_exact_hyphenated_code_first(tmp_path: Path) -> None:
    fake_ollama = KeywordVectorFakeOllama()
    settings = Settings(
        data_dir=tmp_path,
        similarity_threshold=0.45,
        bm25_min_score=0.5,
        candidate_k=10,
    )
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    store.ingest_pdf(
        "well_architected.pdf",
        _pdf_from_pages(
            [
                "dense-top general cost optimization guidance.",
                "dense-top COST02 overview and BP01 best practices.",
                "dense-top COST01-BP01 and BP02 summary notes.",
                "COST02-BP02 recommends using pricing models for workload efficiency.",
                "dense-top operational excellence pillar review.",
            ]
        ),
    )

    retriever = HybridRetriever(store=store, settings=settings)
    res = retriever.retrieve("What does COST02-BP02 recommend?", top_k=3, mode="hybrid")
    assert res.refused is False
    assert res.chunks[0].page == 4
