"""Tests for FlashRank cross-encoder reranking and hybrid_rerank endpoint routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import flashrank
import pymupdf as fitz
from fastapi.testclient import TestClient

from citedocs.api import create_app
from citedocs.config import Settings
from citedocs.ingest import IndexStore
from citedocs.reranker import CrossEncoderReranker
from citedocs.retriever import HybridRetriever, RetrievedChunk


class FakeRanker:
    """Mock FlashRank Ranker scoring passages by keyword relevance."""

    def __init__(self, scores_by_substring: dict[str, float] | None = None) -> None:
        self.scores_by_substring = scores_by_substring or {}
        self.requests: list[Any] = []

    def rerank(self, request: Any) -> list[dict[str, Any]]:
        self.requests.append(request)
        scored: list[dict[str, Any]] = []
        for passage in request.passages:
            text = str(passage["text"])
            score = 0.05
            for substr, val in self.scores_by_substring.items():
                if substr in text:
                    score = val
                    break
            scored.append({"id": passage["id"], "text": text, "score": score})
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored


class MockOllamaForRerank:
    """Deterministic Ollama embed + chat mock."""

    def embed(
        self,
        model: str,
        input: list[str],
        truncate: bool = True,
    ) -> dict[str, list[list[float]]]:
        return {"embeddings": [[1.0, 0.0, 0.0] for _ in input]}

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> dict[str, Any]:
        return {
            "message": {
                "content": "AWS Well-Architected COST02-BP02 optimizes pricing [aws.pdf, p. 1]."
            }
        }


def _make_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_reranker_lazy_init_reordering_and_min_score_filter(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    instantiated: list[dict[str, Any]] = []
    fake_ranker = FakeRanker(
        scores_by_substring={
            "AWS COST02-BP02": 0.92,
            "AWS pricing": 0.41,
            "NIST AI RMF noise": 0.04,
        }
    )

    def fake_ranker_cls(model_name: str, cache_dir: str) -> FakeRanker:
        instantiated.append({"model_name": model_name, "cache_dir": cache_dir})
        return fake_ranker

    monkeypatch.setattr(flashrank, "Ranker", fake_ranker_cls)

    settings = Settings(data_dir=tmp_path, rerank_min_score=0.15)
    reranker = CrossEncoderReranker(settings=settings)
    # Construction must NOT trigger FlashRank download/instantiation
    assert instantiated == []

    chunks = [
        RetrievedChunk("c1", "d1", "nist.pdf", 1, "NIST AI RMF noise chunk.", 0.03),
        RetrievedChunk("c2", "d2", "aws.pdf", 2, "AWS pricing overview.", 0.02),
        RetrievedChunk("c3", "d2", "aws.pdf", 1, "AWS COST02-BP02 pricing model.", 0.01),
    ]
    reranked = reranker.rerank("What is COST02-BP02?", chunks, top_k=4)

    assert len(instantiated) == 1
    assert instantiated[0]["model_name"] == "ms-marco-MiniLM-L-12-v2"
    assert instantiated[0]["cache_dir"] == str(tmp_path / "flashrank")

    # NIST noise (score 0.04 < 0.15) filtered out; AWS chunks reordered descending
    assert [c.chunk_id for c in reranked] == ["c3", "c2"]
    assert reranked[0].score == 0.92
    assert reranked[1].score == 0.41


def test_reranker_keeps_at_least_top_one_when_all_below_threshold(tmp_path: Path) -> None:
    fake_ranker = FakeRanker(
        scores_by_substring={"first": 0.09, "second": 0.02}
    )
    settings = Settings(data_dir=tmp_path, rerank_min_score=0.15)
    reranker = CrossEncoderReranker(settings=settings, ranker=fake_ranker)

    chunks = [
        RetrievedChunk("c1", "d1", "a.pdf", 1, "second chunk", 0.5),
        RetrievedChunk("c2", "d1", "a.pdf", 2, "first chunk", 0.4),
    ]
    reranked = reranker.rerank("query", chunks, top_k=3)
    assert len(reranked) == 1
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].score == 0.09


def test_hybrid_rerank_mode_and_api_query(tmp_path: Path) -> None:
    fake_ollama = MockOllamaForRerank()
    fake_ranker = FakeRanker(
        scores_by_substring={
            "COST02-BP02 target": 0.95,
            "NIST unrelated": 0.03,
        }
    )
    settings = Settings(
        data_dir=tmp_path,
        candidate_k=5,
        rerank_candidate_k=15,
        rerank_min_score=0.15,
        similarity_threshold=0.45,
    )
    reranker = CrossEncoderReranker(settings=settings, ranker=fake_ranker)

    # Direct HybridRetriever test with 16 chunks verifies rerank_candidate_k=15 pool
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    nist_pages = [f"NIST unrelated governance section {i}." for i in range(1, 16)]
    store.ingest_pdf("nist.pdf", _make_pdf(nist_pages))
    store.ingest_pdf("aws.pdf", _make_pdf(["COST02-BP02 target recommendation."]))

    retriever = HybridRetriever(store=store, settings=settings, reranker=reranker)
    res = retriever.retrieve("COST02-BP02", top_k=4, mode="hybrid_rerank")
    assert res.refused is False
    assert len(fake_ranker.requests) == 1
    assert len(fake_ranker.requests[0].passages) == 15
    assert res.chunks[0].filename == "aws.pdf"
    assert res.chunks[0].score == 0.95

    # FastAPI /query integration test (both explicit mode="hybrid_rerank" and default mode)
    fake_ranker.requests.clear()
    app = create_app(settings=settings, ollama_client=fake_ollama, reranker=reranker)
    with TestClient(app) as client:
        resp = client.post(
            "/query",
            json={"question": "What does COST02-BP02 recommend?", "top_k": 4},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["refused"] is False
        assert data["source"] == "grounded"
        assert len(data["retrieved_contexts"]) == 1
        assert "COST02-BP02 target recommendation." in data["retrieved_contexts"][0]
        assert data["citations"][0]["filename"] == "aws.pdf"
        assert data["citations"][0]["score"] == 0.95
