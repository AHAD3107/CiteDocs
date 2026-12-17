"""Local cross-encoder reranking using FlashRank."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from citedocs.config import Settings

if TYPE_CHECKING:
    from citedocs.retriever import RetrievedChunk


class CrossEncoderReranker:
    """Lazy-loading FlashRank cross-encoder reranker with score thresholding."""

    def __init__(
        self,
        settings: Settings | None = None,
        ranker: Any | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._ranker = ranker

    def _get_ranker(self) -> Any:
        """Instantiate ``flashrank.Ranker`` lazily on first use."""
        if self._ranker is None:
            from flashrank import Ranker

            cache_dir = Path(self.settings.data_dir) / "flashrank"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(
                model_name=self.settings.rerank_model,
                cache_dir=str(cache_dir),
            )
        return self._ranker

    def rerank(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rerank candidate chunks with FlashRank and filter low-scoring noise."""
        if not chunks or top_k <= 0:
            return []

        from flashrank import RerankRequest

        from citedocs.retriever import RetrievedChunk

        passages = [{"id": chunk.chunk_id, "text": chunk.text} for chunk in chunks]
        request = RerankRequest(query=question, passages=passages)
        results = self._get_ranker().rerank(request)

        chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
        reranked: list[RetrievedChunk] = []

        for item in results:
            cid = str(item["id"])
            base = chunk_by_id.get(cid)
            if base is None:
                continue
            reranked.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    filename=base.filename,
                    page=base.page,
                    text=base.text,
                    score=float(item["score"]),
                    dense_score=base.dense_score,
                )
            )

        reranked.sort(key=lambda c: c.score, reverse=True)
        if not reranked:
            return chunks[:top_k]

        filtered = [c for c in reranked if c.score >= self.settings.rerank_min_score]
        if not filtered:
            filtered = [reranked[0]]

        return filtered[:top_k]
