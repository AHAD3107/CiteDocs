"""Dense, BM25, and RRF hybrid retrieval with pre-fusion refusal gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from citedocs.config import Settings
from citedocs.ingest import IndexStore, tokenize
from citedocs.reranker import CrossEncoderReranker


@dataclass
class RetrievedChunk:
    """A retrieved chunk with its metadata and ranking score."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    text: str
    score: float
    dense_score: float | None = None


@dataclass
class RetrievalResult:
    """Outcome of retrieval including chunks and pre-fusion refusal status."""

    chunks: list[RetrievedChunk] = field(default_factory=list)
    refused: bool = False
    max_dense_similarity: float = 0.0


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
) -> list[tuple[str, float]]:
    """Combine multiple ranked ID lists using ``1 / (rrf_k + rank)`` (1-based rank)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (rrf_k + rank)
    # Python sort is stable, preserving insertion order (dense-first) on ties.
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """Retrieves relevant chunks using dense cosine similarity and optional BM25 RRF."""

    def __init__(
        self,
        store: IndexStore,
        settings: Settings | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.store = store
        self.settings = settings or store.settings
        self.reranker = reranker or CrossEncoderReranker(settings=self.settings)

    def retrieve(
        self,
        question: str,
        top_k: int = 4,
        mode: Literal["dense", "hybrid", "hybrid_rerank"] = "hybrid_rerank",
    ) -> RetrievalResult:
        """Retrieve up to ``top_k`` chunks, applying the pre-fusion refusal gate."""
        total_chunks = self.store.count()
        if total_chunks == 0:
            return RetrievalResult(chunks=[], refused=True, max_dense_similarity=0.0)

        candidate_pool_k = (
            max(self.settings.rerank_candidate_k, top_k)
            if mode == "hybrid_rerank"
            else max(self.settings.candidate_k, top_k)
        )
        n_candidates = min(candidate_pool_k, total_chunks)
        query_embedding = self.store.embed_query(question)
        raw = self.store.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_candidates,
            include=["documents", "metadatas", "distances"],
        )

        ids = list((raw.get("ids") or [[]])[0])
        docs = list((raw.get("documents") or [[]])[0])
        metas = list((raw.get("metadatas") or [[]])[0])
        distances = list((raw.get("distances") or [[]])[0])

        if not ids:
            return RetrievalResult(chunks=[], refused=True, max_dense_similarity=0.0)

        dense_chunks: list[RetrievedChunk] = []
        chunk_lookup: dict[str, RetrievedChunk] = {}

        for cid, text, meta, dist in zip(ids, docs, metas, distances, strict=True):
            similarity = 1.0 - float(dist)
            chunk = RetrievedChunk(
                chunk_id=str(cid),
                doc_id=str(meta["doc_id"]),
                filename=str(meta["filename"]),
                page=int(meta["page"]),
                text=str(text),
                score=similarity,
                dense_score=similarity,
            )
            dense_chunks.append(chunk)
            chunk_lookup[chunk.chunk_id] = chunk

        dense_chunks.sort(key=lambda c: c.score, reverse=True)
        max_dense_similarity = dense_chunks[0].score

        if mode == "dense":
            if max_dense_similarity < self.settings.similarity_threshold:
                return RetrievalResult(
                    chunks=[],
                    refused=True,
                    max_dense_similarity=max_dense_similarity,
                )
            return RetrievalResult(
                chunks=dense_chunks[:top_k],
                refused=False,
                max_dense_similarity=max_dense_similarity,
            )

        dense_ranked_ids = [c.chunk_id for c in dense_chunks]
        bm25_ranked_ids: list[str] = []
        top_bm25_score = 0.0

        bm25_index = self.store.load_bm25()
        query_tokens = tokenize(question)
        if bm25_index.bm25 is not None and query_tokens and bm25_index.chunk_ids:
            bm25_scores = bm25_index.bm25.get_scores(query_tokens)
            scored_indices = [
                (idx, float(score))
                for idx, score in enumerate(bm25_scores)
                if float(score) > 0.0
            ]
            scored_indices.sort(key=lambda item: item[1], reverse=True)
            if scored_indices:
                top_bm25_score = scored_indices[0][1]

            for idx, _ in scored_indices[:candidate_pool_k]:
                cid = str(bm25_index.chunk_ids[idx])
                bm25_ranked_ids.append(cid)
                if cid not in chunk_lookup:
                    meta = bm25_index.metadatas[idx]
                    chunk_lookup[cid] = RetrievedChunk(
                        chunk_id=cid,
                        doc_id=str(meta["doc_id"]),
                        filename=str(meta["filename"]),
                        page=int(meta["page"]),
                        text=str(bm25_index.documents[idx]),
                        score=0.0,
                        dense_score=None,
                    )

        if max_dense_similarity < self.settings.similarity_threshold and (
            top_bm25_score <= 0.0 or top_bm25_score < self.settings.bm25_min_score
        ):
            return RetrievalResult(
                chunks=[],
                refused=True,
                max_dense_similarity=max_dense_similarity,
            )

        ranked_lists = (
            [bm25_ranked_ids]
            if max_dense_similarity < self.settings.similarity_threshold
            else [dense_ranked_ids, bm25_ranked_ids]
        )
        fused = reciprocal_rank_fusion(
            ranked_lists,
            rrf_k=self.settings.rrf_k,
        )

        candidate_limit = candidate_pool_k if mode == "hybrid_rerank" else top_k
        fused_chunks: list[RetrievedChunk] = []
        for cid, rrf_score in fused[:candidate_limit]:
            base = chunk_lookup[cid]
            fused_chunks.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    doc_id=base.doc_id,
                    filename=base.filename,
                    page=base.page,
                    text=base.text,
                    score=rrf_score,
                    dense_score=base.dense_score,
                )
            )

        if mode == "hybrid_rerank":
            final_chunks = self.reranker.rerank(question, fused_chunks, top_k=top_k)
        else:
            final_chunks = fused_chunks

        return RetrievalResult(
            chunks=final_chunks,
            refused=False,
            max_dense_similarity=max_dense_similarity,
        )
