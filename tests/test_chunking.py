"""Tests for PDF extraction, sliding-window chunking, deterministic IDs, and idempotent ingest."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz

from citedocs.config import Settings
from citedocs.ingest import (
    BM25_TOKENIZER_VERSION,
    IndexStore,
    chunk_text,
    extract_pdf_pages,
    make_chunk_id,
    make_doc_id,
    tokenize,
)


class FakeOllamaClient:
    """Deterministic local fake for Ollama embeddings."""

    def __init__(self) -> None:
        self.embed_calls: list[dict[str, object]] = []

    def embed(
        self,
        model: str,
        input: list[str],
        truncate: bool = True,
    ) -> dict[str, list[list[float]]]:
        self.embed_calls.append(
            {"model": model, "count": len(input), "truncate": truncate}
        )
        vectors: list[list[float]] = []
        for text in input:
            lowered = text.lower()
            v0 = float(len(lowered) % 17 + 1)
            v1 = float(sum(ord(ch) for ch in lowered[:10]) % 23 + 1)
            v2 = float(lowered.count(" ") + 1)
            norm = (v0 * v0 + v1 * v1 + v2 * v2) ** 0.5
            vectors.append([v0 / norm, v1 / norm, v2 / norm])
        return {"embeddings": vectors}


def make_sample_pdf(pages_text: list[str]) -> bytes:
    """Create a multi-page PDF in memory using PyMuPDF."""
    doc = fitz.open()
    for content in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), content)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_chunk_text_empty_and_short() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []
    assert chunk_text("Short paragraph.", chunk_size=500, chunk_overlap=100) == [
        "Short paragraph."
    ]


def test_chunk_text_size_and_overlap() -> None:
    words = [f"token{i}" for i in range(180)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=100)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 500

    # Consecutive chunks should share overlapping content.
    for prev, curr in zip(chunks, chunks[1:], strict=False):
        tail_words = prev.split()[-5:]
        assert any(word in curr for word in tail_words)


def test_chunk_text_boundary_preference() -> None:
    para1 = "A" * 320
    para2 = "B" * 320
    text = f"{para1}\n\n{para2}"
    chunks = chunk_text(text, chunk_size=500, chunk_overlap=100)
    assert chunks[0] == para1

    sent1 = "Sentence one " + ("x" * 300) + "."
    sent2 = "Sentence two " + ("y" * 300) + "."
    chunks_sent = chunk_text(f"{sent1} {sent2}", chunk_size=500, chunk_overlap=100)
    assert chunks_sent[0].endswith(".")
    assert len(chunks_sent[0]) <= 500


def test_chunk_text_no_delimiters_terminates() -> None:
    solid = "Z" * 1150
    chunks = chunk_text(solid, chunk_size=500, chunk_overlap=100)
    assert len(chunks) == 3
    assert all(len(c) <= 500 for c in chunks)


def test_deterministic_ids() -> None:
    id1 = make_doc_id("manual.pdf")
    id2 = make_doc_id("manual.pdf")
    id3 = make_doc_id("other.pdf")
    assert id1 == id2
    assert id1 != id3
    assert len(id1) == 64

    c1 = make_chunk_id("manual.pdf", 1, 0)
    c2 = make_chunk_id("manual.pdf", 1, 0)
    c3 = make_chunk_id("manual.pdf", 2, 0)
    c4 = make_chunk_id("manual.pdf", 1, 1)
    assert c1 == c2
    assert len({c1, c3, c4}) == 3


def test_extract_pdf_pages_and_idempotent_ingest(tmp_path: Path) -> None:
    pdf_bytes = make_sample_pdf(
        [
            "Page one introduces CiteDocs architecture.",
            "Page two covers hybrid retrieval and BM25 scoring.",
        ]
    )
    pages = extract_pdf_pages(pdf_bytes)
    assert [p[0] for p in pages] == [1, 2]
    assert "CiteDocs" in pages[0][1]
    assert "BM25" in pages[1][1]

    settings = Settings(data_dir=tmp_path)
    store = IndexStore(settings=settings, ollama_client=FakeOllamaClient())

    first = store.ingest_pdf("arch.pdf", pdf_bytes)
    assert first.pages == 2
    assert first.chunks == 2
    assert store.count() == 2

    # Re-uploading the same filename with updated content replaces previous chunks.
    updated_pdf = make_sample_pdf(["Only one page now."])
    second = store.ingest_pdf("arch.pdf", updated_pdf)
    assert second.doc_id == first.doc_id
    assert second.pages == 1
    assert second.chunks == 1
    assert store.count() == 1

    bm25_index = store.load_bm25()
    assert len(bm25_index.chunk_ids) == 1
    assert "Only one page now." in bm25_index.documents[0]


def test_batched_embed_and_chroma_upsert(tmp_path: Path) -> None:
    fake_ollama = FakeOllamaClient()
    settings = Settings(
        data_dir=tmp_path,
        chunk_size=80,
        chunk_overlap=0,
        embed_batch_size=32,
        chroma_batch_size=10,
    )
    store = IndexStore(settings=settings, ollama_client=fake_ollama)

    # Verify embed() splits >32 texts into multiple Ollama calls with truncate=True.
    vectors = store.embed([f"sample text {i}" for i in range(70)])
    assert len(vectors) == 70
    assert [c["count"] for c in fake_ollama.embed_calls] == [32, 32, 6]
    assert all(c["truncate"] is True for c in fake_ollama.embed_calls)

    # Verify ingest_pdf() splits large chunk counts across multiple ChromaDB upsert batches.
    fake_ollama.embed_calls.clear()
    upsert_sizes: list[int] = []
    original_upsert = store.collection.upsert

    def spy_upsert(**kwargs: object) -> None:
        ids = kwargs["ids"]
        assert isinstance(ids, list)
        upsert_sizes.append(len(ids))
        original_upsert(**kwargs)  # type: ignore[arg-type]

    store.collection.upsert = spy_upsert  # type: ignore[method-assign]

    pages = [f"Page {i}: " + ("alpha beta gamma delta " * 8) for i in range(1, 20)]
    pdf_bytes = make_sample_pdf(pages)
    res = store.ingest_pdf("large.pdf", pdf_bytes)

    assert res.chunks > 32
    assert len(fake_ollama.embed_calls) >= 2
    assert len(upsert_sizes) >= 4
    assert all(size <= 10 for size in upsert_sizes)
    assert sum(upsert_sizes) == res.chunks
    assert store.count() == res.chunks


def test_tokenize_preserves_hyphenated_codes_and_auto_rebuilds_stale_bm25(
    tmp_path: Path,
) -> None:
    import pickle

    tokens = tokenize("Review COST02-BP02 and nist.ai.100-1 guidelines.")
    assert "cost02-bp02" in tokens
    assert "cost02" in tokens
    assert "bp02" in tokens
    assert "100-1" in tokens
    assert "100" in tokens
    assert "1" in tokens

    fake_ollama = FakeOllamaClient()
    settings = Settings(data_dir=tmp_path)
    store = IndexStore(settings=settings, ollama_client=fake_ollama)
    pdf_bytes = make_sample_pdf(["COST02-BP02 recommends optimizing cloud spend."])
    store.ingest_pdf("aws.pdf", pdf_bytes)

    # Simulate a legacy bm25.pkl without tokenizer_version
    with settings.bm25_path.open("rb") as fh:
        legacy_payload = pickle.load(fh)
    assert legacy_payload["tokenizer_version"] == BM25_TOKENIZER_VERSION
    legacy_payload.pop("tokenizer_version")
    with settings.bm25_path.open("wb") as fh:
        pickle.dump(legacy_payload, fh)

    fake_ollama.embed_calls.clear()
    reloaded = IndexStore(settings=settings, ollama_client=fake_ollama)
    # Rebuilt cleanly from ChromaDB without calling embed()
    assert fake_ollama.embed_calls == []
    with settings.bm25_path.open("rb") as fh:
        refreshed = pickle.load(fh)
    assert refreshed["tokenizer_version"] == BM25_TOKENIZER_VERSION
    assert len(reloaded.load_bm25().chunk_ids) == 1
