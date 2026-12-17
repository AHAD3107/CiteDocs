"""FastAPI TestClient integration tests for adaptive routing and mocked Ollama."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ollama
import pymupdf as fitz
from fastapi.testclient import TestClient

from citedocs.api import create_app
from citedocs.config import Settings
from citedocs.generator import INSUFFICIENT_CONTEXT, REFUSAL_TEXT, GroundedGenerator


class MockOllamaClient:
    """Mock Ollama client supporting embed() and grounded/general chat() calls."""

    def __init__(self) -> None:
        self.chat_calls: list[dict[str, Any]] = []
        self.embed_inputs: list[list[str]] = []
        self.next_grounded_answer: str | None = None
        self.next_general_answer: str = "Hello! I am CiteDocs, ready to help."
        self.next_rewritten_query: str | None = None

    def embed(
        self,
        model: str,
        input: list[str],
        truncate: bool = True,
    ) -> dict[str, list[list[float]]]:
        self.embed_inputs.append(list(input))
        vectors: list[list[float]] = []
        for text in input:
            lowered = text.lower()
            if "quantum" in lowered or "unrelated" in lowered or "hello" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([1.0, 0.0, 0.0])
        return {"embeddings": vectors}

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        options: dict[str, Any] | None = None,
        keep_alive: str | None = None,
    ) -> dict[str, Any]:
        self.chat_calls.append(
            {"messages": messages, "options": options, "keep_alive": keep_alive}
        )
        user_msg = messages[-1]["content"]
        if user_msg.startswith("Chat history:\n"):
            content = self.next_rewritten_query or "CiteDocs architecture"
        elif user_msg.startswith("Context:\n"):
            content = self.next_grounded_answer or "CiteDocs runs locally [spec.pdf, p. 1]."
        else:
            content = self.next_general_answer
        return {"message": {"content": content}}


def _build_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_api_adaptive_routing_and_crud(tmp_path: Path) -> None:
    mock_ollama = MockOllamaClient()
    settings = Settings(data_dir=tmp_path, similarity_threshold=0.45)
    app = create_app(settings=settings, ollama_client=mock_ollama)

    with TestClient(app) as client:
        # 1. Health check on empty store
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "documents": 0, "chunks": 0}

        # 2. General prompt with zero indexed documents routes to general fallback
        hello_resp = client.post(
            "/query",
            json={"question": "Hello!", "top_k": 4, "mode": "hybrid"},
        )
        assert hello_resp.status_code == 200
        hello_data = hello_resp.json()
        assert hello_data["refused"] is False
        assert hello_data["source"] == "general"
        assert hello_data["citations"] == []
        assert hello_data["retrieved_contexts"] == []
        assert hello_data["answer"] == mock_ollama.next_general_answer
        assert len(mock_ollama.chat_calls) == 1

        # 3. Same prompt with strict_pdf_only=True on empty store refuses without LLM call
        strict_empty = client.post(
            "/query",
            json={
                "question": "Hello!",
                "top_k": 4,
                "mode": "hybrid",
                "strict_pdf_only": True,
            },
        )
        assert strict_empty.status_code == 200
        strict_empty_data = strict_empty.json()
        assert strict_empty_data["refused"] is True
        assert strict_empty_data["retrieved_contexts"] == []
        assert strict_empty_data["answer"] == REFUSAL_TEXT
        assert len(mock_ollama.chat_calls) == 1

        # 4. Reject non-PDF and invalid PDF uploads
        bad_ext = client.post(
            "/ingest",
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert bad_ext.status_code == 400

        bad_pdf = client.post(
            "/ingest",
            files={"file": ("broken.pdf", b"not-a-pdf", "application/pdf")},
        )
        assert bad_pdf.status_code == 400

        # 5. Ingest valid PDF
        pdf_bytes = _build_pdf(
            [
                "CiteDocs runs locally using Ollama and ChromaDB.",
                "Hybrid mode combines cosine similarity with BM25 via RRF.",
            ]
        )
        ingest_resp = client.post(
            "/ingest",
            files={"file": ("spec.pdf", pdf_bytes, "application/pdf")},
        )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["filename"] == "spec.pdf"
        assert ingest_data["pages"] == 2
        assert ingest_data["chunks"] == 2
        doc_id = ingest_data["doc_id"]

        # 6. List documents & health check
        assert client.get("/documents").json() == [
            {"doc_id": doc_id, "filename": "spec.pdf", "chunks": 2}
        ]
        assert client.get("/health").json() == {"status": "ok", "documents": 1, "chunks": 2}

        # 7. In-domain prompt returns source="grounded" with verified citations only
        mock_ollama.next_grounded_answer = (
            "CiteDocs runs locally [spec.pdf, p. 1] and never cites [ghost.pdf, p. 99]."
        )
        grounded_resp = client.post(
            "/query",
            json={"question": "How does CiteDocs run?", "top_k": 4, "mode": "hybrid"},
        )
        assert grounded_resp.status_code == 200
        g_data = grounded_resp.json()
        assert g_data["refused"] is False
        assert g_data["source"] == "grounded"
        assert g_data["latency_ms"] >= 0.0
        assert len(g_data["citations"]) == 1
        assert g_data["citations"][0]["filename"] == "spec.pdf"
        assert g_data["citations"][0]["page"] == 1
        assert len(g_data["retrieved_contexts"]) == 2
        assert any("Ollama and ChromaDB" in ctx for ctx in g_data["retrieved_contexts"])

        # 8. Low-similarity out-of-domain prompt falls back to general when strict_pdf_only=False
        mock_ollama.next_general_answer = "Quantum chromodynamics studies the strong force."
        ood_general = client.post(
            "/query",
            json={"question": "Explain quantum chromodynamics", "top_k": 4, "mode": "hybrid"},
        )
        assert ood_general.status_code == 200
        ood_data = ood_general.json()
        assert ood_data["refused"] is False
        assert ood_data["source"] == "general"
        assert ood_data["citations"] == []
        assert ood_data["answer"] == "Quantum chromodynamics studies the strong force."

        # 9. Low-similarity out-of-domain prompt refuses when strict_pdf_only=True
        calls_before_strict = len(mock_ollama.chat_calls)
        ood_strict = client.post(
            "/query",
            json={
                "question": "Explain quantum chromodynamics",
                "top_k": 4,
                "mode": "hybrid",
                "strict_pdf_only": True,
            },
        )
        assert ood_strict.status_code == 200
        ood_strict_data = ood_strict.json()
        assert ood_strict_data["refused"] is True
        assert ood_strict_data["answer"] == REFUSAL_TEXT
        assert len(mock_ollama.chat_calls) == calls_before_strict

        # 10. High-similarity retrieval where grounded LLM returns INSUFFICIENT_CONTEXT
        #     falls back to general when strict_pdf_only=False, and refuses when True.
        mock_ollama.next_grounded_answer = INSUFFICIENT_CONTEXT
        mock_ollama.next_general_answer = "Fallback general explanation."
        fallback_resp = client.post(
            "/query",
            json={"question": "What is the author's favorite color?", "top_k": 4, "mode": "dense"},
        )
        assert fallback_resp.status_code == 200
        fb_data = fallback_resp.json()
        assert fb_data["refused"] is False
        assert fb_data["source"] == "general"
        assert fb_data["answer"] == "Fallback general explanation."

        strict_fallback = client.post(
            "/query",
            json={
                "question": "What is the author's favorite color?",
                "top_k": 4,
                "mode": "dense",
                "strict_pdf_only": True,
            },
        )
        assert strict_fallback.status_code == 200
        assert strict_fallback.json()["refused"] is True
        assert strict_fallback.json()["answer"] == REFUSAL_TEXT

        # 11. Delete document and confirm 404 on repeat delete
        del_resp = client.delete(f"/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json() == {"deleted": True, "doc_id": doc_id}
        assert client.delete(f"/documents/{doc_id}").status_code == 404
        assert client.get("/documents").json() == []


def test_api_ollama_errors_return_503(tmp_path: Path) -> None:
    class FailingOllamaClient:
        def __init__(self) -> None:
            self.fail_embed: Exception | None = None
            self.fail_chat: Exception | None = None

        def embed(
            self,
            model: str,
            input: list[str],
            truncate: bool = True,
        ) -> dict[str, list[list[float]]]:
            if self.fail_embed is not None:
                raise self.fail_embed
            return {"embeddings": [[1.0, 0.0, 0.0] for _ in input]}

        def chat(
            self,
            model: str,
            messages: list[dict[str, str]],
            options: dict[str, Any] | None = None,
            keep_alive: str | None = None,
        ) -> dict[str, Any]:
            if self.fail_chat is not None:
                raise self.fail_chat
            return {"message": {"content": "ok"}}

    failing = FailingOllamaClient()
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings=settings, ollama_client=failing)

    with TestClient(app) as client:
        # 1. Chat connection failure on general fallback -> 503 with exact message
        failing.fail_chat = ollama.RequestError("Failed to connect to Ollama at localhost:11434")
        resp = client.post("/query", json={"question": "Hello!", "top_k": 4, "mode": "hybrid"})
        assert resp.status_code == 503
        assert resp.json()["detail"] == "Failed to connect to Ollama at localhost:11434"

        # 2. Embed model missing during /ingest -> 500 with exact root-cause detail
        failing.fail_embed = ollama.ResponseError("model 'nomic-embed-text' not found", 404)
        pdf_bytes = _build_pdf(["Sample document text."])
        ingest_err = client.post(
            "/ingest",
            files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
        )
        assert ingest_err.status_code == 500
        assert ingest_err.json()["detail"].startswith("Ingestion error: ")
        assert "model 'nomic-embed-text' not found" in ingest_err.json()["detail"]

        # 3. Successful ingest, then embed failure during /query -> 503
        failing.fail_embed = None
        assert (
            client.post(
                "/ingest",
                files={"file": ("doc.pdf", pdf_bytes, "application/pdf")},
            ).status_code
            == 200
        )

        failing.fail_embed = ConnectionError("Ollama daemon unreachable")
        query_embed_err = client.post(
            "/query",
            json={"question": "What is in doc?", "top_k": 4, "mode": "hybrid"},
        )
        assert query_embed_err.status_code == 503
        assert query_embed_err.json()["detail"] == "Ollama daemon unreachable"

        # 4. Grounded chat model missing during /query -> 503
        failing.fail_embed = None
        failing.fail_chat = ollama.ResponseError("model 'qwen2.5:3b' not found", 404)
        query_chat_err = client.post(
            "/query",
            json={"question": "What is in doc?", "top_k": 4, "mode": "hybrid"},
        )
        assert query_chat_err.status_code == 503
        assert "model 'qwen2.5:3b' not found" in query_chat_err.json()["detail"]


def test_api_multi_turn_history_and_query_rewrite(tmp_path: Path) -> None:
    mock_ollama = MockOllamaClient()
    settings = Settings(
        data_dir=tmp_path,
        similarity_threshold=0.45,
        max_history_messages=4,
        ollama_keep_alive="15m",
    )
    app = create_app(settings=settings, ollama_client=mock_ollama)

    with TestClient(app) as client:
        # 1. With no documents indexed, follow-up history skips rewrite_query
        #    and forwards trimmed history directly to general chat.
        long_history = [
            {"role": "user", "content": "turn 1"},
            {"role": "assistant", "content": "reply 1"},
            {"role": "user", "content": "what is Kadane algorithm"},
            {"role": "assistant", "content": "Maximum subarray sum algorithm."},
            {"role": "user", "content": "is it O(n)?"},
            {"role": "assistant", "content": "Yes, O(n) time."},
        ]
        mock_ollama.next_general_answer = "Here is Kadane's algorithm in Python and C++."
        gen_resp = client.post(
            "/query",
            json={
                "question": "implement it in python and cpp",
                "top_k": 4,
                "mode": "hybrid",
                "history": long_history,
            },
        )
        assert gen_resp.status_code == 200
        assert gen_resp.json()["source"] == "general"
        # Only 1 chat call (no rewrite_query because 0 documents are indexed)
        assert len(mock_ollama.chat_calls) == 1
        sent_messages = mock_ollama.chat_calls[0]["messages"]
        assert mock_ollama.chat_calls[0]["keep_alive"] == "15m"
        # System + last 4 history messages + final user message = 6 messages
        assert len(sent_messages) == 6
        assert [m["content"] for m in sent_messages[1:-1]] == [
            "what is Kadane algorithm",
            "Maximum subarray sum algorithm.",
            "is it O(n)?",
            "Yes, O(n) time.",
        ]
        assert sent_messages[-1]["content"] == "implement it in python and cpp"

        # 2. Ingest a PDF, then verify query without history skips rewrite_query
        pdf_bytes = _build_pdf(
            ["Kadane's algorithm runs in O(n) time using dynamic programming [kadane.pdf]."]
        )
        assert (
            client.post(
                "/ingest",
                files={"file": ("kadane.pdf", pdf_bytes, "application/pdf")},
            ).status_code
            == 200
        )

        mock_ollama.chat_calls.clear()
        mock_ollama.embed_inputs.clear()
        mock_ollama.next_grounded_answer = "It runs in O(n) time [kadane.pdf, p. 1]."

        no_hist = client.post(
            "/query",
            json={"question": "How fast is Kadane?", "top_k": 4, "mode": "hybrid"},
        )
        assert no_hist.status_code == 200
        assert no_hist.json()["source"] == "grounded"
        # Only 1 chat call (grounded generation, no rewrite)
        assert len(mock_ollama.chat_calls) == 1
        assert mock_ollama.embed_inputs[-1] == ["How fast is Kadane?"]

        # 3. Follow-up query with documents indexed AND non-empty history invokes rewrite_query
        mock_ollama.chat_calls.clear()
        mock_ollama.embed_inputs.clear()
        mock_ollama.next_rewritten_query = "What is the time complexity of Kadane's algorithm?"
        mock_ollama.next_grounded_answer = "Its time complexity is O(n) [kadane.pdf, p. 1]."

        follow_up = client.post(
            "/query",
            json={
                "question": "Why is it so fast?",
                "top_k": 4,
                "mode": "hybrid",
                "history": [
                    {"role": "user", "content": "How fast is Kadane?"},
                    {"role": "assistant", "content": "It runs in O(n) time [kadane.pdf, p. 1]."},
                ],
            },
        )
        assert follow_up.status_code == 200
        f_data = follow_up.json()
        assert f_data["source"] == "grounded"
        assert len(f_data["citations"]) == 1

        # 2 chat calls: first rewrite_query (temp=0.0), second grounded generation (temp=0.1)
        assert len(mock_ollama.chat_calls) == 2
        assert mock_ollama.chat_calls[0]["options"] == {"temperature": 0.0}
        assert mock_ollama.chat_calls[0]["keep_alive"] == "15m"
        # Retrieval embedded the rewritten standalone query, not raw "Why is it so fast?"
        assert mock_ollama.embed_inputs[-1] == [
            "What is the time complexity of Kadane's algorithm?"
        ]
        # Grounded chat call received the history turns before the Context prompt
        grounded_msgs = mock_ollama.chat_calls[1]["messages"]
        assert grounded_msgs[1] == {"role": "user", "content": "How fast is Kadane?"}
        assert grounded_msgs[2] == {
            "role": "assistant",
            "content": "It runs in O(n) time [kadane.pdf, p. 1].",
        }
        assert grounded_msgs[3]["content"].startswith("Context:\n")


def test_history_compaction_keeps_newest_and_truncates_old_assistant(tmp_path: Path) -> None:
    mock_ollama = MockOllamaClient()
    settings = Settings(data_dir=tmp_path)
    assert settings.max_history_messages == 6
    generator = GroundedGenerator(settings=settings, ollama_client=mock_ollama)

    old_python_code = "def kadane(arr):\n" + ("    x = 1\n" * 80)  # > 300 chars
    recent_rust_answer = "Rust is a systems programming language. " + ("Memory safety. " * 40)

    history = [
        {"role": "user", "content": "oldest turn should be dropped"},
        {"role": "assistant", "content": "oldest reply should be dropped"},
        {"role": "user", "content": "what is Kadane algorithm"},
        {"role": "assistant", "content": old_python_code},
        {"role": "user", "content": "explain C++ version"},
        {"role": "assistant", "content": "Short C++ note."},
        {"role": "user", "content": "what is Rust"},
        {"role": "assistant", "content": recent_rust_answer},
    ]

    generator.generate_general("implement hello world and kadane algo in it", history=history)
    assert len(mock_ollama.chat_calls) == 1
    sent = mock_ollama.chat_calls[0]["messages"]

    # System prompt contains pronoun resolution instruction
    assert "immediately preceding turn" in sent[0]["content"]

    # System + 6 newest messages + final user prompt = 8 messages
    assert len(sent) == 8
    kept_history = sent[1:-1]

    # Oldest 2 messages were dropped; newest 6 kept
    assert kept_history[0] == {"role": "user", "content": "what is Kadane algorithm"}
    # Older assistant turn (> 300 chars) was truncated with suffix
    assert kept_history[1]["role"] == "assistant"
    assert kept_history[1]["content"] == f"{old_python_code[:300]}... [truncated]"
    # Short older assistant turn (<= 300 chars) kept intact
    assert kept_history[3] == {"role": "assistant", "content": "Short C++ note."}
    # Most recent user + assistant turn preserved at full length (<= 1500 chars)
    assert kept_history[4] == {"role": "user", "content": "what is Rust"}
    assert kept_history[5] == {"role": "assistant", "content": recent_rust_answer}

    # Verify > 1500 chars in most recent turn is capped at 1500 chars
    very_long_recent = "R" * 2000
    compacted = generator._format_history(
        [
            {"role": "user", "content": "what is Rust"},
            {"role": "assistant", "content": very_long_recent},
        ]
    )
    assert len(compacted[1]["content"]) == 1500
