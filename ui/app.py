"""Streamlit chat and document management UI for CiteDocs."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("CITEDOCS_API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="CiteDocs — Local Hybrid RAG",
    page_icon="📄",
    layout="wide",
)


def fetch_documents() -> list[dict[str, Any]]:
    """Fetch the list of indexed documents from the FastAPI backend."""
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{API_URL}/documents")
            resp.raise_for_status()
            return list(resp.json())
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Backend unreachable ({API_URL}): {exc}")
        return []


def _extract_error_detail(response: httpx.Response) -> str:
    """Parse FastAPI JSON error detail safely, falling back to raw response text."""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return str(payload.get("detail", response.text))
        return str(payload)
    except ValueError:
        return response.text or f"HTTP {response.status_code}"


def ingest_pdf_file(uploaded_file: Any) -> dict[str, Any] | None:
    """Upload and index a PDF via the FastAPI /ingest endpoint."""
    try:
        files = {
            "file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf"),
        }
        with httpx.Client(timeout=600.0) as client:
            resp = client.post(f"{API_URL}/ingest", files=files)
            resp.raise_for_status()
            return dict(resp.json())
    except httpx.HTTPStatusError as exc:
        detail = _extract_error_detail(exc.response)
        st.sidebar.error(f"Ingestion failed: {detail}")
        return None
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Ingestion request failed: {exc}")
        return None


def delete_doc(doc_id: str) -> bool:
    """Delete an indexed document by ID."""
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.delete(f"{API_URL}/documents/{doc_id}")
            resp.raise_for_status()
            return True
    except httpx.HTTPStatusError as exc:
        detail = _extract_error_detail(exc.response)
        st.sidebar.error(f"Delete failed: {detail}")
        return False
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Delete failed: {exc}")
        return False


def query_backend(
    question: str,
    top_k: int,
    mode: str,
    strict_pdf_only: bool,
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any] | None:
    """Send a question and recent chat history to the FastAPI /query endpoint."""
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{API_URL}/query",
                json={
                    "question": question,
                    "top_k": top_k,
                    "mode": mode,
                    "strict_pdf_only": strict_pdf_only,
                    "history": history or [],
                },
            )
            resp.raise_for_status()
            return dict(resp.json())
    except httpx.HTTPStatusError as exc:
        detail = _extract_error_detail(exc.response)
        st.error(f"Query failed: {detail}")
        return None
    except httpx.HTTPError as exc:
        st.error(f"Query request failed: {exc}")
        return None


def render_citations(
    citations: list[dict[str, Any]],
    latency_ms: float | None,
    source: str = "general",
) -> None:
    """Render source routing badge, latency, and expandable citation cards."""
    latency_part = f"Latency: {latency_ms:.1f} ms" if latency_ms is not None else "Latency: —"
    if source == "grounded":
        st.caption(
            f"Source: PDF Grounded · {latency_part} · Verified citations: {len(citations)}"
        )
    else:
        st.caption(f"Source: General Knowledge · {latency_part}")

    if not citations:
        return
    with st.expander(f"Sources ({len(citations)})", expanded=False):
        for citation in citations:
            header = (
                f"[{citation['filename']}, p. {citation['page']}] "
                f"— score: {citation['score']:.4f}"
            )
            st.markdown(f"**{header}**")
            st.text(citation["snippet"])


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("CiteDocs Controls")

    uploaded_pdf = st.file_uploader("Upload PDF", type=["pdf"], accept_multiple_files=False)
    if st.button("Index", type="primary", use_container_width=True, disabled=uploaded_pdf is None):
        with st.spinner("Extracting, chunking, and indexing..."):
            result = ingest_pdf_file(uploaded_pdf)
        if result is not None:
            st.success(
                f"Indexed `{result['filename']}` ({result['pages']} pages, "
                f"{result['chunks']} chunks)"
            )

    st.divider()
    retrieval_mode = st.radio(
        "Retrieval Mode",
        options=["hybrid_rerank", "hybrid", "dense"],
        index=0,
        horizontal=True,
    )
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=4, step=1)
    strict_pdf_only = st.toggle("Strict PDF-only mode", value=False)
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.subheader("Indexed Documents")
    docs = fetch_documents()
    if not docs:
        st.caption("No documents indexed yet.")
    else:
        for doc in docs:
            col_name, col_del = st.columns([4, 1])
            with col_name:
                st.markdown(f"**{doc['filename']}**  \n`{doc['chunks']} chunks`")
            with col_del:
                if st.button(
                    "🗑️",
                    key=f"del_{doc['doc_id']}",
                    help=f"Delete {doc['filename']}",
                ) and delete_doc(doc["doc_id"]):
                    st.rerun()

st.title("CiteDocs")
st.caption("Local, citation-verified hybrid RAG with adaptive general-knowledge routing.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("refused"):
            st.warning(msg["content"])
        else:
            st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_citations(
                msg.get("citations", []),
                msg.get("latency_ms"),
                source=msg.get("source", "general"),
            )

if prompt := st.chat_input("Ask anything or query your indexed PDFs..."):
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking and verifying citations..."):
            data = query_backend(
                prompt,
                top_k=top_k,
                mode=retrieval_mode,
                strict_pdf_only=strict_pdf_only,
                history=history,
            )
        if data is not None:
            answer = data["answer"]
            citations = data.get("citations", [])
            latency_ms = data.get("latency_ms")
            source = data.get("source", "general")
            refused = bool(data.get("refused", False))

            if refused:
                st.warning(answer)
            else:
                st.markdown(answer)
            render_citations(citations, latency_ms, source=source)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "citations": citations,
                    "latency_ms": latency_ms,
                    "source": source,
                    "refused": refused,
                }
            )
