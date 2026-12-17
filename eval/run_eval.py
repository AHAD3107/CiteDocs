"""Benchmark runner comparing dense vs. hybrid retrieval modes against eval_set.json."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Literal

import httpx

from citedocs.config import Settings
from citedocs.generator import REFUSAL_TEXT, GroundedGenerator
from citedocs.ingest import IndexStore
from citedocs.retriever import HybridRetriever


def percentile(values: list[float], pct: float) -> float:
    """Compute a linearly interpolated percentile (0..100) for non-empty values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def matches_expected(citation: dict[str, Any], expected_sources: list[dict[str, Any]]) -> bool:
    """Return True if a citation matches any expected (filename, page) pair."""
    c_file = str(citation.get("filename", "")).strip().lower()
    c_page = citation.get("page")
    for src in expected_sources:
        exp_file = str(src.get("filename", "")).strip().lower()
        exp_page = src.get("page")
        if c_file == exp_file and (exp_page is None or c_page == exp_page):
            return True
    return False


def run_query_http(
    client: httpx.Client,
    api_url: str,
    question: str,
    top_k: int,
    mode: Literal["dense", "hybrid", "hybrid_rerank"],
    strict_pdf_only: bool,
) -> dict[str, Any]:
    """Query the running FastAPI /query endpoint."""
    resp = client.post(
        f"{api_url.rstrip('/')}/query",
        json={
            "question": question,
            "top_k": top_k,
            "mode": mode,
            "strict_pdf_only": strict_pdf_only,
        },
    )
    resp.raise_for_status()
    return dict(resp.json())


def run_query_local(
    retriever: HybridRetriever,
    generator: GroundedGenerator,
    question: str,
    top_k: int,
    mode: Literal["dense", "hybrid", "hybrid_rerank"],
    strict_pdf_only: bool,
) -> dict[str, Any]:
    """Run HybridRetriever + GroundedGenerator in-process without HTTP."""
    start = time.perf_counter()
    retrieval = retriever.retrieve(question=question, top_k=top_k, mode=mode)
    if retrieval.refused:
        if strict_pdf_only:
            result = {
                "answer": REFUSAL_TEXT,
                "refused": True,
                "source": "general",
                "citations": [],
            }
        else:
            answer, citations = generator.generate_general(question)
            result = {
                "answer": answer,
                "refused": False,
                "source": "general",
                "citations": [c.model_dump() for c in citations],
            }
    else:
        generation = generator.generate(
            question=question,
            chunks=retrieval.chunks,
            strict_pdf_only=strict_pdf_only,
        )
        result = {
            "answer": generation.answer,
            "refused": generation.refused,
            "source": generation.source,
            "citations": [c.model_dump() for c in generation.citations],
        }
    result["latency_ms"] = (time.perf_counter() - start) * 1000.0
    return result


def evaluate_mode(
    items: list[dict[str, Any]],
    mode: Literal["dense", "hybrid", "hybrid_rerank"],
    top_k: int,
    local: bool,
    api_url: str,
    strict_pdf_only: bool = False,
    retriever: HybridRetriever | None = None,
    generator: GroundedGenerator | None = None,
) -> dict[str, float]:
    """Evaluate all items for a single retrieval mode and return aggregate metrics."""
    answerable_count = 0
    hit_at_3 = 0
    reciprocal_ranks: list[float] = []
    routing_correct = 0
    latencies: list[float] = []

    http_client = None if local else httpx.Client(timeout=120.0)
    try:
        for item in items:
            question = str(item["question"])
            answerable = bool(item.get("answerable", True))
            expected_sources = list(item.get("expected_sources") or [])
            if not expected_sources and item.get("expected_filename"):
                expected_sources = [
                    {
                        "filename": item["expected_filename"],
                        "page": item.get("expected_page"),
                    }
                ]

            if local:
                assert retriever is not None and generator is not None
                result = run_query_local(
                    retriever,
                    generator,
                    question,
                    top_k,
                    mode,
                    strict_pdf_only,
                )
            else:
                assert http_client is not None
                result = run_query_http(
                    http_client,
                    api_url,
                    question,
                    top_k,
                    mode,
                    strict_pdf_only,
                )

            latencies.append(float(result.get("latency_ms", 0.0)))
            refused = bool(result.get("refused", False))
            source = str(result.get("source", "general"))
            citations = list(result.get("citations") or [])

            if answerable:
                if not refused and source == "grounded":
                    routing_correct += 1
            else:
                if strict_pdf_only:
                    if refused:
                        routing_correct += 1
                elif not refused and source == "general":
                    routing_correct += 1

            if answerable:
                answerable_count += 1
                first_rank: int | None = None
                if not refused and source == "grounded":
                    for rank, cit in enumerate(citations, start=1):
                        if matches_expected(cit, expected_sources):
                            first_rank = rank
                            break
                if first_rank is not None:
                    if first_rank <= 3:
                        hit_at_3 += 1
                    reciprocal_ranks.append(1.0 / first_rank)
                else:
                    reciprocal_ranks.append(0.0)
    finally:
        if http_client is not None:
            http_client.close()

    total = len(items)
    return {
        "hit_at_3": (hit_at_3 / answerable_count) if answerable_count else 0.0,
        "mrr": (sum(reciprocal_ranks) / answerable_count) if answerable_count else 0.0,
        "routing_acc": (routing_correct / total) if total else 0.0,
        "p50_ms": percentile(latencies, 50.0),
        "p95_ms": percentile(latencies, 95.0),
    }


def format_markdown_table(
    results: dict[str, dict[str, float]],
    strict_pdf_only: bool = False,
) -> str:
    """Format benchmark metrics as a Markdown table."""
    acc_header = "Refusal Acc" if strict_pdf_only else "Routing Acc"
    lines = [
        f"| Mode | Hit@3 | MRR | {acc_header} | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, metrics in results.items():
        lines.append(
            f"| {mode} | {metrics['hit_at_3']:.3f} | {metrics['mrr']:.3f} | "
            f"{metrics['routing_acc']:.3f} | {metrics['p50_ms']:.1f} | {metrics['p95_ms']:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CiteDocs dense vs. hybrid evaluation.")
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path(__file__).parent / "eval_set.json",
        help="Path to the evaluation JSON file.",
    )
    parser.add_argument(
        "--api-url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the running FastAPI backend.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Call HybridRetriever and GroundedGenerator directly without HTTP.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Enable strict_pdf_only mode (verify refusal instead of general fallback).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of chunks to retrieve per query.",
    )
    args = parser.parse_args()

    items = json.loads(args.eval_file.read_text(encoding="utf-8"))

    retriever: HybridRetriever | None = None
    generator: GroundedGenerator | None = None
    if args.local:
        settings = Settings()
        store = IndexStore(settings=settings)
        retriever = HybridRetriever(store=store, settings=settings)
        generator = GroundedGenerator(settings=settings)

    summary: dict[str, dict[str, float]] = {}
    for mode in ("dense", "hybrid", "hybrid_rerank"):
        summary[mode] = evaluate_mode(
            items=items,
            mode=mode,
            top_k=args.top_k,
            local=args.local,
            api_url=args.api_url,
            strict_pdf_only=args.strict,
            retriever=retriever,
            generator=generator,
        )

    print(format_markdown_table(summary, strict_pdf_only=args.strict))


if __name__ == "__main__":
    main()
