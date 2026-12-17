"""DeepEval evaluation script for CiteDocs."""

from __future__ import annotations

import httpx
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig, CacheConfig, DisplayConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

API_URL = "http://localhost:8000"

# Use llama3:8b if pulled (more reliable JSON output for judging); fallback to qwen2.5:3b
judge = OllamaModel(
    model="llama3:8b",
    base_url="http://localhost:11434",
    temperature=0,
)

QUESTIONS = [
    "What are the four core functions of the NIST AI RMF?",
    "What does COST02-BP02 recommend in the AWS Well-Architected Framework?",
    "How does NIST AI RMF define risk tolerance?",
]


def build_test_cases(mode: str = "hybrid_rerank") -> list[LLMTestCase]:
    """Query CiteDocs and build non-empty DeepEval test cases."""
    cases: list[LLMTestCase] = []
    for q in QUESTIONS:
        resp = httpx.post(
            f"{API_URL}/query",
            json={"question": q, "top_k": 4, "mode": mode, "strict_pdf_only": True},
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()

        retrieval_context = data.get("retrieved_contexts") or [
            c["snippet"] for c in data.get("citations", [])
        ]
        if not retrieval_context:
            print(
                f"[WARN] Skipping question with empty retrieval_context: {q!r} "
                f"(refused={data.get('refused')}, source={data.get('source')})"
            )
            continue

        cases.append(
            LLMTestCase(
                input=q,
                actual_output=data["answer"],
                retrieval_context=retrieval_context,
            )
        )
    return cases


if __name__ == "__main__":
    metrics = [
        FaithfulnessMetric(threshold=0.7, model=judge),
        AnswerRelevancyMetric(threshold=0.7, model=judge),
        ContextualRelevancyMetric(threshold=0.7, model=judge),
    ]
    test_cases = build_test_cases(mode="hybrid_rerank")
    if not test_cases:
        print("[WARN] No valid test cases with non-empty retrieval_context; skipping evaluation.")
    else:
        evaluate(
            test_cases=test_cases,
            metrics=metrics,
            async_config=AsyncConfig(run_async=False),
            cache_config=CacheConfig(write_cache=False),
            display_config=DisplayConfig(results_folder="eval/deepeval_results"),
        )
