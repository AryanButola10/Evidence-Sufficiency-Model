"""
scripts/demo_phase7.py

Phase 7 Demonstration Script — End-to-End Grounded Answer Generation (Phases 3 -> 7).

Run offline with deterministic mock LLM (zero downloads / no Ollama needed):
    python scripts/demo_phase7.py --mock

Run with live LLM configured in .env (Ollama llama3.2:3b or Groq):
    python scripts/demo_phase7.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.demo_phase6 import _ToyEmbedder, _ToyNLI, _ToyReranker
from src.decision.models import AdaptiveDecisionConfig
from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_provider import LLMProvider, LLMResponse
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.semantic_retriever import SemanticRetriever


class _MockLLMProvider(LLMProvider):
    """Deterministic mock LLM for offline Phase 7 demonstration."""

    @property
    def provider_name(self) -> str:
        return "mock-llm"

    @property
    def active_model(self) -> str:
        return "mock-llama-3.2"

    def health_check(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        **kwargs,
    ) -> LLMResponse:
        if "Inception" in prompt and "Christopher Nolan" in prompt:
            text = (
                "Inception was directed by Christopher Nolan [1], who holds "
                "British and American dual nationality [2]."
            )
        else:
            text = "Based on the retrieved evidence, the claim is supported [1]."
        return LLMResponse(
            content=text,
            model=self.active_model,
            provider=self.provider_name,
            prompt_tokens=180,
            completion_tokens=28,
            total_tokens=208,
        )


def _build_pipeline(use_mock_llm: bool) -> AdaptiveRAGPipeline:
    chunks = [
        DocumentChunk.create(
            "d1",
            "wikipedia_inception.pdf",
            0,
            "Inception is a 2010 science fiction film; Christopher Nolan served as its director.",
            page_number=1,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d2",
            "wikipedia_nolan.pdf",
            0,
            "Christopher Nolan holds British and American dual nationality.",
            page_number=2,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d3",
            "official_report.gov.pdf",
            0,
            "Alpha Research Lab was founded in 1995.",
            page_number=1,
            source_metadata={"domain": "science.gov"},
        ),
        DocumentChunk.create(
            "d4",
            "forum_blog.pdf",
            0,
            "Alpha Research Lab was founded in 2001.",
            page_number=1,
            source_metadata={"source_type": "blog"},
        ),
    ]

    retriever = HybridRetriever(
        bm25_retriever=BM25Retriever(),
        semantic_retriever=SemanticRetriever(embedder=_ToyEmbedder()),
        reranker=_ToyReranker(),
    )
    retriever.index_chunks(chunks)

    generator = (
        AnswerGenerator(llm_provider=_MockLLMProvider())
        if use_mock_llm
        else AnswerGenerator()
    )

    return AdaptiveRAGPipeline(
        retriever=retriever,
        evaluator=EvidenceEvaluator(nli_backend=_ToyNLI()),
        esm_model=EvidenceSufficiencyModel(ESMConfig(strategy="gated")),
        decision_config=AdaptiveDecisionConfig(
            max_iterations=3,
            top_k_per_iteration=1,
            candidate_k=5,
            max_evidence_pool=6,
        ),
        answer_generator=generator,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7 End-to-End RAG Demo")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use offline mock LLM instead of live Ollama/Groq.",
    )
    args = parser.parse_args()

    print("=" * 78)
    print(f"Phase 7 — Grounded Answer Generation Demo ({'MOCK LLM' if args.mock else 'LIVE LLM'})")
    print("=" * 78)

    pipeline = _build_pipeline(use_mock_llm=args.mock)

    # Case 1: Multi-hop ANSWER -> LLM generates grounded response with citations
    q1 = "What nationality was the director of Inception?"
    res1 = pipeline.run_with_generation(q1)
    print(f"\n[Case 1] Query: {q1}")
    print(
        f"Decision: {res1.decision_result.final_decision} "
        f"(iterations={res1.decision_result.iterations_executed}, "
        f"esm={res1.decision_result.final_esm.sufficiency_score:.3f})"
    )
    print(f"LLM: {res1.answer.llm_provider} / {res1.answer.model}")
    print(f"Answer: {res1.answer.answer_text}")
    print("Cited Sources:")
    for ref in res1.answer.cited_sources:
        print(f"  [{ref.citation_id}] {ref.document_name} (p.{ref.page_number}) — {ref.snippet}")

    # Case 2: Conflicting evidence -> ABSTAIN without calling LLM
    pipeline.decision_config.top_k_per_iteration = 2
    q2 = "When was Alpha Research Lab founded?"
    res2 = pipeline.run_with_generation(q2)
    print(f"\n[Case 2] Query: {q2}")
    print(
        f"Decision: {res2.decision_result.final_decision} "
        f"(abstained={res2.answer.abstained}, llm_provider={res2.answer.llm_provider})"
    )
    print(f"Answer: {res2.answer.answer_text}")


if __name__ == "__main__":
    main()
