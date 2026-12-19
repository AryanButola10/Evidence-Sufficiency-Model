"""
scripts/demo_phase6.py

Phase 6 Demonstration Script — Adaptive Decision & Targeted Retrieval.

Demonstrates offline (zero model downloads) how Phases 3 -> 4 -> 5 -> 6 work together:
    Case 1: Immediate ANSWER in 1 iteration
    Case 2: Multi-hop RETRIEVE_MORE -> targeted reformulation -> ANSWER in 2 iterations
    Case 3: Stopping condition -> ABSTAIN when evidence stays conflicting/incomplete

Run from project root:
    python scripts/demo_phase6.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decision.models import AdaptiveDecisionConfig
from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.bm25_retriever import BM25Retriever, tokenize
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedPassage
from src.retrieval.reranker import BaseReranker
from src.retrieval.semantic_retriever import BaseEmbedder, SemanticRetriever


class _ToyEmbedder(BaseEmbedder):
    VOCAB = [
        "inception", "director", "christopher", "nolan", "nationality",
        "british", "american", "alpha", "lab", "1995", "2001", "paris", "eiffel",
    ]

    @property
    def dimension(self) -> int:
        return len(self.VOCAB)

    def _vec(self, text: str) -> list[float]:
        toks = set(tokenize(text))
        vec = [1.0 if w in toks else 0.0 for w in self.VOCAB]
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._vec(query)


class _ToyReranker(BaseReranker):
    def rerank(self, query: str, passages: list[RetrievedPassage], top_k=None):
        q_toks = set(tokenize(query))
        out = []
        for p in passages:
            p_toks = set(tokenize(p.chunk.text))
            overlap = len(q_toks & p_toks) / max(len(q_toks), 1)
            score = min(0.95, 0.50 + 0.45 * overlap)
            out.append(
                RetrievedPassage(
                    chunk=p.chunk,
                    score=score,
                    rank=0,
                    method="reranked",
                    bm25_score=p.bm25_score,
                    semantic_score=p.semantic_score,
                    rrf_score=p.rrf_score,
                    rerank_score=score,
                )
            )
        out.sort(key=lambda x: x.score, reverse=True)
        if top_k is not None:
            out = out[:top_k]
        for idx, p in enumerate(out, start=1):
            p.rank = idx
        return out


class _ToyNLI(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        res = []
        for premise, hypothesis in pairs:
            p, h = premise.lower(), hypothesis.lower()
            if ("1995" in p and "2001" in h) or ("2001" in p and "1995" in h):
                res.append(NLIProbs(0.03, 0.05, 0.92))
            elif "eiffel" in p and "eiffel" in h:
                res.append(NLIProbs(0.85, 0.12, 0.03))
            elif any(w in p for w in ("nolan", "nationality")) and ("inception" in h or "nationality" in h):
                res.append(NLIProbs(0.75, 0.20, 0.05))
            else:
                res.append(NLIProbs(0.15, 0.75, 0.10))
        return res


def _build_pipeline() -> AdaptiveRAGPipeline:
    chunks = [
        DocumentChunk.create(
            "d1",
            "wikipedia_eiffel.pdf",
            0,
            "The Eiffel Tower is located in Paris, France, and opened in 1889.",
            page_number=1,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d2",
            "wikipedia_inception.pdf",
            0,
            "Inception is a 2010 science fiction film; Christopher Nolan served as its director.",
            page_number=1,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d3",
            "wikipedia_nolan.pdf",
            0,
            "Christopher Nolan holds British and American dual nationality.",
            page_number=2,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d4",
            "official_report.gov.pdf",
            0,
            "Alpha Research Lab was founded in 1995.",
            page_number=1,
            source_metadata={"domain": "science.gov"},
        ),
        DocumentChunk.create(
            "d5",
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

    return AdaptiveRAGPipeline(
        retriever=retriever,
        evaluator=EvidenceEvaluator(nli_backend=_ToyNLI()),
        esm_model=EvidenceSufficiencyModel(ESMConfig(strategy="gated")),
        decision_config=AdaptiveDecisionConfig(
            max_iterations=3,
            top_k_per_iteration=1,  # Forces multi-hop retrieval one passage at a time
            candidate_k=5,
            max_evidence_pool=6,
        ),
    )


def _print_trace(title: str, pipeline: AdaptiveRAGPipeline, query: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(f"Query: {query}")

    res = pipeline.run(query=query)
    print(
        f"Final Decision: {res.final_decision} | Iterations: {res.iterations_executed} "
        f"| Pool: {len(res.selected_passages)} passage(s)"
    )
    print(f"Stop Reason:    {res.stop_reason}\n")

    for step in res.decision_trace:
        print(
            f"  [Iter {step.iteration}] query='{step.query_used}' | new={step.new_passages_count} "
            f"| pool={step.total_pool_count} | esm={step.esm_score:.3f} "
            f"| decision={step.decision_taken}"
        )
        print(f"           uncovered={step.uncovered_aspects}, conflict={step.has_conflict}")


def main() -> None:
    pipeline = _build_pipeline()

    _print_trace(
        "Case 1 — Immediate Single-Pass ANSWER",
        pipeline,
        "Where is the Eiffel Tower located?",
    )
    _print_trace(
        "Case 2 — Multi-Hop RETRIEVE_MORE -> Targeted Query -> ANSWER",
        pipeline,
        "What nationality was the director of Inception?",
    )

    # Allow 2 passages per iteration so conflicting sources surface together in Case 3
    pipeline.decision_config.top_k_per_iteration = 2
    _print_trace(
        "Case 3 — Unresolved Conflict / Iteration Exhaustion -> ABSTAIN",
        pipeline,
        "When was Alpha Research Lab founded?",
    )


if __name__ == "__main__":
    main()
