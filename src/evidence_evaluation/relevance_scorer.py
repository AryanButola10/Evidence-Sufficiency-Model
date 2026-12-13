"""
src/evidence_evaluation/relevance_scorer.py

Dimension 1 of Evidence Evaluation: Semantic Relevance.

Estimates how closely a retrieved passage relates to the user's query on [0, 1].
When retrieval scores from Phase 3 (BGE cross-encoder rerank_score and/or BGE-M3
semantic_score) are already attached to RetrievedPassage, RelevanceScorer reuses
them without running a redundant second encoder pass (important for M4 16 GB RAM).
If retrieval scores are absent, it falls back to an optional BaseEmbedder or a
deterministic lexical-overlap estimator.
"""
from __future__ import annotations

import math

from config import get_logger
from src.retrieval.bm25_retriever import tokenize
from src.retrieval.models import RetrievedPassage
from src.retrieval.semantic_retriever import BaseEmbedder

logger = get_logger(__name__)


def _clamp01(value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        return 0.0
    return max(0.0, min(1.0, fval))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _clamp01(dot / (na * nb))


class RelevanceScorer:
    """
    Scores passage-query relevance in [0.0, 1.0].

    Blending weights (when both cross-encoder rerank_score and bi-encoder
    semantic_score are present) default to 0.65 / 0.35 as an interpretable
    baseline: cross-encoder attention is sharper, while dense cosine anchors
    topical similarity.
    """

    def __init__(
        self,
        embedder: BaseEmbedder | None = None,
        rerank_weight: float = 0.65,
        semantic_weight: float = 0.35,
    ) -> None:
        if rerank_weight < 0 or semantic_weight < 0 or (rerank_weight + semantic_weight) == 0:
            raise ValueError("rerank_weight and semantic_weight must be non-negative and sum > 0.")
        total = rerank_weight + semantic_weight
        self.rerank_weight = rerank_weight / total
        self.semantic_weight = semantic_weight / total
        self.embedder = embedder

    def score_passages(self, query: str, passages: list[RetrievedPassage]) -> list[float]:
        """Return a relevance score in [0.0, 1.0] for each passage."""
        if not passages:
            return []
        if not query or not query.strip():
            return [0.0] * len(passages)

        # Precompute query embedding once only if any passage lacks scores and an embedder exists
        need_embedder = self.embedder is not None and any(
            p.rerank_score is None and p.semantic_score is None for p in passages
        )
        query_vec: list[float] | None = None
        doc_vecs: dict[int, list[float]] = {}
        if need_embedder and self.embedder is not None:
            missing_indices = [
                i for i, p in enumerate(passages)
                if p.rerank_score is None and p.semantic_score is None
            ]
            query_vec = self.embedder.encode_query(query)
            encoded = self.embedder.encode_documents([passages[i].chunk.text for i in missing_indices])
            for idx, vec in zip(missing_indices, encoded):
                doc_vecs[idx] = vec

        q_tokens = set(tokenize(query))
        scores: list[float] = []

        for idx, passage in enumerate(passages):
            has_rerank = passage.rerank_score is not None
            has_semantic = passage.semantic_score is not None

            if has_rerank and has_semantic:
                rerank = _clamp01(passage.rerank_score)  # type: ignore[arg-type]
                semantic = _clamp01(passage.semantic_score)  # type: ignore[arg-type]
                score = self.rerank_weight * rerank + self.semantic_weight * semantic
            elif has_rerank:
                score = _clamp01(passage.rerank_score)  # type: ignore[arg-type]
            elif has_semantic:
                score = _clamp01(passage.semantic_score)  # type: ignore[arg-type]
            elif idx in doc_vecs and query_vec is not None:
                score = _cosine(query_vec, doc_vecs[idx])
            else:
                p_tokens = set(tokenize(passage.chunk.text))
                score = len(q_tokens & p_tokens) / len(q_tokens) if q_tokens else 0.0

            scores.append(_clamp01(score))

        return scores
