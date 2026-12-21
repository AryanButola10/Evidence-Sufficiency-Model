"""
api/schemas/request_schemas.py
Pydantic request models for all API endpoints.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request body for the Phase 7 end-to-end grounded query endpoint."""
    query: str = Field(..., min_length=3, description="The user's question.")
    top_k: int = Field(default=5, ge=1, le=20, description="Passages per retrieval pass.")
    candidate_k: int = Field(default=15, ge=1, le=100)
    max_iterations: int | None = Field(default=None, ge=1, le=10)
    mode: Literal["hybrid", "bm25", "semantic"] = Field(default="hybrid")
    use_reranker: bool = Field(default=True)
    strategy: Literal["weighted_sum", "gated", "min_bottleneck"] | None = Field(default=None)
    disabled_signals: list[
        Literal["relevance", "entailment", "contradiction", "source_reliability", "coverage"]
    ] | None = Field(default=None)
    use_eval_model: bool = Field(default=False, description="Use evaluation-quality LLM.")


class RetrievalSearchRequest(BaseModel):
    """Request body for Phase 3 hybrid retrieval inspection."""
    query: str = Field(..., min_length=2, description="Search query string.")
    top_k: int = Field(default=5, ge=1, le=50, description="Final passages to return.")
    candidate_k: int = Field(
        default=15,
        ge=1,
        le=100,
        description="Candidates per retriever prior to fusion/reranking.",
    )
    mode: Literal["hybrid", "bm25", "semantic"] = Field(
        default="hybrid",
        description="Retrieval mode: hybrid (BM25+BGE-M3+RRF), bm25 only, or semantic only.",
    )
    use_reranker: bool = Field(
        default=True,
        description="Apply BGE cross-encoder reranking to fused candidates.",
    )


class EvidenceEvaluateRequest(BaseModel):
    """Request body for Phase 4 retrieval + five-dimensional evidence evaluation."""
    query: str = Field(..., min_length=2, description="Query to retrieve and evaluate evidence for.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of passages to evaluate.")
    candidate_k: int = Field(default=15, ge=1, le=100, description="Candidates per retriever.")
    mode: Literal["hybrid", "bm25", "semantic"] = Field(default="hybrid")
    use_reranker: bool = Field(default=True)


class SufficiencyEvaluateRequest(BaseModel):
    """Request body for Phase 5 retrieval + evidence evaluation + ESM scoring."""
    query: str = Field(..., min_length=2, description="Query to assess evidence sufficiency for.")
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=15, ge=1, le=100)
    mode: Literal["hybrid", "bm25", "semantic"] = Field(default="hybrid")
    use_reranker: bool = Field(default=True)
    strategy: Literal["weighted_sum", "gated", "min_bottleneck"] | None = Field(
        default=None,
        description="Optional aggregation strategy override for comparison.",
    )
    disabled_signals: list[
        Literal["relevance", "entailment", "contradiction", "source_reliability", "coverage"]
    ] | None = Field(
        default=None,
        description="Optional signals to ablate during sufficiency scoring.",
    )


class AdaptiveDecisionRequest(BaseModel):
    """Request body for Phase 6 adaptive retrieval + sufficiency decision loop."""
    query: str = Field(..., min_length=2, description="User query to resolve adaptively.")
    max_iterations: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional override for maximum retrieval iterations.",
    )
    top_k_per_iteration: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=15, ge=1, le=100)
    mode: Literal["hybrid", "bm25", "semantic"] = Field(default="hybrid")
    use_reranker: bool = Field(default=True)
    strategy: Literal["weighted_sum", "gated", "min_bottleneck"] | None = Field(default=None)
    disabled_signals: list[
        Literal["relevance", "entailment", "contradiction", "source_reliability", "coverage"]
    ] | None = Field(default=None)
