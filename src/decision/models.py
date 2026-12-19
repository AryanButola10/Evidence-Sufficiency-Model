"""
src/decision/models.py

Structured data models and configuration for Phase 6 Adaptive Decision & Targeted Retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from config import settings
from src.evidence_evaluation.models import EvidenceEvaluationResult
from src.evidence_sufficiency.models import ESMResult, RecommendedAction
from src.retrieval.models import RetrievedPassage

FinalDecision = Literal["ANSWER", "ABSTAIN"]


@dataclass
class AdaptiveDecisionConfig:
    """
    Configuration for adaptive decision-making and loop stopping conditions.

    Attributes:
        max_iterations:       Hard upper bound on retrieval passes (prevents infinite loops).
        top_k_per_iteration:  Passages requested per retrieval pass.
        candidate_k:          Candidates fetched per retriever prior to fusion/reranking.
        max_evidence_pool:    Maximum cumulative unique passages retained across iterations.
        min_score_delta:      If non-zero, stops early when ESM score improves by less
                              than this delta after a follow-up retrieval pass.
        stop_on_no_new_evidence: If True, stops immediately when a follow-up retrieval
                                 yields zero unseen chunks.
    """

    max_iterations: int = field(default_factory=lambda: settings.esm_max_retrieval_iterations)
    top_k_per_iteration: int = 5
    candidate_k: int = 15
    max_evidence_pool: int = 10
    min_score_delta: float = 0.0
    stop_on_no_new_evidence: bool = True

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1, got {self.max_iterations}.")
        if self.top_k_per_iteration < 1:
            raise ValueError("top_k_per_iteration must be >= 1.")
        if self.max_evidence_pool < self.top_k_per_iteration:
            raise ValueError("max_evidence_pool must be >= top_k_per_iteration.")
        if self.min_score_delta < 0.0:
            raise ValueError("min_score_delta must be >= 0.0.")


@dataclass
class DecisionStepRecord:
    """Audit log entry for a single retrieval -> evaluation -> ESM -> decision step."""

    iteration: int
    query_used: str
    new_passages_count: int
    total_pool_count: int
    esm_score: float
    confidence: float
    esm_recommended_action: RecommendedAction
    decision_taken: RecommendedAction
    reason: str
    uncovered_aspects: list[str] = field(default_factory=list)
    has_conflict: bool = False

    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "query_used": self.query_used,
            "new_passages_count": self.new_passages_count,
            "total_pool_count": self.total_pool_count,
            "esm_score": round(self.esm_score, 6),
            "confidence": round(self.confidence, 6),
            "esm_recommended_action": self.esm_recommended_action,
            "decision_taken": self.decision_taken,
            "reason": self.reason,
            "uncovered_aspects": self.uncovered_aspects,
            "has_conflict": self.has_conflict,
        }


@dataclass
class AdaptiveDecisionResult:
    """Final outcome of the adaptive retrieval-and-decision loop."""

    original_query: str
    final_decision: FinalDecision
    stop_reason: str
    iterations_executed: int
    selected_passages: list[RetrievedPassage]
    final_evaluation: EvidenceEvaluationResult
    final_esm: ESMResult
    decision_trace: list[DecisionStepRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "original_query": self.original_query,
            "final_decision": self.final_decision,
            "stop_reason": self.stop_reason,
            "iterations_executed": self.iterations_executed,
            "total_selected_passages": len(self.selected_passages),
            "final_esm": self.final_esm.to_dict(),
            "final_evaluation": self.final_evaluation.to_dict(),
            "selected_passages": [p.to_dict() for p in self.selected_passages],
            "decision_trace": [step.to_dict() for step in self.decision_trace],
        }
