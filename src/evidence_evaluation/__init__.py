"""
src/evidence_evaluation/__init__.py

Public exports for Phase 4 Evidence Evaluation.
"""
from src.evidence_evaluation.contradiction_detector import ContradictionDetector
from src.evidence_evaluation.coverage_estimator import (
    CoverageAnalysis,
    CoverageEstimator,
    extract_query_aspects,
)
from src.evidence_evaluation.entailment_scorer import (
    EntailmentScorer,
    default_query_hypothesis,
)
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import (
    ContradictionConflict,
    EvidenceEvaluationResult,
    NLIProbs,
    PassageEvidenceScore,
)
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.evidence_evaluation.relevance_scorer import RelevanceScorer
from src.evidence_evaluation.source_reliability import (
    SourceReliabilityAssessment,
    SourceReliabilityScorer,
)

__all__ = [
    "BaseNLIBackend",
    "ContradictionConflict",
    "ContradictionDetector",
    "CoverageAnalysis",
    "CoverageEstimator",
    "DeBERTaNLIBackend",
    "EntailmentScorer",
    "EvidenceEvaluationResult",
    "EvidenceEvaluator",
    "NLIProbs",
    "PassageEvidenceScore",
    "RelevanceScorer",
    "SourceReliabilityAssessment",
    "SourceReliabilityScorer",
    "default_query_hypothesis",
    "extract_query_aspects",
]
