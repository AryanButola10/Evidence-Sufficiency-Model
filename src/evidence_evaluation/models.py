"""
src/evidence_evaluation/models.py

Structured data models for Phase 4 Evidence Evaluation.

Every retrieved passage is evaluated independently across five research signals:
    1. Semantic relevance
    2. Entailment
    3. Contradiction
    4. Source reliability
    5. Evidence coverage

These structured scores are the exact inputs consumed by Phase 5 (Evidence
Sufficiency Model) and Phase 10 (Ablation Studies).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class NLIProbs:
    """Three-way Natural Language Inference probability distribution."""

    entailment: float
    neutral: float
    contradiction: float

    def to_dict(self) -> dict[str, float]:
        return {
            "entailment": round(self.entailment, 6),
            "neutral": round(self.neutral, 6),
            "contradiction": round(self.contradiction, 6),
        }


@dataclass
class ContradictionConflict:
    """Detected pairwise conflict between two retrieved passages."""

    chunk_id_a: str
    chunk_id_b: str
    contradiction_score: float
    document_a: str
    document_b: str
    snippet_a: str
    snippet_b: str

    def to_dict(self) -> dict:
        return {
            "chunk_id_a": self.chunk_id_a,
            "chunk_id_b": self.chunk_id_b,
            "contradiction_score": round(self.contradiction_score, 6),
            "document_a": self.document_a,
            "document_b": self.document_b,
            "snippet_a": self.snippet_a,
            "snippet_b": self.snippet_b,
        }


@dataclass
class PassageEvidenceScore:
    """Five-dimensional evidence quality scores for a single passage."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    relevance: float
    entailment: float
    contradiction: float
    source_reliability: float
    coverage: float
    nli_neutral: float = 0.0
    reliability_tier: str = "medium"
    reliability_reason: str = ""
    matched_aspects: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "scores": {
                "relevance": round(self.relevance, 6),
                "entailment": round(self.entailment, 6),
                "contradiction": round(self.contradiction, 6),
                "source_reliability": round(self.source_reliability, 6),
                "coverage": round(self.coverage, 6),
                "nli_neutral": round(self.nli_neutral, 6),
            },
            "reliability_tier": self.reliability_tier,
            "reliability_reason": self.reliability_reason,
            "matched_aspects": self.matched_aspects,
        }


@dataclass
class EvidenceEvaluationResult:
    """Complete passage-level and set-level evidence evaluation for a query."""

    query: str
    passage_scores: list[PassageEvidenceScore]
    conflicts: list[ContradictionConflict]
    query_aspects: list[str]
    covered_aspects: list[str]
    uncovered_aspects: list[str]
    max_relevance: float = 0.0
    mean_relevance: float = 0.0
    max_entailment: float = 0.0
    mean_entailment: float = 0.0
    max_contradiction: float = 0.0
    mean_contradiction: float = 0.0
    mean_source_reliability: float = 0.0
    collective_coverage: float = 0.0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "total_passages_evaluated": len(self.passage_scores),
            "summary": {
                "max_relevance": round(self.max_relevance, 6),
                "mean_relevance": round(self.mean_relevance, 6),
                "max_entailment": round(self.max_entailment, 6),
                "mean_entailment": round(self.mean_entailment, 6),
                "max_contradiction": round(self.max_contradiction, 6),
                "mean_contradiction": round(self.mean_contradiction, 6),
                "mean_source_reliability": round(self.mean_source_reliability, 6),
                "collective_coverage": round(self.collective_coverage, 6),
                "conflict_count": len(self.conflicts),
            },
            "coverage_details": {
                "query_aspects": self.query_aspects,
                "covered_aspects": self.covered_aspects,
                "uncovered_aspects": self.uncovered_aspects,
            },
            "conflicts": [c.to_dict() for c in self.conflicts],
            "passage_scores": [p.to_dict() for p in self.passage_scores],
        }
