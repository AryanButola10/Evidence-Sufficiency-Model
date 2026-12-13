"""
src/evidence_sufficiency/models.py

Structured output models for the Evidence Sufficiency Model (Phase 5).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

RecommendedAction = Literal["ANSWER", "RETRIEVE_MORE", "ABSTAIN"]


@dataclass
class SignalContribution:
    """Breakdown of how a single evidence dimension contributed to the ESM score."""

    signal: str
    raw_value: float
    effective_value: float
    weight: float
    contribution: float
    enabled: bool = True

    def to_dict(self) -> dict:
        return {
            "signal": self.signal,
            "raw_value": round(self.raw_value, 6),
            "effective_value": round(self.effective_value, 6),
            "weight": round(self.weight, 6),
            "contribution": round(self.contribution, 6),
            "enabled": self.enabled,
        }


@dataclass
class ESMAssessment:
    """Human-readable and structured diagnostic summary of evidence sufficiency."""

    summary: str
    strengths: list[str] = field(default_factory=list)
    weaknesses: list[str] = field(default_factory=list)
    has_conflict: bool = False
    conflict_override_applied: bool = False
    uncovered_aspects: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "summary": self.summary,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "has_conflict": self.has_conflict,
            "conflict_override_applied": self.conflict_override_applied,
            "uncovered_aspects": self.uncovered_aspects,
        }


@dataclass
class ESMResult:
    """Complete output produced by the Evidence Sufficiency Model."""

    query: str
    sufficiency_score: float
    confidence: float
    recommended_action: RecommendedAction
    strategy: str
    signal_contributions: list[SignalContribution]
    assessment: ESMAssessment
    disabled_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "sufficiency_score": round(self.sufficiency_score, 6),
            "confidence": round(self.confidence, 6),
            "recommended_action": self.recommended_action,
            "strategy": self.strategy,
            "disabled_signals": self.disabled_signals,
            "signal_contributions": [s.to_dict() for s in self.signal_contributions],
            "assessment": self.assessment.to_dict(),
        }
