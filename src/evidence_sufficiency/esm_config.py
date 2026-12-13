"""
src/evidence_sufficiency/esm_config.py

Configuration for the Evidence Sufficiency Model (ESM).

Research note:
    Initial weights and thresholds defined here represent a transparent,
    interpretable BASELINE HYPOTHESIS — not a scientifically validated optimum.
    They are parameterized explicitly so Phase 10 experiments can tune thresholds
    and run systematic ablation studies (removing entailment, contradiction,
    source reliability, or coverage individually).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from config import settings

SignalName = Literal[
    "relevance",
    "entailment",
    "contradiction",
    "source_reliability",
    "coverage",
]
AggregationStrategy = Literal["weighted_sum", "gated", "min_bottleneck"]


@dataclass
class ESMWeights:
    """
    Baseline hypothesis weights for the five evidence signals.

    Rationale for initial values:
        - relevance (0.25) & coverage (0.25): core topical & multi-hop completeness
        - contradiction (0.20, mapped as non-contradiction): strong safety guard
        - source_reliability (0.15): trust weighting
        - entailment (0.15): conservative weight because pre-generation query-NLI
          on MNLI checkpoints skews neutral on interrogative queries
    """

    relevance: float = 0.25
    entailment: float = 0.15
    contradiction: float = 0.20
    source_reliability: float = 0.15
    coverage: float = 0.25

    def __post_init__(self) -> None:
        raw = self.as_dict()
        for name, val in raw.items():
            if val < 0.0:
                raise ValueError(f"ESM weight '{name}' must be non-negative, got {val}.")
        if sum(raw.values()) <= 0.0:
            raise ValueError("Sum of ESM weights must be strictly positive.")

    def as_dict(self) -> dict[SignalName, float]:
        return {
            "relevance": float(self.relevance),
            "entailment": float(self.entailment),
            "contradiction": float(self.contradiction),
            "source_reliability": float(self.source_reliability),
            "coverage": float(self.coverage),
        }

    def normalized(
        self,
        disabled_signals: frozenset[SignalName] = frozenset(),
    ) -> dict[SignalName, float]:
        """Return weights normalized to 1.0 across active (non-ablated) signals."""
        active = {
            k: (0.0 if k in disabled_signals else v)
            for k, v in self.as_dict().items()
        }
        total = sum(active.values())
        if total <= 0.0:
            raise ValueError("At least one active signal must have positive weight.")
        return {k: v / total for k, v in active.items()}


@dataclass
class ESMConfig:
    """Complete configuration for an EvidenceSufficiencyModel instance."""

    upper_threshold: float = field(default_factory=lambda: settings.esm_upper_threshold)
    lower_threshold: float = field(default_factory=lambda: settings.esm_lower_threshold)
    strategy: AggregationStrategy = "weighted_sum"
    weights: ESMWeights = field(default_factory=ESMWeights)
    conflict_block_threshold: float = 0.50
    disabled_signals: frozenset[SignalName] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not 0.0 <= self.lower_threshold < self.upper_threshold <= 1.0:
            raise ValueError(
                f"Require 0.0 <= lower_threshold ({self.lower_threshold}) "
                f"< upper_threshold ({self.upper_threshold}) <= 1.0."
            )
        if not 0.0 <= self.conflict_block_threshold <= 1.0:
            raise ValueError("conflict_block_threshold must be in [0.0, 1.0].")
