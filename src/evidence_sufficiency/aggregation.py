"""
src/evidence_sufficiency/aggregation.py

Interpretable evidence signal extraction and aggregation strategies for ESM.

Three strategies are provided so Phase 10 experiments can compare them directly:
    1. WeightedSumAggregator   — Transparent linear baseline hypothesis
    2. GatedSufficiencyAggregator — Conditions trust & non-contradiction on
                                    topical relevance + coverage so irrelevant
                                    trusted sources cannot inflate sufficiency
    3. MinBottleneckAggregator — Weakest-link conservative aggregation
"""
from __future__ import annotations

import math
import statistics
from abc import ABC, abstractmethod
from dataclasses import dataclass

from src.evidence_evaluation.models import EvidenceEvaluationResult
from src.evidence_sufficiency.esm_config import (
    AggregationStrategy,
    ESMConfig,
    SignalName,
)
from src.evidence_sufficiency.models import SignalContribution


def _clamp01(value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        return 0.0
    return max(0.0, min(1.0, fval))


@dataclass
class ExtractedSignals:
    """Normalized [0, 1] set-level signals extracted from Phase 4 evaluation."""

    relevance: float
    entailment: float
    contradiction: float
    non_contradiction: float
    source_reliability: float
    coverage: float
    conflict_count: int
    passage_count: int

    def raw_signal_map(self) -> dict[SignalName, float]:
        return {
            "relevance": self.relevance,
            "entailment": self.entailment,
            "contradiction": self.contradiction,
            "source_reliability": self.source_reliability,
            "coverage": self.coverage,
        }


def extract_signals(evaluation: EvidenceEvaluationResult) -> ExtractedSignals:
    """Distill passage-level and set-level Phase 4 results into ESM inputs."""
    if not evaluation.passage_scores:
        return ExtractedSignals(
            relevance=0.0,
            entailment=0.0,
            contradiction=0.0,
            non_contradiction=0.0,
            source_reliability=0.0,
            coverage=0.0,
            conflict_count=0,
            passage_count=0,
        )

    blended_relevance = _clamp01(0.70 * evaluation.max_relevance + 0.30 * evaluation.mean_relevance)
    contradiction = _clamp01(evaluation.max_contradiction)

    return ExtractedSignals(
        relevance=blended_relevance,
        entailment=_clamp01(evaluation.max_entailment),
        contradiction=contradiction,
        non_contradiction=_clamp01(1.0 - contradiction),
        source_reliability=_clamp01(evaluation.mean_source_reliability),
        coverage=_clamp01(evaluation.collective_coverage),
        conflict_count=len(evaluation.conflicts),
        passage_count=len(evaluation.passage_scores),
    )


class BaseAggregator(ABC):
    """Abstract aggregator mapping ExtractedSignals + ESMConfig -> (score, contributions)."""

    @abstractmethod
    def aggregate(
        self,
        signals: ExtractedSignals,
        config: ESMConfig,
    ) -> tuple[float, list[SignalContribution]]:
        """Return (sufficiency_score in [0, 1], per-signal contributions)."""


def _build_contributions(
    signals: ExtractedSignals,
    effective_values: dict[SignalName, float],
    config: ESMConfig,
) -> list[SignalContribution]:
    raw_map = signals.raw_signal_map()
    norm_weights = config.weights.normalized(config.disabled_signals)
    order: tuple[SignalName, ...] = (
        "relevance",
        "entailment",
        "contradiction",
        "source_reliability",
        "coverage",
    )

    contributions: list[SignalContribution] = []
    for name in order:
        enabled = name not in config.disabled_signals
        w = norm_weights[name]
        eff = effective_values[name] if enabled else 0.0
        contributions.append(
            SignalContribution(
                signal=name,
                raw_value=raw_map[name],
                effective_value=eff,
                weight=w,
                contribution=w * eff,
                enabled=enabled,
            )
        )
    return contributions


class WeightedSumAggregator(BaseAggregator):
    """
    Transparent linear baseline:
        score = sum_s norm_weight[s] * effective_value[s]
    where effective_value['contradiction'] = 1.0 - max_contradiction.
    """

    def aggregate(
        self,
        signals: ExtractedSignals,
        config: ESMConfig,
    ) -> tuple[float, list[SignalContribution]]:
        effective: dict[SignalName, float] = {
            "relevance": signals.relevance,
            "entailment": signals.entailment,
            "contradiction": signals.non_contradiction,
            "source_reliability": signals.source_reliability,
            "coverage": signals.coverage,
        }
        contributions = _build_contributions(signals, effective, config)
        score = _clamp01(sum(c.contribution for c in contributions))
        return score, contributions


class GatedSufficiencyAggregator(BaseAggregator):
    """
    Grounds source_reliability and non_contradiction by topical grounding
    (relevance + coverage) so irrelevant high-trust documents cannot earn
    artificial sufficiency credit.
    """

    def aggregate(
        self,
        signals: ExtractedSignals,
        config: ESMConfig,
    ) -> tuple[float, list[SignalContribution]]:
        # Determine grounding gate from active grounding signals
        rel_active = "relevance" not in config.disabled_signals
        cov_active = "coverage" not in config.disabled_signals
        if rel_active and cov_active:
            gate = _clamp01(0.60 * signals.relevance + 0.40 * signals.coverage)
        elif rel_active:
            gate = signals.relevance
        elif cov_active:
            gate = signals.coverage
        else:
            gate = 1.0

        effective: dict[SignalName, float] = {
            "relevance": signals.relevance,
            "entailment": signals.entailment,
            "contradiction": signals.non_contradiction * gate,
            "source_reliability": signals.source_reliability * gate,
            "coverage": signals.coverage,
        }
        contributions = _build_contributions(signals, effective, config)
        score = _clamp01(sum(c.contribution for c in contributions))
        return score, contributions


class MinBottleneckAggregator(BaseAggregator):
    """
    Conservative weakest-link aggregator: blends weighted sum (0.45) with the
    minimum active effective signal (0.55) to penalize missing hops or conflicts.
    """

    def aggregate(
        self,
        signals: ExtractedSignals,
        config: ESMConfig,
    ) -> tuple[float, list[SignalContribution]]:
        effective: dict[SignalName, float] = {
            "relevance": signals.relevance,
            "entailment": signals.entailment,
            "contradiction": signals.non_contradiction,
            "source_reliability": signals.source_reliability,
            "coverage": signals.coverage,
        }
        contributions = _build_contributions(signals, effective, config)
        linear_score = sum(c.contribution for c in contributions)
        active_vals = [c.effective_value for c in contributions if c.enabled]
        bottleneck = min(active_vals) if active_vals else 0.0
        score = _clamp01(0.45 * linear_score + 0.55 * bottleneck)
        return score, contributions


def get_aggregator(strategy: AggregationStrategy) -> BaseAggregator:
    """Factory mapping strategy name to its aggregator implementation."""
    if strategy == "weighted_sum":
        return WeightedSumAggregator()
    if strategy == "gated":
        return GatedSufficiencyAggregator()
    if strategy == "min_bottleneck":
        return MinBottleneckAggregator()
    raise ValueError(
        f"Unknown ESM aggregation strategy '{strategy}'. "
        "Choose 'weighted_sum', 'gated', or 'min_bottleneck'."
    )


def compute_evidence_confidence(
    sufficiency_score: float,
    signals: ExtractedSignals,
    contributions: list[SignalContribution],
) -> float:
    """
    Compute evidence-derived answerability confidence in [0.0, 1.0].

    Completely independent of any LLM output. Combines overall sufficiency score
    with cross-signal agreement (low variance among active signals) and
    grounding consistency so Phase 10 can evaluate ECE, Brier Score, and
    Risk-Coverage selective prediction curves.
    """
    if signals.passage_count == 0:
        return 0.0

    active_vals = [c.effective_value for c in contributions if c.enabled]
    if len(active_vals) >= 2:
        dispersion = statistics.pstdev(active_vals)
        agreement = _clamp01(1.0 - 2.0 * dispersion)
    else:
        agreement = 0.5

    grounding = _clamp01(0.5 * signals.relevance + 0.5 * signals.coverage)
    confidence = (
        0.70 * sufficiency_score
        + 0.15 * (agreement * sufficiency_score)
        + 0.15 * (grounding * signals.non_contradiction)
    )
    return _clamp01(confidence)
