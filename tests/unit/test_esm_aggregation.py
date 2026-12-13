"""
tests/unit/test_esm_aggregation.py

Unit tests for Phase 5 ESM configuration, signal extraction, aggregators,
and evidence-derived confidence scoring.
"""
from __future__ import annotations

import pytest

from src.evidence_evaluation.models import EvidenceEvaluationResult, PassageEvidenceScore
from src.evidence_sufficiency.aggregation import (
    GatedSufficiencyAggregator,
    MinBottleneckAggregator,
    WeightedSumAggregator,
    compute_evidence_confidence,
    extract_signals,
    get_aggregator,
)
from src.evidence_sufficiency.esm_config import ESMConfig, ESMWeights


def _eval(
    rel: float = 0.8,
    ent: float = 0.5,
    con: float = 0.1,
    trust: float = 0.8,
    cov: float = 0.75,
) -> EvidenceEvaluationResult:
    p = PassageEvidenceScore(
        chunk_id="c1",
        document_id="d1",
        document_name="doc.pdf",
        page_number=1,
        relevance=rel,
        entailment=ent,
        contradiction=con,
        source_reliability=trust,
        coverage=cov,
    )
    return EvidenceEvaluationResult(
        query="test query",
        passage_scores=[p],
        conflicts=[],
        query_aspects=["test", "query"],
        covered_aspects=["test"],
        uncovered_aspects=["query"],
        max_relevance=rel,
        mean_relevance=rel,
        max_entailment=ent,
        mean_entailment=ent,
        max_contradiction=con,
        mean_contradiction=con,
        mean_source_reliability=trust,
        collective_coverage=cov,
    )


class TestESMConfig:
    def test_weights_validation_and_ablation_renormalization(self):
        weights = ESMWeights()
        full = weights.normalized()
        assert sum(full.values()) == pytest.approx(1.0)

        ablated = weights.normalized(disabled_signals=frozenset({"entailment"}))
        assert ablated["entailment"] == 0.0
        assert sum(ablated.values()) == pytest.approx(1.0)

        with pytest.raises(ValueError, match="non-negative"):
            ESMWeights(relevance=-0.1)

        with pytest.raises(ValueError, match="positive"):
            ESMWeights(0.0, 0.0, 0.0, 0.0, 0.0)

    def test_threshold_validation(self):
        with pytest.raises(ValueError, match="lower_threshold"):
            ESMConfig(lower_threshold=0.7, upper_threshold=0.5)


class TestAggregators:
    def test_weighted_sum_exact_calculation(self):
        cfg = ESMConfig(strategy="weighted_sum")
        signals = extract_signals(_eval(rel=0.80, ent=0.40, con=0.10, trust=0.80, cov=0.60))
        score, contribs = WeightedSumAggregator().aggregate(signals, cfg)

        expected = 0.25 * 0.80 + 0.15 * 0.40 + 0.20 * 0.90 + 0.15 * 0.80 + 0.25 * 0.60
        assert score == pytest.approx(expected)
        assert len(contribs) == 5

    def test_gated_aggregator_suppresses_irrelevant_trusted_documents(self):
        cfg_linear = ESMConfig(strategy="weighted_sum")
        cfg_gated = ESMConfig(strategy="gated")
        irrelevant_trusted = extract_signals(_eval(rel=0.05, ent=0.0, con=0.0, trust=0.90, cov=0.0))

        linear_score, _ = WeightedSumAggregator().aggregate(irrelevant_trusted, cfg_linear)
        gated_score, _ = GatedSufficiencyAggregator().aggregate(irrelevant_trusted, cfg_gated)

        assert linear_score > 0.30
        assert gated_score < 0.05

    def test_min_bottleneck_penalizes_single_weak_dimension(self):
        cfg = ESMConfig(strategy="min_bottleneck")
        missing_cov = extract_signals(_eval(rel=0.90, ent=0.80, con=0.0, trust=0.90, cov=0.0))
        score, _ = MinBottleneckAggregator().aggregate(missing_cov, cfg)
        assert score < 0.40

    def test_confidence_increases_with_stronger_consistent_evidence(self):
        cfg = ESMConfig(strategy="gated")
        weak_sig = extract_signals(_eval(rel=0.1, ent=0.0, con=0.8, trust=0.3, cov=0.1))
        strong_sig = extract_signals(_eval(rel=0.9, ent=0.8, con=0.0, trust=0.9, cov=1.0))

        weak_score, weak_c = get_aggregator("gated").aggregate(weak_sig, cfg)
        strong_score, strong_c = get_aggregator("gated").aggregate(strong_sig, cfg)

        assert compute_evidence_confidence(strong_score, strong_sig, strong_c) > (
            compute_evidence_confidence(weak_score, weak_sig, weak_c)
        )

    def test_non_finite_inputs_clamp_safely_to_zero(self):
        signals = extract_signals(
            _eval(rel=float("nan"), ent=float("inf"), con=float("-inf"), trust=0.5, cov=0.5)
        )
        assert signals.relevance == 0.0
        assert signals.entailment == 0.0
        assert signals.contradiction == 0.0
        assert signals.non_contradiction == 1.0
