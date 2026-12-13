"""
src/evidence_sufficiency/__init__.py

Public exports for Phase 5 Evidence Sufficiency Modeling (ESM).
"""
from src.evidence_sufficiency.aggregation import (
    BaseAggregator,
    ExtractedSignals,
    GatedSufficiencyAggregator,
    MinBottleneckAggregator,
    WeightedSumAggregator,
    compute_evidence_confidence,
    extract_signals,
    get_aggregator,
)
from src.evidence_sufficiency.esm_config import (
    AggregationStrategy,
    ESMConfig,
    ESMWeights,
    SignalName,
)
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.evidence_sufficiency.models import (
    ESMAssessment,
    ESMResult,
    RecommendedAction,
    SignalContribution,
)

__all__ = [
    "AggregationStrategy",
    "BaseAggregator",
    "ESMAssessment",
    "ESMConfig",
    "ESMResult",
    "ESMWeights",
    "EvidenceSufficiencyModel",
    "ExtractedSignals",
    "GatedSufficiencyAggregator",
    "MinBottleneckAggregator",
    "RecommendedAction",
    "SignalContribution",
    "SignalName",
    "WeightedSumAggregator",
    "compute_evidence_confidence",
    "extract_signals",
    "get_aggregator",
]
