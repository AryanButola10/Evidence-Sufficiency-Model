"""
src/evidence_sufficiency/esm_model.py

Evidence Sufficiency Model (ESM) — Central Research Contribution (Phase 5).

Jointly evaluates the five evidence characteristics from Phase 4 and produces:
    - sufficiency_score (float in [0, 1])
    - confidence (evidence-derived, LLM-independent, in [0, 1])
    - recommended_action ('ANSWER' | 'RETRIEVE_MORE' | 'ABSTAIN')
    - interpretable signal contributions & diagnostic ESMAssessment
"""
from __future__ import annotations

from config import get_logger
from src.evidence_evaluation.models import EvidenceEvaluationResult
from src.evidence_sufficiency.aggregation import (
    compute_evidence_confidence,
    extract_signals,
    get_aggregator,
)
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.models import (
    ESMAssessment,
    ESMResult,
    RecommendedAction,
)

logger = get_logger(__name__)


class EvidenceSufficiencyModel:
    """
    Interpretable, ablatable Evidence Sufficiency Model.

    Strictly decoupled from LLM generation and LLM self-reported probabilities.
    """

    def __init__(self, config: ESMConfig | None = None) -> None:
        self.config = config or ESMConfig()
        self.aggregator = get_aggregator(self.config.strategy)
        logger.debug(
            "EvidenceSufficiencyModel initialized — strategy={s}, thresholds=[{lo}, {hi}], ablated={ab}",
            s=self.config.strategy,
            lo=self.config.lower_threshold,
            hi=self.config.upper_threshold,
            ab=sorted(self.config.disabled_signals),
        )

    def evaluate_sufficiency(self, evaluation: EvidenceEvaluationResult) -> ESMResult:
        """
        Compute evidence sufficiency score, confidence, assessment, and decision
        recommendation from a Phase 4 EvidenceEvaluationResult.
        """
        signals = extract_signals(evaluation)
        score, contributions = self.aggregator.aggregate(signals, self.config)
        confidence = compute_evidence_confidence(score, signals, contributions)

        contradiction_active = "contradiction" not in self.config.disabled_signals
        has_conflict = contradiction_active and (
            signals.contradiction >= self.config.conflict_block_threshold
            or signals.conflict_count > 0
        )

        # Threshold recommendation
        conflict_override = False
        if signals.passage_count == 0 or score < self.config.lower_threshold:
            action: RecommendedAction = "ABSTAIN"
        elif score >= self.config.upper_threshold:
            if has_conflict:
                action = "RETRIEVE_MORE"
                conflict_override = True
            else:
                action = "ANSWER"
        else:
            action = "RETRIEVE_MORE"

        assessment = self._build_assessment(
            evaluation=evaluation,
            signals=signals,
            score=score,
            action=action,
            has_conflict=has_conflict,
            conflict_override=conflict_override,
        )

        result = ESMResult(
            query=evaluation.query,
            sufficiency_score=score,
            confidence=confidence,
            recommended_action=action,
            strategy=self.config.strategy,
            signal_contributions=contributions,
            assessment=assessment,
            disabled_signals=sorted(self.config.disabled_signals),
        )

        logger.info(
            "ESM evaluated query — strategy={s}, score={sc:.3f}, conf={cf:.3f}, action={act}",
            s=self.config.strategy,
            sc=score,
            cf=confidence,
            act=action,
        )
        return result

    def _build_assessment(
        self,
        evaluation: EvidenceEvaluationResult,
        signals,
        score: float,
        action: RecommendedAction,
        has_conflict: bool,
        conflict_override: bool,
    ) -> ESMAssessment:
        if signals.passage_count == 0:
            return ESMAssessment(
                summary="No passages were retrieved; abstaining due to absence of evidence.",
                weaknesses=["No retrieved evidence passages"],
                has_conflict=False,
                conflict_override_applied=False,
                uncovered_aspects=list(evaluation.uncovered_aspects),
            )

        strengths: list[str] = []
        weaknesses: list[str] = []

        if signals.relevance >= 0.70:
            strengths.append(f"High semantic/rerank relevance ({signals.relevance:.2f})")
        elif signals.relevance < 0.45:
            weaknesses.append(f"Low passage relevance ({signals.relevance:.2f})")

        if signals.entailment >= 0.60:
            strengths.append(f"Strong NLI support ({signals.entailment:.2f})")
        elif signals.entailment < 0.25:
            weaknesses.append(f"Weak direct NLI entailment ({signals.entailment:.2f})")

        if has_conflict:
            weaknesses.append(
                f"Evidence conflict detected (contradiction={signals.contradiction:.2f}, "
                f"pairs={signals.conflict_count})"
            )
        else:
            strengths.append("No inter-passage contradiction detected")

        if signals.source_reliability >= 0.75:
            strengths.append(f"High average source reliability ({signals.source_reliability:.2f})")
        elif signals.source_reliability < 0.45:
            weaknesses.append(f"Low source reliability ({signals.source_reliability:.2f})")

        if signals.coverage >= 0.75:
            strengths.append(f"Strong query aspect coverage ({signals.coverage:.2f})")
        elif evaluation.uncovered_aspects:
            weaknesses.append(
                f"Incomplete aspect coverage ({signals.coverage:.2f}); "
                f"missing={evaluation.uncovered_aspects}"
            )

        if conflict_override:
            summary = (
                f"Sufficiency score ({score:.3f}) met upper threshold ({self.config.upper_threshold:.2f}), "
                f"but inter-passage conflict blocked ANSWER -> {action}."
            )
        elif action == "ANSWER":
            summary = (
                f"Evidence is sufficient (score={score:.3f} >= {self.config.upper_threshold:.2f}) "
                f"with no blocking conflicts -> ANSWER."
            )
        elif action == "RETRIEVE_MORE":
            summary = (
                f"Evidence is partial/uncertain (score={score:.3f} in "
                f"[{self.config.lower_threshold:.2f}, {self.config.upper_threshold:.2f})) -> RETRIEVE_MORE."
            )
        else:
            summary = (
                f"Evidence is insufficient (score={score:.3f} < {self.config.lower_threshold:.2f}) -> ABSTAIN."
            )

        return ESMAssessment(
            summary=summary,
            strengths=strengths,
            weaknesses=weaknesses,
            has_conflict=has_conflict,
            conflict_override_applied=conflict_override,
            uncovered_aspects=list(evaluation.uncovered_aspects),
        )
