"""
src/evidence_evaluation/evidence_evaluator.py

Orchestrates all five evidence evaluation dimensions independently of the LLM
and FastAPI routes:
    1. Relevance (RelevanceScorer)
    2. Entailment (EntailmentScorer)
    3. Contradiction (ContradictionDetector)
    4. Source Reliability (SourceReliabilityScorer)
    5. Evidence Coverage (CoverageEstimator)

Produces an EvidenceEvaluationResult containing both passage-level and set-level
evidence statistics for Phase 5 (Evidence Sufficiency Model).
"""
from __future__ import annotations

from config import get_logger
from src.evidence_evaluation.contradiction_detector import ContradictionDetector
from src.evidence_evaluation.coverage_estimator import CoverageEstimator
from src.evidence_evaluation.entailment_scorer import EntailmentScorer
from src.evidence_evaluation.models import (
    EvidenceEvaluationResult,
    PassageEvidenceScore,
)
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.evidence_evaluation.relevance_scorer import RelevanceScorer
from src.evidence_evaluation.source_reliability import SourceReliabilityScorer
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)


class EvidenceEvaluator:
    """
    Unified 5-dimension evidence evaluation module.

    Shares one NLI backend across EntailmentScorer and ContradictionDetector
    unless separate instances are explicitly provided, minimizing memory usage on
    16 GB Apple Silicon hardware.
    """

    def __init__(
        self,
        nli_backend: BaseNLIBackend | None = None,
        relevance_scorer: RelevanceScorer | None = None,
        entailment_scorer: EntailmentScorer | None = None,
        contradiction_detector: ContradictionDetector | None = None,
        source_reliability_scorer: SourceReliabilityScorer | None = None,
        coverage_estimator: CoverageEstimator | None = None,
    ) -> None:
        shared_nli = nli_backend or DeBERTaNLIBackend()
        self.nli_backend = shared_nli
        self.relevance_scorer = relevance_scorer or RelevanceScorer()
        self.entailment_scorer = entailment_scorer or EntailmentScorer(nli_backend=shared_nli)
        self.contradiction_detector = contradiction_detector or ContradictionDetector(
            nli_backend=shared_nli
        )
        self.source_reliability_scorer = source_reliability_scorer or SourceReliabilityScorer()
        self.coverage_estimator = coverage_estimator or CoverageEstimator()

    def evaluate(
        self,
        query: str,
        passages: list[RetrievedPassage],
    ) -> EvidenceEvaluationResult:
        """
        Evaluate retrieved passages across all five evidence characteristics.
        """
        if not passages:
            coverage = self.coverage_estimator.evaluate(query, [])
            return EvidenceEvaluationResult(
                query=query,
                passage_scores=[],
                conflicts=[],
                query_aspects=coverage.query_aspects,
                covered_aspects=[],
                uncovered_aspects=coverage.uncovered_aspects,
            )

        relevance_scores = self.relevance_scorer.score_passages(query, passages)
        nli_probs = self.entailment_scorer.score_passages(query, passages)
        collective_entailment = (
            self.entailment_scorer.score_collective(query, passages).entailment
            if len(passages) >= 2
            else 0.0
        )
        contradiction_scores, conflicts = self.contradiction_detector.detect(
            query=query,
            passages=passages,
            query_nli_probs=nli_probs,
            relevance_scores=relevance_scores,
        )
        reliability_results = [
            self.source_reliability_scorer.score_chunk(p.chunk) for p in passages
        ]
        coverage = self.coverage_estimator.evaluate(query, passages)

        passage_scores: list[PassageEvidenceScore] = []
        for idx, passage in enumerate(passages):
            rel_assessment = reliability_results[idx]
            passage_scores.append(
                PassageEvidenceScore(
                    chunk_id=passage.chunk.chunk_id,
                    document_id=passage.chunk.document_id,
                    document_name=passage.chunk.document_name,
                    page_number=passage.chunk.page_number,
                    relevance=relevance_scores[idx],
                    entailment=nli_probs[idx].entailment,
                    contradiction=contradiction_scores[idx],
                    source_reliability=rel_assessment.score,
                    coverage=coverage.per_passage_coverage[idx],
                    nli_neutral=nli_probs[idx].neutral,
                    reliability_tier=rel_assessment.tier,
                    reliability_reason=rel_assessment.reason,
                    matched_aspects=coverage.per_passage_matched[idx],
                )
            )

        n = len(passage_scores)
        individual_max_ent = max(p.entailment for p in passage_scores)
        result = EvidenceEvaluationResult(
            query=query,
            passage_scores=passage_scores,
            conflicts=conflicts,
            query_aspects=coverage.query_aspects,
            covered_aspects=coverage.covered_aspects,
            uncovered_aspects=coverage.uncovered_aspects,
            max_relevance=max(p.relevance for p in passage_scores),
            mean_relevance=sum(p.relevance for p in passage_scores) / n,
            max_entailment=max(individual_max_ent, collective_entailment),
            mean_entailment=sum(p.entailment for p in passage_scores) / n,
            max_contradiction=max(p.contradiction for p in passage_scores),
            mean_contradiction=sum(p.contradiction for p in passage_scores) / n,
            mean_source_reliability=sum(p.source_reliability for p in passage_scores) / n,
            collective_coverage=coverage.collective_coverage,
        )

        logger.info(
            "Evidence evaluated ({n} passages) — max_rel={rel:.3f}, max_ent={ent:.3f}, "
            "max_con={con:.3f}, rel_trust={trust:.3f}, cov={cov:.3f}",
            n=n,
            rel=result.max_relevance,
            ent=result.max_entailment,
            con=result.max_contradiction,
            trust=result.mean_source_reliability,
            cov=result.collective_coverage,
        )
        return result
