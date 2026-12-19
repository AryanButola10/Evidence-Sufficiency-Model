"""
src/decision/adaptive_decision.py

Component E / Phase 6: Adaptive Decision Module.

Enforces evidence-driven decision policy (ANSWER / RETRIEVE_MORE / ABSTAIN),
stopping conditions, anti-infinite-loop guards, and full decision-trace logging.
"""
from __future__ import annotations

from config import get_logger
from src.decision.models import (
    AdaptiveDecisionConfig,
    AdaptiveDecisionResult,
    DecisionStepRecord,
)
from src.decision.query_reformulator import TargetedQueryReformulator
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import EvidenceEvaluationResult
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.evidence_sufficiency.models import ESMResult, RecommendedAction
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)


def merge_evidence_pool(
    existing: list[RetrievedPassage],
    incoming: list[RetrievedPassage],
    max_pool_size: int,
) -> tuple[list[RetrievedPassage], int]:
    """
    Merge unseen passages into the cumulative evidence pool without duplicates.

    Preserves newly retrieved unseen passages even if `existing` is already near
    `max_pool_size`, trimming excess older passages from the bottom when needed so
    follow-up retrieval always gets evaluated.

    Returns:
        Tuple of (merged_passages sorted descending by score, new_unique_count).
    """
    existing_ids = {p.chunk.chunk_id for p in existing}
    unseen_incoming: list[RetrievedPassage] = []
    seen_incoming: set[str] = set()
    for p in incoming:
        cid = p.chunk.chunk_id
        if cid not in existing_ids and cid not in seen_incoming:
            unseen_incoming.append(p)
            seen_incoming.add(cid)

    new_added = len(unseen_incoming)

    # Guarantee space for incoming unseen passages (up to max_pool_size)
    kept_incoming = sorted(unseen_incoming, key=lambda p: p.score, reverse=True)[:max_pool_size]
    remaining_slots = max(0, max_pool_size - len(kept_incoming))
    kept_existing = sorted(existing, key=lambda p: p.score, reverse=True)[:remaining_slots]

    merged = sorted(kept_existing + kept_incoming, key=lambda p: p.score, reverse=True)
    result = [
        RetrievedPassage(
            chunk=p.chunk,
            score=p.score,
            rank=idx,
            method=p.method,
            bm25_score=p.bm25_score,
            semantic_score=p.semantic_score,
            rrf_score=p.rrf_score,
            rerank_score=p.rerank_score,
        )
        for idx, p in enumerate(merged, start=1)
    ]
    return result, new_added


class AdaptiveDecisionEngine:
    """
    Controls iterative evidence retrieval and selects ANSWER vs RETRIEVE_MORE vs ABSTAIN.

    Stopping conditions:
        1. ESM recommends ANSWER (sufficient, conflict-free evidence) -> stop & ANSWER
        2. ESM recommends ABSTAIN (insufficient evidence) -> stop & ABSTAIN
        3. Iteration limit reached (`iteration >= max_iterations`) -> stop & ABSTAIN
        4. Targeted follow-up returns 0 new unseen passages -> stop & ABSTAIN
        5. Score gain below `min_score_delta` on follow-up -> stop & ABSTAIN
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        evaluator: EvidenceEvaluator,
        esm_model: EvidenceSufficiencyModel,
        config: AdaptiveDecisionConfig | None = None,
        reformulator: TargetedQueryReformulator | None = None,
    ) -> None:
        self.retriever = retriever
        self.evaluator = evaluator
        self.esm_model = esm_model
        self.config = config or AdaptiveDecisionConfig()
        self.reformulator = reformulator or TargetedQueryReformulator()

    def retrieve_step(
        self,
        query: str,
        iteration: int,
        evidence_pool: list[RetrievedPassage],
        seen_chunk_ids: set[str],
        used_queries: set[str],
        mode: RetrievalMode,
        use_reranker: bool,
    ) -> tuple[list[RetrievedPassage], int]:
        """Execute one retrieval pass and merge unseen chunks into `evidence_pool`."""
        used_queries.add(query)
        retrieval_res = self.retriever.retrieve(
            query=query,
            top_k=self.config.top_k_per_iteration,
            candidate_k=self.config.candidate_k,
            mode=mode,
            use_reranker=use_reranker,
            exclude_chunk_ids=seen_chunk_ids if iteration > 1 else None,
        )
        for p in retrieval_res.passages:
            seen_chunk_ids.add(p.chunk.chunk_id)

        return merge_evidence_pool(
            existing=evidence_pool,
            incoming=retrieval_res.passages,
            max_pool_size=self.config.max_evidence_pool,
        )

    def evaluate_step(
        self,
        original_query: str,
        evidence_pool: list[RetrievedPassage],
        iteration: int,
        new_added: int,
        previous_evaluation: EvidenceEvaluationResult | None,
        previous_esm: ESMResult | None,
    ) -> tuple[EvidenceEvaluationResult, ESMResult]:
        """
        Evaluate the evidence pool and score sufficiency.
        Skips redundant Phase 4/5 re-evaluation on follow-up iterations that added 0
        unseen passages when `stop_on_no_new_evidence` is active.
        """
        if (
            iteration >= 2
            and new_added == 0
            and self.config.stop_on_no_new_evidence
            and previous_evaluation is not None
            and previous_esm is not None
        ):
            return previous_evaluation, previous_esm

        evaluation = self.evaluator.evaluate(query=original_query, passages=evidence_pool)
        esm_result = self.esm_model.evaluate_sufficiency(evaluation)
        return evaluation, esm_result

    def decide_action(
        self,
        esm_result: ESMResult,
        iteration: int,
        new_passages_count: int,
        previous_score: float | None = None,
    ) -> tuple[RecommendedAction, str]:
        """Pure single-step policy evaluating ESM recommendation against stopping guards."""
        if esm_result.recommended_action == "ANSWER":
            return (
                "ANSWER",
                f"Evidence sufficiency ({esm_result.sufficiency_score:.3f}) met acceptance threshold "
                f"with no blocking conflicts.",
            )

        if esm_result.recommended_action == "ABSTAIN":
            return ("ABSTAIN", esm_result.assessment.summary)

        # ESM recommended RETRIEVE_MORE — check stopping guards
        if iteration >= 2 and self.config.stop_on_no_new_evidence and new_passages_count == 0:
            return (
                "ABSTAIN",
                "Targeted retrieval returned zero unseen passages; stopping to avoid futile retrieval.",
            )

        if iteration >= self.config.max_iterations:
            return (
                "ABSTAIN",
                f"Reached maximum retrieval iterations ({self.config.max_iterations}) "
                f"without establishing sufficient evidence (final score={esm_result.sufficiency_score:.3f}).",
            )

        if iteration >= 2 and self.config.min_score_delta > 0.0 and previous_score is not None:
            delta = esm_result.sufficiency_score - previous_score
            if delta < self.config.min_score_delta:
                return (
                    "ABSTAIN",
                    f"Sufficiency gain ({delta:.3f}) below min_score_delta ({self.config.min_score_delta:.3f}); abstaining.",
                )

        return (
            "RETRIEVE_MORE",
            f"Evidence partial/conflicting (score={esm_result.sufficiency_score:.3f}, "
            f"uncovered={esm_result.assessment.uncovered_aspects}, "
            f"conflict={esm_result.assessment.has_conflict}); initiating iteration {iteration + 1}.",
        )

    def run(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool = True,
    ) -> AdaptiveDecisionResult:
        """Execute the adaptive retrieve -> evaluate -> ESM -> decide loop."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        evidence_pool: list[RetrievedPassage] = []
        seen_chunk_ids: set[str] = set()
        used_queries: set[str] = set()
        decision_trace: list[DecisionStepRecord] = []

        current_query = cleaned_query
        previous_score: float | None = None
        final_eval: EvidenceEvaluationResult | None = None
        final_esm: ESMResult | None = None
        final_decision: str = "ABSTAIN"
        stop_reason = "No retrieval executed."

        for iteration in range(1, self.config.max_iterations + 1):
            evidence_pool, new_added = self.retrieve_step(
                query=current_query,
                iteration=iteration,
                evidence_pool=evidence_pool,
                seen_chunk_ids=seen_chunk_ids,
                used_queries=used_queries,
                mode=mode,
                use_reranker=use_reranker,
            )

            evaluation, esm_result = self.evaluate_step(
                original_query=cleaned_query,
                evidence_pool=evidence_pool,
                iteration=iteration,
                new_added=new_added,
                previous_evaluation=final_eval,
                previous_esm=final_esm,
            )

            action, reason = self.decide_action(
                esm_result=esm_result,
                iteration=iteration,
                new_passages_count=new_added,
                previous_score=previous_score,
            )

            record = DecisionStepRecord(
                iteration=iteration,
                query_used=current_query,
                new_passages_count=new_added,
                total_pool_count=len(evidence_pool),
                esm_score=esm_result.sufficiency_score,
                confidence=esm_result.confidence,
                esm_recommended_action=esm_result.recommended_action,
                decision_taken=action,
                reason=reason,
                uncovered_aspects=list(evaluation.uncovered_aspects),
                has_conflict=esm_result.assessment.has_conflict,
            )
            decision_trace.append(record)

            logger.info(
                "Adaptive step {it}/{max_it} — query='{q}', new={n}, pool={pool}, "
                "esm={sc:.3f}, decision={dec}",
                it=iteration,
                max_it=self.config.max_iterations,
                q=current_query[:50],
                n=new_added,
                pool=len(evidence_pool),
                sc=esm_result.sufficiency_score,
                dec=action,
            )

            final_eval = evaluation
            final_esm = esm_result
            previous_score = esm_result.sufficiency_score

            if action == "ANSWER":
                final_decision = "ANSWER"
                stop_reason = reason
                break

            if action == "ABSTAIN":
                final_decision = "ABSTAIN"
                stop_reason = reason
                break

            current_query = self.reformulator.reformulate(
                original_query=cleaned_query,
                evaluation=evaluation,
                esm_result=esm_result,
                used_queries=used_queries,
            )

        assert final_eval is not None and final_esm is not None

        return AdaptiveDecisionResult(
            original_query=query,
            final_decision=final_decision,  # type: ignore[arg-type]
            stop_reason=stop_reason,
            iterations_executed=len(decision_trace),
            selected_passages=evidence_pool,
            final_evaluation=final_eval,
            final_esm=final_esm,
            decision_trace=decision_trace,
        )
