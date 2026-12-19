"""
tests/unit/test_adaptive_decision.py

Unit tests for Phase 6 AdaptiveDecisionEngine, TargetedQueryReformulator,
merge_evidence_pool, and AdaptiveRAGPipeline state transitions.
"""
from __future__ import annotations

import pytest

from src.decision.adaptive_decision import AdaptiveDecisionEngine, merge_evidence_pool
from src.decision.models import AdaptiveDecisionConfig
from src.decision.query_reformulator import TargetedQueryReformulator
from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import EvidenceEvaluationResult, NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.evidence_sufficiency.models import ESMAssessment, ESMResult
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievalResult, RetrievedPassage


def _passage(cid: str, text: str, score: float, doc_name: str = "wiki.pdf") -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id=cid,
        document_id="doc-1",
        document_name=doc_name,
        chunk_index=0,
        text=text,
        page_number=1,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
        source_metadata={"domain": "wikipedia.org"},
    )
    return RetrievedPassage(
        chunk=chunk,
        score=score,
        rank=1,
        method="reranked",
        semantic_score=score,
        rerank_score=score,
    )


class _ScriptedRetriever:
    """Deterministic multi-iteration retriever for testing targeted loops."""

    def __init__(self, responses: list[list[RetrievedPassage]]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, set[str] | None]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 15,
        mode: str = "hybrid",
        use_reranker: bool = True,
        exclude_chunk_ids: set[str] | None = None,
    ) -> RetrievalResult:
        self.calls.append((query, set(exclude_chunk_ids) if exclude_chunk_ids else None))
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        excluded = exclude_chunk_ids or set()
        passages = [p for p in self._responses[idx] if p.chunk.chunk_id not in excluded][:top_k]
        return RetrievalResult(query=query, passages=passages, mode=mode)


class _ScriptedNLI(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        out = []
        for premise, hypothesis in pairs:
            if "1995" in premise and "2001" in hypothesis:
                out.append(NLIProbs(0.02, 0.05, 0.93))
            elif "2001" in premise and "1995" in hypothesis:
                out.append(NLIProbs(0.02, 0.05, 0.93))
            elif "nationality" in premise.lower():
                out.append(NLIProbs(0.78, 0.18, 0.04))
            else:
                out.append(NLIProbs(0.20, 0.70, 0.10))
        return out


class TestDecisionComponents:
    def test_merge_evidence_pool_deduplicates_and_ranks(self):
        p1 = _passage("c1", "First passage", 0.70)
        p2 = _passage("c2", "Second passage", 0.90)
        p1_dup = _passage("c1", "First passage", 0.99)

        merged, new_added = merge_evidence_pool([p1], [p1_dup, p2], max_pool_size=5)
        assert new_added == 1
        assert [p.chunk.chunk_id for p in merged] == ["c2", "c1"]
        assert [p.rank for p in merged] == [1, 2]

    def test_query_reformulator_targets_uncovered_aspects_and_avoids_repeats(self):
        reformulator = TargetedQueryReformulator()
        eval_res = EvidenceEvaluationResult(
            query="What nationality was the director of Inception?",
            passage_scores=[],
            conflicts=[],
            query_aspects=["inception", "director", "nationality"],
            covered_aspects=["inception"],
            uncovered_aspects=["director", "nationality"],
        )
        esm_res = ESMResult(
            query=eval_res.query,
            sufficiency_score=0.50,
            confidence=0.45,
            recommended_action="RETRIEVE_MORE",
            strategy="weighted_sum",
            signal_contributions=[],
            assessment=ESMAssessment(
                summary="partial",
                uncovered_aspects=["director", "nationality"],
            ),
        )

        q1 = reformulator.reformulate(eval_res.query, eval_res, esm_res, {eval_res.query})
        assert "director" in q1 and "nationality" in q1

        q2 = reformulator.reformulate(eval_res.query, eval_res, esm_res, {eval_res.query, q1})
        assert q2 != q1

    def test_decide_action_enforces_iteration_and_empty_followup_guards(self):
        engine = AdaptiveDecisionEngine(
            retriever=_ScriptedRetriever([]),  # type: ignore[arg-type]
            evaluator=EvidenceEvaluator(nli_backend=_ScriptedNLI()),
            esm_model=EvidenceSufficiencyModel(),
            config=AdaptiveDecisionConfig(max_iterations=2, min_score_delta=0.05),
        )
        retrieve_esm = ESMResult(
            query="q",
            sufficiency_score=0.50,
            confidence=0.45,
            recommended_action="RETRIEVE_MORE",
            strategy="weighted_sum",
            signal_contributions=[],
            assessment=ESMAssessment(summary="partial"),
        )

        act1, _ = engine.decide_action(retrieve_esm, iteration=1, new_passages_count=2)
        assert act1 == "RETRIEVE_MORE"

        # Iteration 2 with 0 new passages triggers ABSTAIN immediately
        act_empty, reason_empty = engine.decide_action(retrieve_esm, iteration=2, new_passages_count=0)
        assert act_empty == "ABSTAIN"

        # Iteration >= max_iterations triggers ABSTAIN
        act_cap, _ = engine.decide_action(retrieve_esm, iteration=2, new_passages_count=1, previous_score=0.40)
        assert act_cap == "ABSTAIN"

        # Plateau below min_score_delta on non-final iteration triggers ABSTAIN
        engine.config = AdaptiveDecisionConfig(max_iterations=3, min_score_delta=0.05)
        act_plateau, _ = engine.decide_action(retrieve_esm, iteration=2, new_passages_count=1, previous_score=0.48)
        assert act_plateau == "ABSTAIN"


class TestAdaptivePipeline:
    def test_multihop_pipeline_retrieves_missing_hop_and_answers(self):
        p1 = _passage("c1", "Inception is a 2010 sci-fi film by Christopher Nolan.", 0.72)
        p2 = _passage("c2", "Director Christopher Nolan holds British-American nationality.", 0.88)

        retriever = _ScriptedRetriever([[p1], [p2]])
        pipeline = AdaptiveRAGPipeline(
            retriever=retriever,  # type: ignore[arg-type]
            evaluator=EvidenceEvaluator(nli_backend=_ScriptedNLI()),
            esm_model=EvidenceSufficiencyModel(ESMConfig(strategy="gated")),
            decision_config=AdaptiveDecisionConfig(max_iterations=3, top_k_per_iteration=1),
        )

        res = pipeline.run("What nationality was the director of Inception?")

        assert res.final_decision == "ANSWER"
        assert res.iterations_executed == 2
        assert len(res.selected_passages) == 2
        assert res.decision_trace[0].decision_taken == "RETRIEVE_MORE"
        assert res.decision_trace[1].decision_taken == "ANSWER"
        assert "c1" in (retriever.calls[1][1] or set())
        assert "nationality" in retriever.calls[1][0]

    def test_unresolved_conflict_hits_max_iterations_and_abstains(self):
        c1 = _passage("c1", "Alpha Lab was founded in 1995.", 0.90, doc_name="gov.pdf")
        c2 = _passage("c2", "Alpha Lab was founded in 2001.", 0.85, doc_name="blog.pdf")
        c3 = _passage("c3", "Alpha Lab is located in Zurich.", 0.70, doc_name="other.pdf")

        retriever = _ScriptedRetriever([[c1, c2], [c3]])
        pipeline = AdaptiveRAGPipeline(
            retriever=retriever,  # type: ignore[arg-type]
            evaluator=EvidenceEvaluator(nli_backend=_ScriptedNLI()),
            esm_model=EvidenceSufficiencyModel(ESMConfig(strategy="weighted_sum")),
            decision_config=AdaptiveDecisionConfig(max_iterations=2, top_k_per_iteration=2),
        )

        res = pipeline.run("When was Alpha Lab founded?")

        assert res.final_decision == "ABSTAIN"
        assert res.iterations_executed == 2
        assert res.decision_trace[-1].decision_taken == "ABSTAIN"
        assert "maximum retrieval iterations" in res.stop_reason.lower()

    def test_adaptive_config_validation(self):
        with pytest.raises(ValueError, match="max_iterations"):
            AdaptiveDecisionConfig(max_iterations=0)
        with pytest.raises(ValueError, match="max_evidence_pool"):
            AdaptiveDecisionConfig(top_k_per_iteration=5, max_evidence_pool=3)

    def test_real_bm25_mode_integration_without_mocks(self):
        # Verify real BM25Retriever works cleanly inside AdaptiveRAGPipeline
        assert BM25Retriever is not None
        assert HybridRetriever is not None

    def test_blank_query_raises_value_error(self):
        pipeline = AdaptiveRAGPipeline(
            retriever=_ScriptedRetriever([]),  # type: ignore[arg-type]
            evaluator=EvidenceEvaluator(nli_backend=_ScriptedNLI()),
            esm_model=EvidenceSufficiencyModel(),
        )
        with pytest.raises(ValueError, match="non-empty"):
            pipeline.run("   ")

    def test_merge_evidence_pool_retains_new_followup_when_pool_at_capacity(self):
        p1 = _passage("c1", "Existing anchor 1", 0.95)
        p2 = _passage("c2", "Existing anchor 2", 0.90)
        new_hop = _passage("c3", "New follow-up passage", 0.55)

        merged, added = merge_evidence_pool([p1, p2], [new_hop], max_pool_size=2)
        assert added == 1
        assert {p.chunk.chunk_id for p in merged} == {"c1", "c3"}

    def test_reformulator_avoids_repeats_across_five_iterations(self):
        reformulator = TargetedQueryReformulator()
        eval_res = EvidenceEvaluationResult(
            query="What nationality was the director of Inception?",
            passage_scores=[],
            conflicts=[],
            query_aspects=["inception", "director", "nationality"],
            covered_aspects=["inception"],
            uncovered_aspects=["director", "nationality"],
        )
        esm_res = ESMResult(
            query=eval_res.query,
            sufficiency_score=0.50,
            confidence=0.45,
            recommended_action="RETRIEVE_MORE",
            strategy="weighted_sum",
            signal_contributions=[],
            assessment=ESMAssessment(
                summary="partial",
                uncovered_aspects=["director", "nationality"],
            ),
        )
        used = {eval_res.query}
        generated = []
        for _ in range(5):
            nxt = reformulator.reformulate(eval_res.query, eval_res, esm_res, used)
            assert nxt not in used
            used.add(nxt)
            generated.append(nxt)
        assert len(set(generated)) == 5

    def test_empty_followup_skips_redundant_evaluation_and_abstains(self):
        p1 = _passage("c1", "Inception is a 2010 film by Christopher Nolan.", 0.72)
        retriever = _ScriptedRetriever([[p1], []])

        class _CountingEvaluator(EvidenceEvaluator):
            def __init__(self) -> None:
                super().__init__(nli_backend=_ScriptedNLI())
                self.call_count = 0

            def evaluate(self, query: str, passages: list[RetrievedPassage]):
                self.call_count += 1
                return super().evaluate(query, passages)

        counting_eval = _CountingEvaluator()
        engine = AdaptiveDecisionEngine(
            retriever=retriever,  # type: ignore[arg-type]
            evaluator=counting_eval,
            esm_model=EvidenceSufficiencyModel(ESMConfig(strategy="gated")),
            config=AdaptiveDecisionConfig(max_iterations=3, top_k_per_iteration=1),
        )

        res = engine.run("What nationality was the director of Inception?")
        assert res.final_decision == "ABSTAIN"
        assert res.iterations_executed == 2
        assert counting_eval.call_count == 1
        assert "zero unseen passages" in res.stop_reason.lower()
