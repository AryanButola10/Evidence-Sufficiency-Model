"""
src/orchestration/pipeline.py

Phase 6 State-Machine Pipeline linking:
    HybridRetriever (Phase 3)
      -> EvidenceEvaluator (Phase 4)
      -> EvidenceSufficiencyModel (Phase 5)
      -> AdaptiveDecisionEngine & TargetedQueryReformulator (Phase 6)

Delegates step execution to AdaptiveDecisionEngine so there is a single source
of truth for retrieval pooling, redundant-eval skipping, stopping guards, and
decision logging — while preserving LangGraph-compatible StateGraph nodes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from config import get_logger
from src.decision.adaptive_decision import AdaptiveDecisionEngine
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
from src.generation.answer_generator import AnswerGenerator
from src.generation.models import GeneratedAnswer
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode
from src.retrieval.models import RetrievedPassage
from src.verification.claim_verifier import ClaimVerifier
from src.verification.models import VerificationResult
from src.verification.provenance_mapper import ProvenanceMapper

logger = get_logger(__name__)


class PipelineState(TypedDict):
    """Typed state passed between retrieval, evaluation, ESM, and decision nodes."""

    original_query: str
    current_query: str
    mode: RetrievalMode
    use_reranker: bool
    iteration: int
    evidence_pool: list[RetrievedPassage]
    seen_chunk_ids: set[str]
    used_queries: set[str]
    new_passages_count: int
    previous_score: float | None
    evaluation: EvidenceEvaluationResult | None
    esm_result: ESMResult | None
    current_action: RecommendedAction
    stop_reason: str
    decision_trace: list[DecisionStepRecord]


@dataclass
class EndToEndRAGResult:
    """Combined Phases 3-8 output pairing decision, grounded answer, and verification."""

    decision_result: AdaptiveDecisionResult
    answer: GeneratedAnswer
    verification: VerificationResult | None = None

    def to_dict(self) -> dict:
        return {
            **self.decision_result.to_dict(),
            "answer": self.answer.to_dict(),
            "verification": self.verification.to_dict() if self.verification else None,
        }


class AdaptiveRAGPipeline:
    """
    End-to-end adaptive RAG pipeline (Phases 3 -> 4 -> 5 -> 6 -> 7 -> 8).
    """

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        evaluator: EvidenceEvaluator | None = None,
        esm_model: EvidenceSufficiencyModel | None = None,
        decision_config: AdaptiveDecisionConfig | None = None,
        reformulator: TargetedQueryReformulator | None = None,
        answer_generator: AnswerGenerator | None = None,
        provenance_mapper: ProvenanceMapper | None = None,
    ) -> None:
        self.retriever = retriever or HybridRetriever()
        self.evaluator = evaluator or EvidenceEvaluator()
        self.esm_model = esm_model or EvidenceSufficiencyModel()
        self.decision_config = decision_config or AdaptiveDecisionConfig()
        self.reformulator = reformulator or TargetedQueryReformulator()
        self.answer_generator = answer_generator or AnswerGenerator()
        self.provenance_mapper = provenance_mapper or ProvenanceMapper(
            claim_verifier=ClaimVerifier(nli_backend=self.evaluator.nli_backend)
        )
        self.decision_engine = AdaptiveDecisionEngine(
            retriever=self.retriever,
            evaluator=self.evaluator,
            esm_model=self.esm_model,
            config=self.decision_config,
            reformulator=self.reformulator,
        )

    def _retrieve_node(self, state: PipelineState) -> PipelineState:
        iteration = state["iteration"] + 1
        merged, new_added = self.decision_engine.retrieve_step(
            query=state["current_query"],
            iteration=iteration,
            evidence_pool=state["evidence_pool"],
            seen_chunk_ids=state["seen_chunk_ids"],
            used_queries=state["used_queries"],
            mode=state["mode"],
            use_reranker=state["use_reranker"],
        )
        state["iteration"] = iteration
        state["evidence_pool"] = merged
        state["new_passages_count"] = new_added
        return state

    def _evaluate_and_esm_node(self, state: PipelineState) -> PipelineState:
        evaluation, esm_result = self.decision_engine.evaluate_step(
            original_query=state["original_query"],
            evidence_pool=state["evidence_pool"],
            iteration=state["iteration"],
            new_added=state["new_passages_count"],
            previous_evaluation=state["evaluation"],
            previous_esm=state["esm_result"],
        )
        state["evaluation"] = evaluation
        state["esm_result"] = esm_result
        return state

    def _decide_node(self, state: PipelineState) -> PipelineState:
        evaluation = state["evaluation"]
        esm_result = state["esm_result"]
        assert evaluation is not None and esm_result is not None

        action, reason = self.decision_engine.decide_action(
            esm_result=esm_result,
            iteration=state["iteration"],
            new_passages_count=state["new_passages_count"],
            previous_score=state["previous_score"],
        )

        state["decision_trace"].append(
            DecisionStepRecord(
                iteration=state["iteration"],
                query_used=state["current_query"],
                new_passages_count=state["new_passages_count"],
                total_pool_count=len(state["evidence_pool"]),
                esm_score=esm_result.sufficiency_score,
                confidence=esm_result.confidence,
                esm_recommended_action=esm_result.recommended_action,
                decision_taken=action,
                reason=reason,
                uncovered_aspects=list(evaluation.uncovered_aspects),
                has_conflict=esm_result.assessment.has_conflict,
            )
        )
        state["current_action"] = action
        state["stop_reason"] = reason
        state["previous_score"] = esm_result.sufficiency_score
        return state

    def _reformulate_node(self, state: PipelineState) -> PipelineState:
        evaluation = state["evaluation"]
        esm_result = state["esm_result"]
        assert evaluation is not None and esm_result is not None

        state["current_query"] = self.reformulator.reformulate(
            original_query=state["original_query"],
            evaluation=evaluation,
            esm_result=esm_result,
            used_queries=state["used_queries"],
        )
        return state

    def _route_after_decision(self, state: PipelineState) -> str:
        return "reformulate" if state["current_action"] == "RETRIEVE_MORE" else "done"

    def build_langgraph(self) -> Any:
        """
        Compile the pipeline as a LangGraph StateGraph (requires `langgraph` package).
        """
        try:
            from langgraph.graph import END, StateGraph
        except ImportError as exc:
            raise ImportError(
                "langgraph is not installed. Install it with: uv pip install langgraph "
                "or call run(..., use_langgraph=False) to use the built-in state runner."
            ) from exc

        graph = StateGraph(PipelineState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("evaluate_and_esm", self._evaluate_and_esm_node)
        graph.add_node("decide", self._decide_node)
        graph.add_node("reformulate", self._reformulate_node)

        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "evaluate_and_esm")
        graph.add_edge("evaluate_and_esm", "decide")
        graph.add_conditional_edges(
            "decide",
            self._route_after_decision,
            {"reformulate": "reformulate", "done": END},
        )
        graph.add_edge("reformulate", "retrieve")
        return graph.compile()

    def run(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool = True,
        use_langgraph: bool = False,
    ) -> AdaptiveDecisionResult:
        """Execute the adaptive RAG decision workflow and return full trace."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query must be a non-empty string.")

        if not use_langgraph:
            return self.decision_engine.run(
                query=query,
                mode=mode,
                use_reranker=use_reranker,
            )

        initial_state: PipelineState = {
            "original_query": cleaned_query,
            "current_query": cleaned_query,
            "mode": mode,
            "use_reranker": use_reranker,
            "iteration": 0,
            "evidence_pool": [],
            "seen_chunk_ids": set(),
            "used_queries": set(),
            "new_passages_count": 0,
            "previous_score": None,
            "evaluation": None,
            "esm_result": None,
            "current_action": "ABSTAIN",
            "stop_reason": "",
            "decision_trace": [],
        }

        compiled = self.build_langgraph()
        final_state: PipelineState = compiled.invoke(initial_state)

        final_eval = final_state["evaluation"]
        final_esm = final_state["esm_result"]
        assert final_eval is not None and final_esm is not None

        final_decision = "ANSWER" if final_state["current_action"] == "ANSWER" else "ABSTAIN"
        logger.info(
            "Adaptive pipeline completed via LangGraph in {it} iteration(s) -> {dec}",
            it=final_state["iteration"],
            dec=final_decision,
        )
        return AdaptiveDecisionResult(
            original_query=query,
            final_decision=final_decision,  # type: ignore[arg-type]
            stop_reason=final_state["stop_reason"],
            iterations_executed=final_state["iteration"],
            selected_passages=final_state["evidence_pool"],
            final_evaluation=final_eval,
            final_esm=final_esm,
            decision_trace=final_state["decision_trace"],
        )

    def run_with_generation(
        self,
        query: str,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool = True,
        use_langgraph: bool = False,
        verify: bool = True,
    ) -> EndToEndRAGResult:
        """
        Run adaptive decision (Phases 3-6), grounded generation (Phase 7),
        and optional claim-level verification + provenance (Phase 8).
        """
        decision_result = self.run(
            query=query,
            mode=mode,
            use_reranker=use_reranker,
            use_langgraph=use_langgraph,
        )
        answer = self.answer_generator.generate_from_decision(decision_result)
        verification = (
            self.provenance_mapper.verify_answer(answer, decision_result.selected_passages)
            if verify
            else None
        )
        return EndToEndRAGResult(
            decision_result=decision_result,
            answer=answer,
            verification=verification,
        )
