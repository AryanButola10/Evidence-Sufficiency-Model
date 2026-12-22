"""
api/routers/query.py

Phase 7 End-to-End Query Endpoint:
    Hybrid Retrieval (Phase 3)
      -> Evidence Evaluation (Phase 4)
      -> Evidence Sufficiency Model (Phase 5)
      -> Adaptive Decision Loop (Phase 6)
      -> Grounded Answer Generation or Abstention (Phase 7)
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import (
    InMemoryDocumentStore,
    get_answer_generator,
    get_document_store,
    get_esm_model,
    get_evidence_evaluator,
    get_hybrid_retriever,
    get_provenance_mapper,
)
from api.routers._shared import resolve_esm_override, sync_retriever_with_store
from api.schemas.request_schemas import QueryRequest
from api.schemas.response_schemas import QueryResponse
from src.decision.models import AdaptiveDecisionConfig
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.generation.answer_generator import AnswerGenerator
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.verification.provenance_mapper import ProvenanceMapper

router = APIRouter()


@router.post(
    "",
    response_model=QueryResponse,
    summary="Ask a question through the complete reliability-oriented RAG pipeline",
    description=(
        "Runs Hybrid Retrieval -> 5-Signal Evidence Evaluation -> ESM -> "
        "Adaptive Decision Loop -> Grounded Answer Generation (with inline citations) "
        "or safe Abstention."
    ),
)
async def query_rag(
    request: QueryRequest,
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    evaluator: EvidenceEvaluator = Depends(get_evidence_evaluator),
    esm_model: EvidenceSufficiencyModel = Depends(get_esm_model),
    answer_generator: AnswerGenerator = Depends(get_answer_generator),
    provenance_mapper: ProvenanceMapper = Depends(get_provenance_mapper),
) -> QueryResponse:
    sync_retriever_with_store(store=store, retriever=retriever, mode=request.mode)
    active_esm = resolve_esm_override(
        base_esm=esm_model,
        strategy=request.strategy,
        disabled_signals=request.disabled_signals,
    )

    active_generator = answer_generator
    if request.use_eval_model and not answer_generator.has_custom_llm:
        active_generator = AnswerGenerator(
            prompt_builder=answer_generator.prompt_builder,
            temperature=answer_generator.temperature,
            max_tokens=answer_generator.max_tokens,
            use_eval_model=True,
        )

    try:
        decision_cfg = AdaptiveDecisionConfig(
            max_iterations=(
                request.max_iterations
                if request.max_iterations is not None
                else AdaptiveDecisionConfig().max_iterations
            ),
            top_k_per_iteration=request.top_k,
            candidate_k=request.candidate_k,
            max_evidence_pool=max(request.top_k * 2, 10),
        )
        pipeline = AdaptiveRAGPipeline(
            retriever=retriever,
            evaluator=evaluator,
            esm_model=active_esm,
            decision_config=decision_cfg,
            answer_generator=active_generator,
            provenance_mapper=provenance_mapper,
        )
        result = pipeline.run_with_generation(
            query=request.query,
            mode=request.mode,
            use_reranker=request.use_reranker,
            verify=request.verify_claims,
        )
    except (ImportError, ConnectionError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return QueryResponse(**result.to_dict())
