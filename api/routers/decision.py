"""
api/routers/decision.py

Phase 6 Adaptive Decision & Targeted Retrieval endpoint.

Endpoints:
    POST /api/decision/run — Execute iterative retrieve -> evaluate -> ESM -> decide loop
"""
from __future__ import annotations

from dataclasses import replace

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_esm_model,
    get_evidence_evaluator,
    get_hybrid_retriever,
)
from api.schemas.request_schemas import AdaptiveDecisionRequest
from api.schemas.response_schemas import AdaptiveDecisionResponse
from src.decision.models import AdaptiveDecisionConfig
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever

router = APIRouter()


@router.post(
    "/run",
    response_model=AdaptiveDecisionResponse,
    summary="Run adaptive retrieval, ESM evaluation, and ANSWER / ABSTAIN decision loop",
)
async def run_adaptive_decision(
    request: AdaptiveDecisionRequest,
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    evaluator: EvidenceEvaluator = Depends(get_evidence_evaluator),
    esm_model: EvidenceSufficiencyModel = Depends(get_esm_model),
) -> AdaptiveDecisionResponse:
    chunks = store.get_all_chunks()

    try:
        if chunks:
            if request.mode == "bm25":
                retriever.bm25.index_chunks(chunks)
            elif request.mode == "semantic":
                retriever.semantic.index_chunks(chunks)
            else:
                retriever.index_chunks(chunks)

        if retriever.total_indexed_chunks == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No indexed chunks available. Upload a document first.",
            )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    active_esm = esm_model
    if request.strategy is not None or request.disabled_signals is not None:
        new_disabled = (
            frozenset(request.disabled_signals)
            if request.disabled_signals is not None
            else esm_model.config.disabled_signals
        )
        try:
            override_cfg = replace(
                esm_model.config,
                strategy=request.strategy or esm_model.config.strategy,
                disabled_signals=new_disabled,
            )
            active_esm = EvidenceSufficiencyModel(config=override_cfg)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

    try:
        decision_cfg = AdaptiveDecisionConfig(
            max_iterations=(
                request.max_iterations
                if request.max_iterations is not None
                else AdaptiveDecisionConfig().max_iterations
            ),
            top_k_per_iteration=request.top_k_per_iteration,
            candidate_k=request.candidate_k,
            max_evidence_pool=max(request.top_k_per_iteration * 2, 10),
        )
        pipeline = AdaptiveRAGPipeline(
            retriever=retriever,
            evaluator=evaluator,
            esm_model=active_esm,
            decision_config=decision_cfg,
        )
        result = pipeline.run(
            query=request.query,
            mode=request.mode,
            use_reranker=request.use_reranker,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return AdaptiveDecisionResponse(**result.to_dict())
