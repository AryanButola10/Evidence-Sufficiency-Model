"""
api/routers/sufficiency.py

Phase 5 Evidence Sufficiency Model (ESM) endpoint.

Endpoints:
    POST /api/sufficiency/evaluate — Retrieve evidence, score 5 dimensions, and run ESM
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
from api.schemas.request_schemas import SufficiencyEvaluateRequest
from api.schemas.response_schemas import (
    ESMResultResponse,
    EvidenceEvaluateResponse,
    SufficiencyEvaluateResponse,
)
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.retrieval.hybrid_retriever import HybridRetriever

router = APIRouter()


@router.post(
    "/evaluate",
    response_model=SufficiencyEvaluateResponse,
    summary="Evaluate evidence sufficiency and produce ANSWER / RETRIEVE_MORE / ABSTAIN recommendation",
)
async def evaluate_sufficiency(
    request: SufficiencyEvaluateRequest,
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    evaluator: EvidenceEvaluator = Depends(get_evidence_evaluator),
    esm_model: EvidenceSufficiencyModel = Depends(get_esm_model),
) -> SufficiencyEvaluateResponse:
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

        retrieval_result = retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            mode=request.mode,
            use_reranker=request.use_reranker,
        )
        evaluation = evaluator.evaluate(
            query=request.query,
            passages=retrieval_result.passages,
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
        esm_result = active_esm.evaluate_sufficiency(evaluation)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return SufficiencyEvaluateResponse(
        esm=ESMResultResponse(**esm_result.to_dict()),
        evidence=EvidenceEvaluateResponse(**evaluation.to_dict()),
    )
