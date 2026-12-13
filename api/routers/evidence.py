"""
api/routers/evidence.py

Phase 4 Evidence Evaluation endpoints.

Endpoints:
    POST /api/evidence/evaluate — Retrieve evidence for a query and evaluate all 5 signals
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_evidence_evaluator,
    get_hybrid_retriever,
)
from api.schemas.request_schemas import EvidenceEvaluateRequest
from api.schemas.response_schemas import EvidenceEvaluateResponse
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.retrieval.hybrid_retriever import HybridRetriever

router = APIRouter()


@router.post(
    "/evaluate",
    response_model=EvidenceEvaluateResponse,
    summary="Retrieve passages and evaluate 5 evidence characteristics",
    description=(
        "Retrieves top-k evidence for the query and computes:\n"
        "1. Semantic relevance\n"
        "2. NLI entailment\n"
        "3. Pairwise & query contradiction\n"
        "4. Heuristic source reliability\n"
        "5. Per-passage and collective query aspect coverage"
    ),
)
async def evaluate_evidence(
    request: EvidenceEvaluateRequest,
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    evaluator: EvidenceEvaluator = Depends(get_evidence_evaluator),
) -> EvidenceEvaluateResponse:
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

    return EvidenceEvaluateResponse(**evaluation.to_dict())
