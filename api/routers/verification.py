"""
api/routers/verification.py

Phase 8 Claim-Level Verification & Provenance endpoint:
    POST /api/verification/verify — Verify an answer against supplied or retrieved passages
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_hybrid_retriever,
    get_provenance_mapper,
)
from api.routers._shared import sync_retriever_with_store
from api.schemas.request_schemas import VerifyClaimsRequest
from api.schemas.response_schemas import VerificationResultResponse
from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedPassage
from src.verification.provenance_mapper import ProvenanceMapper

router = APIRouter()


@router.post(
    "/verify",
    response_model=VerificationResultResponse,
    summary="Verify answer claims and map source provenance",
    description=(
        "Extracts atomic factual claims from `answer_text`, verifies each claim via "
        "DeBERTa-v3 NLI against either explicitly supplied `passages` or top-k "
        "retrieved passages, and audits inline citation accuracy."
    ),
)
async def verify_claims(
    request: VerifyClaimsRequest,
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
    provenance_mapper: ProvenanceMapper = Depends(get_provenance_mapper),
) -> VerificationResultResponse:
    if request.passages is not None:
        passages = []
        for idx, p in enumerate(request.passages):
            chunk = DocumentChunk.create(
                document_id=p.document_id,
                document_name=p.document_name,
                text=p.text,
                chunk_index=idx,
                page_number=p.page_number,
            )
            if p.chunk_id:
                chunk.chunk_id = p.chunk_id
            passages.append(
                RetrievedPassage(
                    chunk=chunk,
                    score=1.0,
                    rank=idx + 1,
                    method="reranked",
                )
            )
    else:
        sync_retriever_with_store(store=store, retriever=retriever, mode=request.mode)
        try:
            retrieval_result = retriever.retrieve(
                query=request.query,
                top_k=request.top_k,
                candidate_k=request.candidate_k,
                mode=request.mode,
                use_reranker=request.use_reranker,
            )
            passages = retrieval_result.passages
        except ImportError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    try:
        result = provenance_mapper.verify_text(
            query=request.query,
            answer_text=request.answer_text,
            passages=passages,
            abstained=request.abstained,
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

    return VerificationResultResponse(**result.to_dict())
