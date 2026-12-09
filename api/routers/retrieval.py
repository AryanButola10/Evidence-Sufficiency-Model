"""
api/routers/retrieval.py

Phase 3 Hybrid Retrieval endpoints for indexing and inspecting retrieved passages.

Endpoints:
    POST /api/retrieval/index   — Index all uploaded document chunks into BM25 + Qdrant
    POST /api/retrieval/search  — Run hybrid, BM25, or semantic retrieval with optional reranking
    GET  /api/retrieval/stats   — Report store and index chunk counts
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_hybrid_retriever,
)
from api.schemas.request_schemas import RetrievalSearchRequest
from api.schemas.response_schemas import (
    RetrievalIndexResponse,
    RetrievalSearchResponse,
    RetrievalStatsResponse,
)
from config import get_logger
from src.retrieval.hybrid_retriever import HybridRetriever

logger = get_logger(__name__)

router = APIRouter()


@router.post(
    "/index",
    response_model=RetrievalIndexResponse,
    summary="Index uploaded document chunks for retrieval",
    description="Indexes all chunks currently in the document store into BM25 and Qdrant.",
)
async def index_stored_documents(
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalIndexResponse:
    chunks = store.get_all_chunks()
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No document chunks available to index. Upload a PDF first.",
        )

    try:
        counts = retriever.index_chunks(chunks)
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return RetrievalIndexResponse(
        total_store_chunks=len(chunks),
        bm25_added=counts["bm25_added"],
        semantic_added=counts["semantic_added"],
        message=(
            f"Indexed chunks into retrieval backends "
            f"(bm25 +{counts['bm25_added']}, semantic +{counts['semantic_added']})."
        ),
    )


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    summary="Retrieve and rerank evidence passages for a query",
)
async def search_evidence(
    request: RetrievalSearchRequest,
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalSearchResponse:
    chunks = store.get_all_chunks()

    try:
        # Sync any newly uploaded chunks into the requested retrieval backend(s)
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
                detail="No indexed chunks available. Upload and index a document first.",
            )

        result = retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            candidate_k=request.candidate_k,
            mode=request.mode,
            use_reranker=request.use_reranker,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return RetrievalSearchResponse(**result.to_dict())


@router.get(
    "/stats",
    response_model=RetrievalStatsResponse,
    summary="Get document store and retrieval index counts",
)
async def retrieval_stats(
    store: InMemoryDocumentStore = Depends(get_document_store),
    retriever: HybridRetriever = Depends(get_hybrid_retriever),
) -> RetrievalStatsResponse:
    return RetrievalStatsResponse(
        store_documents=store.total_documents,
        store_chunks=store.total_chunks,
        bm25_indexed_chunks=retriever.bm25.total_chunks,
        semantic_indexed_chunks=retriever.semantic.total_chunks,
    )
