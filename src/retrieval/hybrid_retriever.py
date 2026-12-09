"""
src/retrieval/hybrid_retriever.py

Unified hybrid retrieval pipeline combining:
    1. BM25 lexical retrieval
    2. BGE-M3 semantic retrieval via Qdrant
    3. Reciprocal Rank Fusion (RRF) + duplicate removal
    4. Cross-encoder reranking (BGE Reranker)

Supports mode selection ('hybrid', 'bm25', 'semantic') and optional reranking
so Phase 10 baselines (Baseline 1: BM25-only RAG, Baseline 2: Hybrid + Rerank)
and the proposed ESM-RAG share the exact same retrieval interface.
"""
from __future__ import annotations

from typing import Literal

from config import get_logger
from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.models import RetrievalResult
from src.retrieval.reranker import BaseReranker, BGEReranker
from src.retrieval.semantic_retriever import SemanticRetriever

logger = get_logger(__name__)

RetrievalMode = Literal["hybrid", "bm25", "semantic"]


class HybridRetriever:
    """
    Orchestrates indexing and multi-stage retrieval over DocumentChunks.
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever | None = None,
        semantic_retriever: SemanticRetriever | None = None,
        reranker: BaseReranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        semantic_weight: float = 1.0,
    ) -> None:
        self.bm25 = bm25_retriever or BM25Retriever()
        self.semantic = semantic_retriever or SemanticRetriever()
        self.reranker: BaseReranker = reranker or BGEReranker()
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight

    @property
    def total_indexed_chunks(self) -> int:
        return max(self.bm25.total_chunks, self.semantic.total_chunks)

    def clear(self) -> None:
        """Clear both BM25 and Qdrant indices."""
        self.bm25.clear()
        self.semantic.clear()

    def index_chunks(self, chunks: list[DocumentChunk]) -> dict[str, int]:
        """
        Index chunks into both BM25 and Qdrant semantic stores.

        Returns:
            Dict with counts newly indexed in each backend.
        """
        if not chunks:
            return {"bm25_added": 0, "semantic_added": 0}

        bm25_added = self.bm25.index_chunks(chunks)
        semantic_added = self.semantic.index_chunks(chunks)
        logger.info(
            "HybridRetriever indexed chunks — bm25_added={b}, semantic_added={s}",
            b=bm25_added,
            s=semantic_added,
        )
        return {"bm25_added": bm25_added, "semantic_added": semantic_added}

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 20,
        mode: RetrievalMode = "hybrid",
        use_reranker: bool = True,
        exclude_chunk_ids: set[str] | None = None,
    ) -> RetrievalResult:
        """
        Execute retrieval according to the requested mode.

        Args:
            query:             Natural-language query.
            top_k:             Final number of passages to return.
            candidate_k:       Number of candidates per retriever before fusion/reranking.
            mode:              'hybrid' (BM25 + Semantic + RRF), 'bm25', or 'semantic'.
            use_reranker:      Whether to apply cross-encoder reranking over candidates.
            exclude_chunk_ids: Chunk IDs to exclude (used for adaptive retrieval loops).
        """
        if not query or not query.strip() or top_k <= 0:
            return RetrievalResult(query=query, passages=[], mode=mode)

        effective_candidates = max(top_k, candidate_k)

        if mode == "bm25":
            bm25_hits = self.bm25.retrieve(
                query=query,
                top_k=effective_candidates if use_reranker else top_k,
                exclude_chunk_ids=exclude_chunk_ids,
            )
            final_passages = (
                self.reranker.rerank(query, bm25_hits, top_k=top_k)
                if use_reranker and bm25_hits
                else bm25_hits[:top_k]
            )
            return RetrievalResult(
                query=query,
                passages=final_passages,
                mode=mode,
                bm25_count=len(bm25_hits),
                reranked_count=len(final_passages) if use_reranker else 0,
            )

        if mode == "semantic":
            sem_hits = self.semantic.retrieve(
                query=query,
                top_k=effective_candidates if use_reranker else top_k,
                exclude_chunk_ids=exclude_chunk_ids,
            )
            final_passages = (
                self.reranker.rerank(query, sem_hits, top_k=top_k)
                if use_reranker and sem_hits
                else sem_hits[:top_k]
            )
            return RetrievalResult(
                query=query,
                passages=final_passages,
                mode=mode,
                semantic_count=len(sem_hits),
                reranked_count=len(final_passages) if use_reranker else 0,
            )

        if mode != "hybrid":
            raise ValueError(f"Unsupported retrieval mode '{mode}'. Use 'hybrid', 'bm25', or 'semantic'.")

        bm25_hits = self.bm25.retrieve(
            query=query,
            top_k=effective_candidates,
            exclude_chunk_ids=exclude_chunk_ids,
        )
        sem_hits = self.semantic.retrieve(
            query=query,
            top_k=effective_candidates,
            exclude_chunk_ids=exclude_chunk_ids,
        )

        fused, duplicates_removed = reciprocal_rank_fusion(
            ranked_lists=[bm25_hits, sem_hits],
            weights=[self.bm25_weight, self.semantic_weight],
            rrf_k=self.rrf_k,
            deduplicate_text=True,
            top_k=effective_candidates if use_reranker else top_k,
        )

        if use_reranker and fused:
            final_passages = self.reranker.rerank(query, fused, top_k=top_k)
            reranked_count = len(final_passages)
        else:
            final_passages = fused[:top_k]
            reranked_count = 0

        return RetrievalResult(
            query=query,
            passages=final_passages,
            mode=mode,
            bm25_count=len(bm25_hits),
            semantic_count=len(sem_hits),
            fused_count=len(fused),
            deduplicated_count=duplicates_removed,
            reranked_count=reranked_count,
        )
