"""
src/retrieval/models.py

Data models for Phase 3 Hybrid Retrieval.

Every retrieval stage (BM25, Semantic, RRF Fusion, Reranker) outputs
RetrievedPassage objects so downstream modules — especially Phase 4
Evidence Evaluation and Phase 10 Ablations — have full provenance of
how each passage was retrieved and scored at every stage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.document_processing.metadata_manager import DocumentChunk

RetrievalMethod = Literal["bm25", "semantic", "rrf", "reranked"]


@dataclass
class RetrievedPassage:
    """
    A DocumentChunk paired with retrieval scores and rank metadata.

    Attributes:
        chunk:          The underlying DocumentChunk.
        score:          Active score for the current retrieval stage.
        rank:           1-based rank at the current stage.
        method:         Which stage produced this ranking.
        bm25_score:     Raw BM25 lexical score (if retrieved by BM25).
        semantic_score: Cosine similarity from BGE-M3 / Qdrant (if retrieved semantically).
        rrf_score:      Reciprocal Rank Fusion score (after fusion).
        rerank_score:   Cross-encoder relevance score in [0, 1] (after reranking).
    """

    chunk: DocumentChunk
    score: float
    rank: int
    method: RetrievalMethod
    bm25_score: float | None = None
    semantic_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        """Serialize passage and all stage scores to a plain dict."""
        return {
            "chunk": self.chunk.to_dict(),
            "score": round(self.score, 6),
            "rank": self.rank,
            "method": self.method,
            "stage_scores": {
                "bm25": round(self.bm25_score, 6) if self.bm25_score is not None else None,
                "semantic": round(self.semantic_score, 6) if self.semantic_score is not None else None,
                "rrf": round(self.rrf_score, 6) if self.rrf_score is not None else None,
                "rerank": round(self.rerank_score, 6) if self.rerank_score is not None else None,
            },
        }


@dataclass
class RetrievalResult:
    """
    Full output of a retrieval call, including stage counts for diagnostics
    and Phase 10 retrieval efficiency / ablation analysis.
    """

    query: str
    passages: list[RetrievedPassage]
    mode: str
    bm25_count: int = 0
    semantic_count: int = 0
    fused_count: int = 0
    deduplicated_count: int = 0
    reranked_count: int = 0

    def to_dict(self) -> dict:
        """Serialize retrieval results and stage diagnostics."""
        return {
            "query": self.query,
            "mode": self.mode,
            "total_returned": len(self.passages),
            "diagnostics": {
                "bm25_candidates": self.bm25_count,
                "semantic_candidates": self.semantic_count,
                "fused_candidates": self.fused_count,
                "deduplicated_removed": self.deduplicated_count,
                "reranked_candidates": self.reranked_count,
            },
            "passages": [p.to_dict() for p in self.passages],
        }
