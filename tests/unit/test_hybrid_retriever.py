"""
tests/unit/test_hybrid_retriever.py

Unit tests for HybridRetriever orchestration across modes ('hybrid', 'bm25', 'semantic')
with mocked retriever/reranker backends so no external model downloads are needed.
"""
from __future__ import annotations

from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedPassage
from src.retrieval.reranker import BaseReranker


def _chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk.create("doc-1", "a.pdf", 0, "BM25 matches exact lexical keywords."),
        DocumentChunk.create("doc-1", "a.pdf", 1, "BGE-M3 captures dense semantic similarity."),
        DocumentChunk.create("doc-1", "a.pdf", 2, "DeBERTa NLI detects contradictions."),
    ]


class _StubBM25:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        self.total_chunks = len(chunks)

    def clear(self) -> None:
        self._chunks = []
        self.total_chunks = 0

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        self._chunks.extend(chunks)
        self.total_chunks = len(self._chunks)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 10, exclude_chunk_ids=None):
        excluded = exclude_chunk_ids or set()
        hits = [c for c in self._chunks if c.chunk_id not in excluded][:top_k]
        return [
            RetrievedPassage(chunk=c, score=10.0 - i, rank=i + 1, method="bm25", bm25_score=10.0 - i)
            for i, c in enumerate(hits)
        ]


class _StubSemantic:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self._chunks = chunks
        self.total_chunks = len(chunks)

    def clear(self) -> None:
        self._chunks = []
        self.total_chunks = 0

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        self._chunks.extend(chunks)
        self.total_chunks = len(self._chunks)
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 10, exclude_chunk_ids=None):
        excluded = exclude_chunk_ids or set()
        # Reverse order so c2/c1 rank higher semantically
        hits = [c for c in reversed(self._chunks) if c.chunk_id not in excluded][:top_k]
        return [
            RetrievedPassage(
                chunk=c,
                score=0.9 - i * 0.1,
                rank=i + 1,
                method="semantic",
                semantic_score=0.9 - i * 0.1,
            )
            for i, c in enumerate(hits)
        ]


class _StubReranker(BaseReranker):
    def rerank(self, query: str, passages: list[RetrievedPassage], top_k=None):
        # Prefer the chunk mentioning "DeBERTa"
        scored = []
        for p in passages:
            s = 0.99 if "DeBERTa" in p.chunk.text else 0.40
            scored.append(
                RetrievedPassage(
                    chunk=p.chunk,
                    score=s,
                    rank=0,
                    method="reranked",
                    bm25_score=p.bm25_score,
                    semantic_score=p.semantic_score,
                    rrf_score=p.rrf_score,
                    rerank_score=s,
                )
            )
        scored.sort(key=lambda x: x.score, reverse=True)
        if top_k is not None:
            scored = scored[:top_k]
        for idx, p in enumerate(scored, start=1):
            p.rank = idx
        return scored


class TestHybridRetriever:
    """Tests for HybridRetriever modes, reranking toggle, and exclusion filtering."""

    def test_hybrid_mode_fuses_and_reranks(self):
        chunks = _chunks()
        hybrid = HybridRetriever(
            bm25_retriever=_StubBM25(chunks),  # type: ignore[arg-type]
            semantic_retriever=_StubSemantic(chunks),  # type: ignore[arg-type]
            reranker=_StubReranker(),
        )

        result = hybrid.retrieve("DeBERTa contradiction", top_k=2, candidate_k=3, mode="hybrid")

        assert result.mode == "hybrid"
        assert result.bm25_count == 3
        assert result.semantic_count == 3
        assert result.fused_count == 3
        assert result.reranked_count == 2
        assert len(result.passages) == 2
        assert "DeBERTa" in result.passages[0].chunk.text
        assert result.passages[0].method == "reranked"

    def test_bm25_and_semantic_modes_without_reranker(self):
        chunks = _chunks()
        hybrid = HybridRetriever(
            bm25_retriever=_StubBM25(chunks),  # type: ignore[arg-type]
            semantic_retriever=_StubSemantic(chunks),  # type: ignore[arg-type]
            reranker=_StubReranker(),
        )

        bm25_res = hybrid.retrieve("keywords", top_k=2, mode="bm25", use_reranker=False)
        assert bm25_res.passages[0].method == "bm25"
        assert bm25_res.reranked_count == 0

        sem_res = hybrid.retrieve("semantic", top_k=2, mode="semantic", use_reranker=False)
        assert sem_res.passages[0].method == "semantic"
        assert sem_res.passages[0].chunk.chunk_id == chunks[2].chunk_id

    def test_exclude_chunk_ids_skips_prior_passages(self):
        chunks = _chunks()
        hybrid = HybridRetriever(
            bm25_retriever=_StubBM25(chunks),  # type: ignore[arg-type]
            semantic_retriever=_StubSemantic(chunks),  # type: ignore[arg-type]
            reranker=_StubReranker(),
        )

        excluded = {chunks[2].chunk_id}
        result = hybrid.retrieve(
            "query",
            top_k=5,
            mode="hybrid",
            use_reranker=False,
            exclude_chunk_ids=excluded,
        )
        returned_ids = {p.chunk.chunk_id for p in result.passages}
        assert chunks[2].chunk_id not in returned_ids
        assert len(returned_ids) == 2
