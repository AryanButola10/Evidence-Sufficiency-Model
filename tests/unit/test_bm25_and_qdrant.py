"""
tests/unit/test_bm25_and_qdrant.py

Tests for real BM25Retriever (rank_bm25) and SemanticRetriever (qdrant-client :memory:).
Requires Phase 3 packages (`rank-bm25`, `qdrant-client`) installed in the environment.
"""
from __future__ import annotations

import math

from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.bm25_retriever import BM25Retriever, tokenize
from src.retrieval.semantic_retriever import BaseEmbedder, SemanticRetriever


class _DeterministicBowEmbedder(BaseEmbedder):
    """Fast deterministic bag-of-words embedder for testing Qdrant integration."""

    VOCAB = ["rag", "bm25", "lexical", "semantic", "bge", "deberta", "nli", "abstain"]

    @property
    def dimension(self) -> int:
        return len(self.VOCAB)

    def _encode(self, text: str) -> list[float]:
        tokens = set(tokenize(text))
        vec = [1.0 if word in tokens else 0.0 for word in self.VOCAB]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._encode(query)


def _sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk.create("doc-1", "p.pdf", 0, "BM25 performs exact lexical matching."),
        DocumentChunk.create("doc-1", "p.pdf", 1, "BGE semantic embeddings live in Qdrant."),
        DocumentChunk.create("doc-1", "p.pdf", 2, "DeBERTa NLI checks contradictions and abstain."),
    ]


class TestBM25Retriever:
    """Tests for BM25Retriever using rank_bm25."""

    def test_indexes_deduplicates_and_retrieves_matching_chunks(self):
        chunks = _sample_chunks()
        bm25 = BM25Retriever()

        assert bm25.index_chunks(chunks) == 3
        assert bm25.index_chunks(chunks) == 0  # Skips already-indexed IDs
        assert bm25.total_chunks == 3

        hits = bm25.retrieve("exact lexical bm25", top_k=2)
        assert len(hits) == 1
        assert hits[0].chunk.chunk_id == chunks[0].chunk_id
        assert hits[0].bm25_score > 0

    def test_exclude_chunk_ids_and_clear(self):
        chunks = _sample_chunks()
        bm25 = BM25Retriever()
        bm25.index_chunks(chunks)

        hits = bm25.retrieve("bm25", top_k=3, exclude_chunk_ids={chunks[0].chunk_id})
        assert hits == []

        bm25.clear()
        assert bm25.total_chunks == 0

    def test_single_chunk_corpus_still_retrieves_matching_query(self):
        bm25 = BM25Retriever()
        single = DocumentChunk.create(
            "doc-single", "resume.pdf", 0, "Aryan worked as a Software Engineering Intern in 2025."
        )
        bm25.index_chunks([single])

        hits = bm25.retrieve("Where did Aryan work as an intern?", top_k=2)
        assert len(hits) == 1
        assert hits[0].chunk.chunk_id == single.chunk_id
        assert hits[0].bm25_score > 0


class TestSemanticRetrieverQdrant:
    """Tests for SemanticRetriever with QdrantClient(':memory:')."""

    def test_qdrant_in_memory_upsert_and_search(self):
        chunks = _sample_chunks()
        retriever = SemanticRetriever(
            embedder=_DeterministicBowEmbedder(),
            collection_name="test_collection",
        )

        assert retriever.index_chunks(chunks) == 3
        assert retriever.index_chunks(chunks) == 0
        assert retriever.total_chunks == 3

        hits = retriever.retrieve("bge semantic", top_k=2)
        assert len(hits) == 2
        assert hits[0].chunk.chunk_id == chunks[1].chunk_id
        assert hits[0].method == "semantic"
        assert hits[0].semantic_score is not None

        filtered = retriever.retrieve("bge semantic", top_k=2, exclude_chunk_ids={chunks[1].chunk_id})
        assert all(h.chunk.chunk_id != chunks[1].chunk_id for h in filtered)

        retriever.clear()
        assert retriever.total_chunks == 0
