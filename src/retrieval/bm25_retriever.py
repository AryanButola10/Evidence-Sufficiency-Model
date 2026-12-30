"""
src/retrieval/bm25_retriever.py

Lexical retrieval using BM25 (Okapi BM25 via rank_bm25).

Why BM25 alongside BGE-M3?
    Dense embeddings capture semantic paraphrases well, but can miss exact
    entity names, acronyms, numerical values, citations, and rare technical
    terms that appear verbatim in HotpotQA or scientific PDFs.
    BM25 provides fast, zero-GPU exact-term matching that complements dense search.
"""
from __future__ import annotations

import re

from config import get_logger
from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """
    Tokenize text into lowercase alphanumeric terms for BM25 indexing.

    Kept deterministic and dependency-free (no NLTK download required).
    """
    if not text:
        return []
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """
    In-memory Okapi BM25 retriever over DocumentChunk instances.

    Also serves as Baseline 1 (Conventional BM25 RAG) in Phase 10 experiments.
    """

    def __init__(self) -> None:
        self._chunks: list[DocumentChunk] = []
        self._chunk_ids: set[str] = set()
        self._tokenized_corpus: list[list[str]] = []
        self._bm25 = None

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        """Remove all indexed chunks."""
        self._chunks.clear()
        self._chunk_ids.clear()
        self._tokenized_corpus.clear()
        self._bm25 = None

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        """
        Add chunks to the BM25 index, skipping already-indexed chunk IDs.

        Returns:
            Number of newly indexed chunks.
        """
        if not chunks:
            return 0

        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise ImportError(
                "rank-bm25 is required for BM25Retriever. "
                "Install it with: uv pip install rank-bm25"
            ) from exc

        added = 0
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids:
                continue
            self._chunks.append(chunk)
            self._chunk_ids.add(chunk.chunk_id)
            self._tokenized_corpus.append(tokenize(chunk.text))
            added += 1

        if added > 0 and self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
            logger.info(
                "BM25 index rebuilt — added={added}, total={total}",
                added=added,
                total=len(self._chunks),
            )

        return added

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        exclude_chunk_ids: set[str] | None = None,
    ) -> list[RetrievedPassage]:
        """
        Retrieve top-k chunks matching the query by BM25 score.

        Args:
            query:             Search query string.
            top_k:             Maximum number of passages to return.
            exclude_chunk_ids: Optional set of chunk IDs to skip (for adaptive
                               retrieval iterations in Phase 6).
        """
        if not self._bm25 or not self._chunks or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        excluded = exclude_chunk_ids or set()
        scores = self._bm25.get_scores(query_tokens)

        scored_indices = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if score > 0.0 and self._chunks[idx].chunk_id not in excluded
        ]

        # BM25Okapi produces <= 0 IDF on tiny 1-2 chunk corpora (when terms appear in >= N/2 docs).
        # Fall back to normalized query-term overlap so single-PDF uploads still surface matches.
        if not scored_indices and len(self._chunks) <= 2:
            q_set = set(query_tokens)
            for idx, doc_tokens in enumerate(self._tokenized_corpus):
                if self._chunks[idx].chunk_id in excluded:
                    continue
                overlap = len(q_set & set(doc_tokens))
                if overlap > 0:
                    scored_indices.append((idx, overlap / len(q_set)))

        scored_indices.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedPassage] = []
        for rank_idx, (chunk_idx, score) in enumerate(scored_indices[:top_k], start=1):
            results.append(
                RetrievedPassage(
                    chunk=self._chunks[chunk_idx],
                    score=score,
                    rank=rank_idx,
                    method="bm25",
                    bm25_score=score,
                )
            )

        logger.debug(
            "BM25 retrieved {n}/{total} passages for query='{q}'",
            n=len(results),
            total=len(self._chunks),
            q=query[:60],
        )
        return results
