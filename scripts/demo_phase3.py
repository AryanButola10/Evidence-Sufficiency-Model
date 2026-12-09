"""
scripts/demo_phase3.py

Phase 3 Demonstration Script — Hybrid Retrieval (BM25 + BGE-M3 + Qdrant + RRF + Reranker).

Run with mock neural models (instant, zero downloads):
    python scripts/demo_phase3.py --mock

Run with live BGE-M3 + Qdrant + BGE-Reranker-Base (downloads models on first run):
    python scripts/demo_phase3.py
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.bm25_retriever import tokenize
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedPassage
from src.retrieval.reranker import BaseReranker
from src.retrieval.semantic_retriever import BaseEmbedder, SemanticRetriever


class _ToyHashEmbedder(BaseEmbedder):
    """Lightweight bag-of-words projection embedder for offline --mock demo."""

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        for tok in tokenize(text):
            vec[hash(tok) % self._dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return self._embed(query)


class _ToyOverlapReranker(BaseReranker):
    """Lightweight token-overlap reranker for offline --mock demo."""

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        q_tokens = set(tokenize(query))
        reranked = []
        for p in passages:
            p_tokens = set(tokenize(p.chunk.text))
            overlap = len(q_tokens & p_tokens) / max(len(q_tokens), 1)
            reranked.append(
                RetrievedPassage(
                    chunk=p.chunk,
                    score=overlap,
                    rank=0,
                    method="reranked",
                    bm25_score=p.bm25_score,
                    semantic_score=p.semantic_score,
                    rrf_score=p.rrf_score,
                    rerank_score=overlap,
                )
            )
        reranked.sort(key=lambda x: x.score, reverse=True)
        if top_k is not None:
            reranked = reranked[:top_k]
        for idx, p in enumerate(reranked, start=1):
            p.rank = idx
        return reranked


def _sample_chunks() -> list[DocumentChunk]:
    texts = [
        (
            "hotpot_doc_1.pdf",
            1,
            "The Evidence Sufficiency Model aggregates semantic relevance, NLI entailment, "
            "contradiction, source reliability, and query coverage into an interpretable score.",
        ),
        (
            "hotpot_doc_2.pdf",
            2,
            "Reciprocal Rank Fusion combines BM25 lexical rankings with BGE-M3 dense vector "
            "rankings using rank positions rather than uncalibrated raw scores.",
        ),
        (
            "hotpot_doc_3.pdf",
            1,
            "When evidence sufficiency falls below the lower threshold after maximum retrieval "
            "iterations, the adaptive decision module selects ABSTAIN to prevent hallucination.",
        ),
        (
            "hotpot_doc_4.pdf",
            3,
            "MacBook Air M4 with 16 GB unified memory runs BGE-M3 and DeBERTa-v3 locally "
            "via Apple Metal Performance Shaders (MPS) without requiring CUDA.",
        ),
    ]
    return [
        DocumentChunk.create(
            document_id=f"doc-{i}",
            document_name=doc_name,
            chunk_index=0,
            text=text,
            page_number=page,
        )
        for i, (doc_name, page, text) in enumerate(texts, start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Hybrid Retrieval Demo")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use lightweight offline embedder/reranker instead of downloading BGE-M3.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Phase 3 — Hybrid Retrieval Pipeline Demo")
    print(f"Mode: {'OFFLINE MOCK' if args.mock else 'LIVE (BGE-M3 + Qdrant + BGE-Reranker)'}")
    print("=" * 70)

    if args.mock:
        retriever = HybridRetriever(
            semantic_retriever=SemanticRetriever(embedder=_ToyHashEmbedder()),
            reranker=_ToyOverlapReranker(),
        )
    else:
        retriever = HybridRetriever()

    chunks = _sample_chunks()
    counts = retriever.index_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks -> {counts}")

    query = "How does the framework combine BM25 and BGE-M3 rankings?"
    result = retriever.retrieve(query=query, top_k=3, candidate_k=4, mode="hybrid")

    print(f"\nQuery: {query}")
    print(
        f"Diagnostics: bm25={result.bm25_count}, semantic={result.semantic_count}, "
        f"fused={result.fused_count}, dedup_removed={result.deduplicated_count}, "
        f"reranked={result.reranked_count}\n"
    )

    for p in result.passages:
        print(
            f"[{p.rank}] score={p.score:.4f} ({p.method}) "
            f"| bm25={p.bm25_score} | sem={p.semantic_score} | rrf={p.rrf_score} "
            f"| {p.chunk.document_name} p.{p.chunk.page_number}"
        )
        print(f"    {p.chunk.preview(100)}")


if __name__ == "__main__":
    main()
