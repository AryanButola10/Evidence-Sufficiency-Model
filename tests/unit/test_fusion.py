"""
tests/unit/test_fusion.py

Unit tests for Reciprocal Rank Fusion (RRF) and deduplication (Phase 3).
"""
from __future__ import annotations

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.models import RetrievedPassage


def _passage(
    chunk_id: str,
    text: str,
    rank: int,
    method: str,
    bm25_score: float | None = None,
    semantic_score: float | None = None,
) -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc-1",
        document_name="doc.pdf",
        chunk_index=0,
        text=text,
        page_number=1,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
    )
    return RetrievedPassage(
        chunk=chunk,
        score=bm25_score if bm25_score is not None else (semantic_score or 0.0),
        rank=rank,
        method=method,  # type: ignore[arg-type]
        bm25_score=bm25_score,
        semantic_score=semantic_score,
    )


class TestReciprocalRankFusion:
    """Tests for RRF ranking, score merging, and deduplication."""

    def test_fuses_bm25_and_semantic_and_boosts_overlap(self):
        # c2 appears in both lists (rank 2 in BM25, rank 1 in semantic) -> highest RRF
        bm25 = [
            _passage("c1", "Passage one.", rank=1, method="bm25", bm25_score=9.5),
            _passage("c2", "Passage two.", rank=2, method="bm25", bm25_score=7.0),
        ]
        semantic = [
            _passage("c2", "Passage two.", rank=1, method="semantic", semantic_score=0.92),
            _passage("c3", "Passage three.", rank=2, method="semantic", semantic_score=0.81),
        ]

        fused, removed = reciprocal_rank_fusion([bm25, semantic], rrf_k=60)

        assert removed == 1  # c2 appeared in both lists
        assert [p.chunk.chunk_id for p in fused] == ["c2", "c1", "c3"]
        assert [p.rank for p in fused] == [1, 2, 3]
        assert fused[0].bm25_score == 7.0
        assert fused[0].semantic_score == 0.92
        assert fused[0].rrf_score == pytest.approx(1 / 62 + 1 / 61)
        assert fused[0].method == "rrf"

    def test_deduplicates_identical_text_across_different_chunk_ids(self):
        bm25 = [
            _passage("c1", "  Evidence   sufficiency scoring. ", rank=1, method="bm25", bm25_score=8.0),
            _passage("c2", "Evidence sufficiency scoring.", rank=2, method="bm25", bm25_score=6.0),
            _passage("c3", "Distinct third passage.", rank=3, method="bm25", bm25_score=4.0),
        ]

        fused, removed = reciprocal_rank_fusion([bm25], deduplicate_text=True)

        assert removed == 1
        assert [p.chunk.chunk_id for p in fused] == ["c1", "c3"]

    def test_top_k_and_weights_validation(self):
        bm25 = [_passage("c1", "Alpha", rank=1, method="bm25", bm25_score=5.0)]
        semantic = [_passage("c2", "Beta", rank=1, method="semantic", semantic_score=0.9)]

        fused, _ = reciprocal_rank_fusion(
            [bm25, semantic],
            weights=[0.3, 0.7],
            rrf_k=60,
            top_k=1,
        )
        assert len(fused) == 1
        assert fused[0].chunk.chunk_id == "c2"

        with pytest.raises(ValueError, match="weights length"):
            reciprocal_rank_fusion([bm25, semantic], weights=[1.0])

        with pytest.raises(ValueError, match="rrf_k"):
            reciprocal_rank_fusion([bm25], rrf_k=-1)
