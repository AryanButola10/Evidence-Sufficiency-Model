"""
tests/unit/test_reranker.py

Unit tests for BGEReranker and logit-to-probability normalization (Phase 3).
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.models import RetrievedPassage
from src.retrieval.reranker import BGEReranker, _sigmoid


def _make_passage(cid: str, text: str, rrf_score: float) -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id=cid,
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
        score=rrf_score,
        rank=1,
        method="rrf",
        bm25_score=4.2,
        semantic_score=0.77,
        rrf_score=rrf_score,
    )


class TestReranker:
    """Tests for sigmoid normalization and BGEReranker scoring/sorting."""

    def test_sigmoid_bounds_and_stability(self):
        assert _sigmoid(0.0) == pytest.approx(0.5)
        assert _sigmoid(1000.0) == pytest.approx(1.0)
        assert _sigmoid(-1000.0) == pytest.approx(0.0)

    def test_bge_reranker_reorders_and_preserves_prior_scores(self):
        reranker = BGEReranker(device="cpu")
        fake_model = MagicMock()
        # Second passage receives much higher cross-encoder logit
        fake_model.predict.return_value = [-2.0, 3.5, 0.0]
        reranker._model = fake_model

        candidates = [
            _make_passage("c1", "Irrelevant text", 0.03),
            _make_passage("c2", "Exact answer passage", 0.02),
            _make_passage("c3", "Moderately related", 0.025),
        ]

        reranked = reranker.rerank("What is the answer?", candidates, top_k=2)

        assert [p.chunk.chunk_id for p in reranked] == ["c2", "c3"]
        assert [p.rank for p in reranked] == [1, 2]
        assert reranked[0].method == "reranked"
        assert reranked[0].rerank_score == pytest.approx(_sigmoid(3.5))
        assert reranked[0].bm25_score == 4.2
        assert reranked[0].semantic_score == 0.77
        assert reranked[0].rrf_score == 0.02

    def test_reranker_handles_empty_inputs(self):
        reranker = BGEReranker(device="cpu")
        assert reranker.rerank("query", []) == []
        assert reranker.rerank("   ", [_make_passage("c1", "text", 0.01)]) == []
