"""
tests/unit/test_evidence_evaluator.py

Unit tests for the unified Phase 4 EvidenceEvaluator orchestrator.
"""
from __future__ import annotations

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.retrieval.models import RetrievedPassage


class _DeterministicNLIBackend(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        results = []
        for premise, hypothesis in pairs:
            if "1995" in premise and "2001" in hypothesis:
                results.append(NLIProbs(0.05, 0.05, 0.90))
            elif "1995" in premise and "founded" in hypothesis.lower():
                results.append(NLIProbs(0.82, 0.14, 0.04))
            else:
                results.append(NLIProbs(0.30, 0.60, 0.10))
        return results


def _passage(cid: str, text: str, rerank: float, sem: float, meta: dict) -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id=cid,
        document_id="doc-1",
        document_name=f"{cid}.pdf",
        chunk_index=0,
        text=text,
        page_number=1,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
        source_metadata=meta,
    )
    return RetrievedPassage(
        chunk=chunk,
        score=rerank,
        rank=1,
        method="reranked",
        semantic_score=sem,
        rerank_score=rerank,
    )


class TestEvidenceEvaluator:
    """Tests for end-to-end 5-dimension EvidenceEvaluator aggregation."""

    def test_empty_passages_returns_zeroed_summary_with_uncovered_aspects(self):
        evaluator = EvidenceEvaluator(nli_backend=_DeterministicNLIBackend())
        result = evaluator.evaluate("When was Alpha Lab founded?", [])

        assert result.passage_scores == []
        assert result.collective_coverage == 0.0
        assert "alpha lab" in result.uncovered_aspects

    def test_evaluates_all_five_dimensions_and_conflicts(self):
        evaluator = EvidenceEvaluator(nli_backend=_DeterministicNLIBackend())
        p1 = _passage(
            "official",
            "Alpha Lab was founded in 1995.",
            rerank=0.90,
            sem=0.80,
            meta={"domain": "science.gov"},
        )
        p2 = _passage(
            "blog",
            "Alpha Lab started in 2001.",
            rerank=0.60,
            sem=0.50,
            meta={"source_type": "blog"},
        )

        result = evaluator.evaluate("When was Alpha Lab founded?", [p1, p2])

        assert len(result.passage_scores) == 2
        assert result.max_entailment == pytest.approx(0.82)
        assert result.max_contradiction == pytest.approx(0.90)
        assert len(result.conflicts) == 1
        assert result.passage_scores[0].source_reliability >= 0.85
        assert result.passage_scores[1].source_reliability < 0.40
        assert result.collective_coverage == pytest.approx(1.0)
        serialized = result.to_dict()
        assert serialized["summary"]["conflict_count"] == 1

    def test_collective_multihop_entailment_boosts_max_entailment(self):
        class _MultiHopNLI(BaseNLIBackend):
            def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
                out = []
                for premise, _ in pairs:
                    if "Christopher Nolan" in premise and "British" in premise:
                        out.append(NLIProbs(0.95, 0.04, 0.01))
                    else:
                        out.append(NLIProbs(0.05, 0.90, 0.05))
                return out

        evaluator = EvidenceEvaluator(nli_backend=_MultiHopNLI())
        p1 = _passage(
            "hop1", "Inception is a film; Christopher Nolan served as its director.", 0.85, 0.80, {}
        )
        p2 = _passage("hop2", "Christopher Nolan holds British nationality.", 0.82, 0.78, {})

        result = evaluator.evaluate("What nationality was the director of Inception?", [p1, p2])
        # Individual passages scored 0.05, but combined multi-hop passages reached 0.95
        assert result.passage_scores[0].entailment == pytest.approx(0.05)
        assert result.max_entailment == pytest.approx(0.95)
        assert result.collective_coverage == pytest.approx(1.0)
