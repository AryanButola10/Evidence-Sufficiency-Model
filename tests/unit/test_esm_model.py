"""
tests/unit/test_esm_model.py

Unit tests for EvidenceSufficiencyModel decisions, conflict overrides,
diagnostics, and signal ablations (Phase 5).
"""
from __future__ import annotations

import pytest

from src.evidence_evaluation.models import (
    ContradictionConflict,
    EvidenceEvaluationResult,
    PassageEvidenceScore,
)
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel


def _build_eval(
    rel: float,
    ent: float,
    con: float,
    trust: float,
    cov: float,
    conflicts: int = 0,
    empty: bool = False,
) -> EvidenceEvaluationResult:
    if empty:
        return EvidenceEvaluationResult(
            query="Empty test?",
            passage_scores=[],
            conflicts=[],
            query_aspects=["empty", "test"],
            covered_aspects=[],
            uncovered_aspects=["empty", "test"],
        )

    p = PassageEvidenceScore(
        chunk_id="c1",
        document_id="d1",
        document_name="doc.pdf",
        page_number=1,
        relevance=rel,
        entailment=ent,
        contradiction=con,
        source_reliability=trust,
        coverage=cov,
    )
    conflict_list = [
        ContradictionConflict("c1", "c2", con, "doc1.pdf", "doc2.pdf", "a", "b")
        for _ in range(conflicts)
    ]
    return EvidenceEvaluationResult(
        query="Test query?",
        passage_scores=[p],
        conflicts=conflict_list,
        query_aspects=["test", "query"],
        covered_aspects=["test"] if cov > 0 else [],
        uncovered_aspects=[] if cov == 1.0 else ["query"],
        max_relevance=rel,
        mean_relevance=rel,
        max_entailment=ent,
        mean_entailment=ent,
        max_contradiction=con,
        mean_contradiction=con,
        mean_source_reliability=trust,
        collective_coverage=cov,
    )


class TestEvidenceSufficiencyModel:
    def test_empty_evidence_abstains_with_zero_score(self):
        esm = EvidenceSufficiencyModel()
        res = esm.evaluate_sufficiency(_build_eval(0, 0, 0, 0, 0, empty=True))

        assert res.sufficiency_score == 0.0
        assert res.confidence == 0.0
        assert res.recommended_action == "ABSTAIN"
        assert "No retrieved evidence" in res.assessment.weaknesses[0]

    def test_strong_evidence_recommends_answer(self):
        esm = EvidenceSufficiencyModel()
        res = esm.evaluate_sufficiency(_build_eval(rel=0.92, ent=0.75, con=0.02, trust=0.88, cov=1.0))

        assert res.sufficiency_score >= 0.65
        assert res.recommended_action == "ANSWER"
        assert res.assessment.has_conflict is False
        assert res.assessment.conflict_override_applied is False

    def test_moderate_evidence_recommends_retrieve_more(self):
        esm = EvidenceSufficiencyModel()
        res = esm.evaluate_sufficiency(_build_eval(rel=0.60, ent=0.10, con=0.05, trust=0.55, cov=0.35))

        assert 0.35 <= res.sufficiency_score < 0.65
        assert res.recommended_action == "RETRIEVE_MORE"

    def test_weak_evidence_recommends_abstain(self):
        esm = EvidenceSufficiencyModel(ESMConfig(strategy="gated"))
        res = esm.evaluate_sufficiency(_build_eval(rel=0.08, ent=0.0, con=0.0, trust=0.85, cov=0.0))

        assert res.sufficiency_score < 0.35
        assert res.recommended_action == "ABSTAIN"

    def test_conflict_override_blocks_answer_even_with_high_other_signals(self):
        # High relevance, entailment, trust, coverage — but contradiction=0.80 triggers conflict override
        esm = EvidenceSufficiencyModel(ESMConfig(upper_threshold=0.65, conflict_block_threshold=0.50))
        res = esm.evaluate_sufficiency(
            _build_eval(rel=0.95, ent=0.90, con=0.80, trust=0.90, cov=1.0, conflicts=1)
        )

        assert res.sufficiency_score >= 0.65
        assert res.recommended_action == "RETRIEVE_MORE"
        assert res.assessment.has_conflict is True
        assert res.assessment.conflict_override_applied is True

    def test_ablating_contradiction_removes_conflict_guard(self):
        esm = EvidenceSufficiencyModel(
            ESMConfig(disabled_signals=frozenset({"contradiction"}))
        )
        res = esm.evaluate_sufficiency(
            _build_eval(rel=0.95, ent=0.90, con=0.80, trust=0.90, cov=1.0, conflicts=1)
        )

        assert res.disabled_signals == ["contradiction"]
        assert res.recommended_action == "ANSWER"
        assert res.to_dict()["signal_contributions"][2]["enabled"] is False
        assert res.to_dict()["signal_contributions"][2]["weight"] == pytest.approx(0.0)
