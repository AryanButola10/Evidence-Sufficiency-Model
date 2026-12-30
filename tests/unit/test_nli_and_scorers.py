"""
tests/unit/test_nli_and_scorers.py

Unit tests for Phase 4 individual evidence scorers and NLI backend utilities.
"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.contradiction_detector import ContradictionDetector
from src.evidence_evaluation.coverage_estimator import CoverageEstimator, extract_query_aspects
from src.evidence_evaluation.entailment_scorer import (
    EntailmentScorer,
    default_query_hypothesis,
)
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import (
    BaseNLIBackend,
    DeBERTaNLIBackend,
    _resolve_label_indices,
)
from src.evidence_evaluation.relevance_scorer import RelevanceScorer
from src.evidence_evaluation.source_reliability import SourceReliabilityScorer
from src.retrieval.models import RetrievedPassage
from src.retrieval.semantic_retriever import BaseEmbedder


def _make_passage(
    cid: str,
    text: str,
    doc_name: str = "paper.pdf",
    rerank_score: float | None = None,
    semantic_score: float | None = None,
    source_metadata: dict | None = None,
) -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id=cid,
        document_id="doc-1",
        document_name=doc_name,
        chunk_index=0,
        text=text,
        page_number=1,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
        source_metadata=source_metadata or {},
    )
    return RetrievedPassage(
        chunk=chunk,
        score=rerank_score or semantic_score or 0.5,
        rank=1,
        method="reranked" if rerank_score is not None else "semantic",
        semantic_score=semantic_score,
        rerank_score=rerank_score,
    )


class _StubNLIBackend(BaseNLIBackend):
    def __init__(self, mapping: dict[tuple[str, str], NLIProbs] | None = None) -> None:
        self.mapping = mapping or {}
        self.calls: list[list[tuple[str, str]]] = []

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        self.calls.append(pairs)
        return [
            self.mapping.get(pair, NLIProbs(entailment=0.2, neutral=0.7, contradiction=0.1))
            for pair in pairs
        ]


class _StubEmbedder(BaseEmbedder):
    @property
    def dimension(self) -> int:
        return 2

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "target" in t else [0.0, 1.0] for t in texts]

    def encode_query(self, query: str) -> list[float]:
        return [1.0, 0.0]


class TestNLIBackend:
    def test_resolve_label_indices_handles_arbitrary_orders(self):
        assert _resolve_label_indices({0: "CONTRADICTION", 1: "ENTAILMENT", 2: "NEUTRAL"}) == (1, 2, 0)
        assert _resolve_label_indices({"0": "entailment", "1": "neutral", "2": "contradiction"}) == (0, 1, 2)
        assert _resolve_label_indices(None) == (1, 2, 0)

    def test_deberta_backend_batches_and_maps_probabilities(self):
        import torch

        backend = DeBERTaNLIBackend(device="cpu", batch_size=2)
        fake_tokenizer = MagicMock(
            return_value={
                "input_ids": torch.tensor([[1, 2], [1, 2]]),
                "attention_mask": torch.tensor([[1, 1], [1, 1]]),
            }
        )
        fake_model = MagicMock()
        fake_model.return_value = MagicMock(logits=torch.tensor([[0.0, 4.0, 0.0], [3.0, 0.0, 0.0]]))
        backend._tokenizer = fake_tokenizer
        backend._model = fake_model
        backend._device = "cpu"
        backend._label_indices = (1, 2, 0)

        out = backend.predict_pairs([("p1", "h1"), ("p2", "h2")])
        assert len(out) == 2
        assert out[0].entailment > 0.9
        assert out[1].contradiction > 0.9


class TestRelevanceScorer:
    def test_blends_rerank_and_semantic_and_supports_fallbacks(self):
        scorer = RelevanceScorer(embedder=_StubEmbedder(), rerank_weight=0.65, semantic_weight=0.35)
        passages = [
            _make_passage("c1", "both scores", rerank_score=0.80, semantic_score=0.60),
            _make_passage("c2", "rerank only", rerank_score=0.75),
            _make_passage("c3", "target text with no retrieval scores"),
        ]

        scores = scorer.score_passages("target query", passages)
        assert scores[0] == pytest.approx(0.65 * 0.80 + 0.35 * 0.60)
        assert scores[1] == pytest.approx(0.75)
        assert scores[2] == pytest.approx(1.0)

    def test_lexical_fallback_without_embedder(self):
        scorer = RelevanceScorer()
        scores = scorer.score_passages(
            "hybrid retrieval",
            [_make_passage("c1", "Hybrid methods improve retrieval.")],
        )
        assert scores == [pytest.approx(1.0)]


class TestEntailmentAndContradiction:
    def test_default_query_hypothesis_converts_questions_to_declarative(self):
        assert (
            default_query_hypothesis("What is RAG?")
            == "This passage provides information to answer: What is RAG."
        )
        assert (
            default_query_hypothesis("What nationality was the director of Inception?")
            == "The nationality of the director of Inception was stated."
        )
        assert (
            default_query_hypothesis("When was Alpha Research Lab founded?")
            == "Alpha Research Lab was founded."
        )
        assert (
            default_query_hypothesis("Who directed Inception?")
            == "It is known who directed Inception."
        )
        assert (
            default_query_hypothesis('"Who directed Inception?"')
            == "It is known who directed Inception."
        )
        assert default_query_hypothesis("RAG improves grounding.") == "RAG improves grounding."
        assert default_query_hypothesis("RAG improves grounding") == "RAG improves grounding."

    def test_entailment_scorer_calls_backend_and_handles_empty_query(self):
        p1 = _make_passage("c1", "Water boils at 100C.")
        expected_hyp = "This passage provides information to answer: Boiling point."
        backend = _StubNLIBackend(
            {("Water boils at 100C.", expected_hyp): NLIProbs(0.85, 0.10, 0.05)}
        )
        scorer = EntailmentScorer(nli_backend=backend)

        probs = scorer.score_passages("Boiling point?", [p1])
        assert probs[0].entailment == pytest.approx(0.85)
        assert scorer.score_passages("  ", [p1])[0].neutral == 1.0

    def test_score_collective_evaluates_combined_multihop_passages(self):
        p1 = _make_passage("c1", "Christopher Nolan directed Inception.")
        p2 = _make_passage("c2", "Christopher Nolan is British and American.")
        hyp = default_query_hypothesis("What nationality was the director of Inception?")
        combined = "Christopher Nolan directed Inception. Christopher Nolan is British and American."
        backend = _StubNLIBackend({(combined, hyp): NLIProbs(0.94, 0.04, 0.02)})
        scorer = EntailmentScorer(nli_backend=backend)
        res = scorer.score_collective("What nationality was the director of Inception?", [p1, p2])
        assert res.entailment == pytest.approx(0.94)

    def test_contradiction_detector_ignores_query_artifacts_and_unrelated_pairs(self):
        p1 = _make_passage("c1", "Alpha Lab was founded in 1995.", doc_name="docA.pdf")
        p2 = _make_passage("c2", "Alpha Lab was founded in 2001.", doc_name="docB.pdf")
        p3 = _make_passage("c3", "Located in Zurich.", doc_name="docC.pdf")

        backend = _StubNLIBackend(
            {
                ("Alpha Lab was founded in 1995.", "Alpha Lab was founded in 2001."): NLIProbs(
                    0.05, 0.10, 0.85
                ),
                ("Alpha Lab was founded in 2001.", "Alpha Lab was founded in 1995."): NLIProbs(
                    0.05, 0.15, 0.80
                ),
                ("Alpha Lab was founded in 1995.", "Located in Zurich."): NLIProbs(
                    0.01, 0.01, 0.98
                ),
            }
        )
        detector = ContradictionDetector(nli_backend=backend, conflict_threshold=0.50, max_passages=5)

        # Unrelated zero-overlap p3 is skipped safely instead of producing false NLI conflicts,
        # and interrogative query NLI artifacts (0.98) are excluded by default.
        scores, conflicts = detector.detect(
            query="When founded?",
            passages=[p1, p2, p3],
            query_nli_probs=[NLIProbs(0.01, 0.01, 0.98)] * 3,
        )

        assert scores[0] == pytest.approx(0.85)
        assert scores[1] == pytest.approx(0.85)
        assert scores[2] == pytest.approx(0.0)
        assert len(conflicts) == 1
        assert conflicts[0].chunk_id_a == "c1"
        assert conflicts[0].chunk_id_b == "c2"

        # Low-relevance distractors are also filtered when relevance_scores are supplied
        scores_rel, conflicts_rel = detector.detect(
            query="When founded?",
            passages=[p1, p2, p3],
            relevance_scores=[0.90, 0.10, 0.80],
        )
        assert conflicts_rel == []
        assert scores_rel == [0.0, 0.0, 0.0]

        # When explicitly enabled, query contradiction is included
        detector_with_query = ContradictionDetector(
            nli_backend=backend,
            conflict_threshold=0.50,
            max_passages=5,
            include_query_contradiction=True,
        )
        scores_q, _ = detector_with_query.detect(
            query="When founded?",
            passages=[p1, p2, p3],
            query_nli_probs=[NLIProbs(0.01, 0.01, 0.98)] * 3,
        )
        assert scores_q[2] == pytest.approx(0.98)


class TestSourceReliabilityAndCoverage:
    def test_source_reliability_tiers_and_overrides(self):
        scorer = SourceReliabilityScorer()

        gov = DocumentChunk.create("d1", "study.pdf", 0, "text", source_metadata={"domain": "nasa.gov", "year": 2024})
        blog = DocumentChunk.create("d2", "post.pdf", 0, "text", source_metadata={"source_type": "blog"})
        local = DocumentChunk.create("d3", "notes.pdf", 0, "text")
        override = DocumentChunk.create("d4", "custom.pdf", 0, "text", source_metadata={"trust_score": 0.42})

        assert scorer.score_chunk(gov).tier == "high"
        assert scorer.score_chunk(gov).score >= 0.85
        assert scorer.score_chunk(blog).tier == "low"
        assert scorer.score_chunk(blog).score < 0.40
        assert scorer.score_chunk(local).tier == "medium"
        assert scorer.score_chunk(local).score == pytest.approx(0.55)
        assert scorer.score_chunk(override).score == pytest.approx(0.42)

    def test_coverage_estimator_handles_multihop_collective_coverage(self):
        query = "What nationality was the director of Inception?"
        aspects = extract_query_aspects(query)
        assert "inception" in aspects
        assert "director" in aspects
        assert "nationality" in aspects

        p1 = _make_passage("c1", "Inception was directed by Christopher Nolan, a famous director.")
        p2 = _make_passage("c2", "Christopher Nolan holds British-American nationality.")
        estimator = CoverageEstimator()

        cov_partial = estimator.evaluate(query, [p1])
        assert cov_partial.collective_coverage < 1.0
        assert "nationality" in cov_partial.uncovered_aspects

        cov_full = estimator.evaluate(query, [p1, p2])
        assert cov_full.collective_coverage == pytest.approx(1.0)
        assert cov_full.uncovered_aspects == []

    def test_coverage_handles_pronouns_stems_and_temporal_cues(self):
        estimator = CoverageEstimator()
        resume_chunk = _make_passage(
            "r1",
            "Aryan Butola served as a Software Engineering Intern at TechNova (May 2025 - July 2025).",
        )
        query = "Where did Aryan do his internship and what was his timeline?"
        cov = estimator.evaluate(query, [resume_chunk])

        assert "his" not in cov.query_aspects
        assert cov.collective_coverage == pytest.approx(1.0)
        assert cov.uncovered_aspects == []
