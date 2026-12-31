"""Unit tests for Phase 8 NLI ClaimVerifier."""
from __future__ import annotations

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.retrieval.models import RetrievedPassage
from src.verification.claim_verifier import ClaimVerifier
from src.verification.models import ExtractedClaim


class _MatrixMockNLI(BaseNLIBackend):
    """Records batch calls and returns keyword-driven entailment/contradiction scores."""

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str]]] = []

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        self.calls.append(list(pairs))
        out: list[NLIProbs] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            if "founded in 1995" in p and "founded in 2005" in h:
                out.append(NLIProbs(entailment=0.02, neutral=0.06, contradiction=0.92))
            elif "paris" in p and "paris" in h:
                out.append(NLIProbs(entailment=0.90, neutral=0.08, contradiction=0.02))
            elif "london" in p and "paris" in h:
                out.append(NLIProbs(entailment=0.05, neutral=0.90, contradiction=0.05))
            else:
                out.append(NLIProbs(entailment=0.08, neutral=0.84, contradiction=0.08))
        return out


def _passage(doc_name: str, text: str, idx: int) -> RetrievedPassage:
    return RetrievedPassage(
        chunk=DocumentChunk.create(f"doc-{idx}", doc_name, 0, text, page_number=idx + 1),
        score=0.9,
        rank=idx + 1,
        method="reranked",
    )


class TestClaimVerifier:
    def test_threshold_validation(self):
        with pytest.raises(ValueError, match="entailment_threshold"):
            ClaimVerifier(nli_backend=_MatrixMockNLI(), entailment_threshold=1.5)
        with pytest.raises(ValueError, match="contradiction_threshold"):
            ClaimVerifier(nli_backend=_MatrixMockNLI(), contradiction_threshold=-0.1)

    def test_batches_all_pairs_and_classifies_supported_contradicted_insufficient(self):
        nli = _MatrixMockNLI()
        verifier = ClaimVerifier(nli_backend=nli)
        passages = [
            _passage("geo.pdf", "The Eiffel Tower is located in Paris.", 0),
            _passage("lab.pdf", "Alpha Lab was founded in 1995.", 1),
        ]
        claims = [
            ExtractedClaim(claim_id=1, claim_text="The Eiffel Tower is in Paris.", cited_ids=[1]),
            ExtractedClaim(claim_id=2, claim_text="Alpha Lab was founded in 2005.", cited_ids=[2]),
            ExtractedClaim(claim_id=3, claim_text="Nolan won twelve Oscars.", cited_ids=[1]),
        ]

        verified = verifier.verify_claims(claims, passages)

        # Single batched NLI forward call across 3 claims * 2 passages = 6 pairs
        assert len(nli.calls) == 1
        assert len(nli.calls[0]) == 6

        assert verified[0].label == "SUPPORTED"
        assert verified[0].citation_valid is True
        assert [s.citation_id for s in verified[0].supporting_sources] == [1]

        assert verified[1].label == "CONTRADICTED"
        assert verified[1].citation_valid is False
        assert [s.citation_id for s in verified[1].contradicting_sources] == [2]

        assert verified[2].label == "INSUFFICIENT"
        assert verified[2].citation_valid is False
        assert verified[2].supporting_sources == []

    def test_out_of_range_citation_marks_citation_invalid_even_if_supported(self):
        nli = _MatrixMockNLI()
        verifier = ClaimVerifier(nli_backend=nli)
        passages = [_passage("geo.pdf", "The Eiffel Tower is in Paris.", 0)]
        claims = [
            ExtractedClaim(claim_id=1, claim_text="The Eiffel Tower is in Paris.", cited_ids=[1, 99])
        ]

        verified = verifier.verify_claims(claims, passages)
        assert verified[0].label == "SUPPORTED"
        assert verified[0].citation_valid is False

    def test_empty_passages_yields_insufficient(self):
        nli = _MatrixMockNLI()
        verifier = ClaimVerifier(nli_backend=nli)
        claims = [ExtractedClaim(claim_id=1, claim_text="Paris is in France.", cited_ids=[1])]
        verified = verifier.verify_claims(claims, [])
        assert len(verified) == 1
        assert verified[0].label == "INSUFFICIENT"
        assert verified[0].citation_valid is False
        assert nli.calls == []

    def test_long_passage_uses_sentence_windows_to_avoid_truncation(self):
        long_text = (
            "Title: RAG Paper Authors: Lewis et al. Facebook AI Research London. "
            "Prior memory models were trained from scratch for extractive tasks. "
            "Earlier neural retrievers had limited flexibility in open-domain QA. "
            "We introduce RAG models combining parametric seq2seq and non-parametric memory. "
            "The dense vector index is accessed using a pre-trained neural retriever."
        )

        class _WindowAwareNLI(BaseNLIBackend):
            def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
                out = []
                for premise, _ in pairs:
                    # Simulate long-passage dilution when whole wall of text is passed
                    if "Title: RAG Paper" in premise and len(premise.split()) > 35:
                        out.append(NLIProbs(entailment=0.25, neutral=0.70, contradiction=0.05))
                    elif "parametric seq2seq" in premise:
                        out.append(NLIProbs(entailment=0.96, neutral=0.03, contradiction=0.01))
                    else:
                        out.append(NLIProbs(entailment=0.10, neutral=0.85, contradiction=0.05))
                return out

        verifier = ClaimVerifier(nli_backend=_WindowAwareNLI())
        claims = [
            ExtractedClaim(
                claim_id=1,
                claim_text="RAG combines parametric seq2seq and non-parametric memory.",
                cited_ids=[1],
            )
        ]
        verified = verifier.verify_claims(claims, [_passage("rag.pdf", long_text, 0)])
        assert verified[0].label == "SUPPORTED"
        assert verified[0].entailment_score == pytest.approx(0.96)
        assert verified[0].citation_valid is True
        assert "parametric seq2seq" in verified[0].supporting_sources[0].snippet

    def test_cited_supported_claim_is_not_overridden_by_other_paper_contrast(self):
        class _TwoPaperNLI(BaseNLIBackend):
            def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
                out = []
                for premise, _ in pairs:
                    if "Lewis RAG" in premise:
                        out.append(NLIProbs(entailment=0.94, neutral=0.05, contradiction=0.01))
                    else:
                        # Contrasting framing in a second paper must not turn cited [1] into CONTRADICTED
                        out.append(NLIProbs(entailment=0.01, neutral=0.01, contradiction=0.98))
                return out

        verifier = ClaimVerifier(nli_backend=_TwoPaperNLI())
        p1 = _passage("rag.pdf", "Lewis RAG combines parametric and non-parametric memory.", 0)
        p2 = _passage("self_rag.pdf", "Unlike static RAG, Self-RAG reflects on tokens.", 1)
        claim = ExtractedClaim(
            claim_id=1,
            claim_text="RAG combines parametric and non-parametric memory.",
            cited_ids=[1],
        )

        verified = verifier.verify_claims([claim], [p1, p2])
        assert verified[0].label == "SUPPORTED"
        assert verified[0].citation_valid is True
        assert [s.citation_id for s in verified[0].supporting_sources] == [1]
        assert [s.citation_id for s in verified[0].contradicting_sources] == [2]

    def test_supporting_passage_with_noisy_figure_window_is_not_marked_contradicting(self):
        noisy_passage = (
            "Figure 1 diagram: The Divine Comedy (x) Barack Obama was born in Hawaii. "
            "Earlier approaches lacked parametric retrieval flexibility. "
            "We build RAG models where parametric memory is a pre-trained seq2seq model. "
            "The non-parametric memory is a dense vector index of Wikipedia."
        )

        class _NoisyFigureNLI(BaseNLIBackend):
            def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
                out = []
                for premise, _ in pairs:
                    if "Barack Obama" in premise:
                        out.append(NLIProbs(entailment=0.00, neutral=0.01, contradiction=0.99))
                    elif "seq2seq" in premise:
                        out.append(NLIProbs(entailment=0.98, neutral=0.01, contradiction=0.01))
                    else:
                        out.append(NLIProbs(entailment=0.10, neutral=0.85, contradiction=0.05))
                return out

        verifier = ClaimVerifier(nli_backend=_NoisyFigureNLI())
        claim = ExtractedClaim(
            claim_id=1,
            claim_text="RAG uses a pre-trained seq2seq model as parametric memory.",
            cited_ids=[1],
        )
        verified = verifier.verify_claims([claim], [_passage("rag.pdf", noisy_passage, 0)])
        assert verified[0].label == "SUPPORTED"
        assert verified[0].contradicting_sources == []
        assert verified[0].contradiction_score == pytest.approx(0.0)
        assert [s.citation_id for s in verified[0].supporting_sources] == [1]
