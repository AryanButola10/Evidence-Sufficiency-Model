"""Unit tests for Phase 8 ProvenanceMapper."""
from __future__ import annotations

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.generation.models import CitationRef, GeneratedAnswer
from src.retrieval.models import RetrievedPassage
from src.verification.claim_verifier import ClaimVerifier
from src.verification.provenance_mapper import ProvenanceMapper


class _ProvenanceMockNLI(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        out: list[NLIProbs] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            if "nolan" in p and "directed by christopher nolan" in h:
                out.append(NLIProbs(entailment=0.92, neutral=0.06, contradiction=0.02))
            elif "british" in p and "british" in h:
                out.append(NLIProbs(entailment=0.89, neutral=0.08, contradiction=0.03))
            elif "mars" in h:
                out.append(NLIProbs(entailment=0.03, neutral=0.93, contradiction=0.04))
            else:
                out.append(NLIProbs(entailment=0.05, neutral=0.90, contradiction=0.05))
        return out


def _passages() -> list[RetrievedPassage]:
    c1 = DocumentChunk.create(
        "d1",
        "wiki_inception.pdf",
        0,
        "Inception was directed by Christopher Nolan.",
        page_number=1,
    )
    c2 = DocumentChunk.create(
        "d2",
        "wiki_nolan.pdf",
        0,
        "Christopher Nolan holds British and American citizenship.",
        page_number=2,
    )
    return [
        RetrievedPassage(chunk=c1, score=0.91, rank=1, method="reranked"),
        RetrievedPassage(chunk=c2, score=0.87, rank=2, method="reranked"),
    ]


class TestProvenanceMapper:
    def test_verify_text_rejects_empty_query(self):
        mapper = ProvenanceMapper(claim_verifier=ClaimVerifier(nli_backend=_ProvenanceMockNLI()))
        with pytest.raises(ValueError, match="non-empty"):
            mapper.verify_text("   ", "Some answer [1].", _passages())

    def test_verify_answer_abstained_passes_cleanly_without_nli(self):
        nli = _ProvenanceMockNLI()
        mapper = ProvenanceMapper(claim_verifier=ClaimVerifier(nli_backend=nli))
        abstained_ans = GeneratedAnswer(
            query="When was Alpha Lab founded?",
            decision="ABSTAIN",
            answer_text="I cannot provide a reliable factual answer due to conflicting evidence.",
            abstained=True,
            available_sources=[
                CitationRef(1, "c1", "d1", "doc.pdf", 1, "snippet"),
            ],
        )
        res = mapper.verify_answer(abstained_ans, _passages())
        assert res.abstained is True
        assert res.total_claims == 0
        assert res.faithfulness_score == 1.0
        assert res.hallucination_rate == 0.0
        assert res.overall_verified is True

    def test_verify_text_audits_citations_and_suggests_missing_sources(self):
        mapper = ProvenanceMapper(claim_verifier=ClaimVerifier(nli_backend=_ProvenanceMockNLI()))
        passages = _passages()
        answer = (
            "Inception was directed by Christopher Nolan [1]. "
            "Christopher Nolan holds British citizenship. "
            "Christopher Nolan filmed scenes on Mars [2]."
        )
        res = mapper.verify_text("Tell me about Inception.", answer, passages)

        assert res.total_claims == 3
        assert res.supported_claims == 2
        assert res.insufficient_claims == 1
        assert res.contradicted_claims == 0
        assert res.faithfulness_score == pytest.approx(2 / 3)
        assert res.hallucination_rate == pytest.approx(1 / 3)
        # Inline citations: [1] valid (1/2), [2] invalid for Mars claim (0/1) => 1 / 2 = 0.5
        assert res.citation_precision == pytest.approx(0.5)
        assert res.overall_verified is False

        # Claim 2 was uncited but entailed by passage 2 -> suggested_citations == [2]
        assert res.provenance[1].cited_ids == []
        assert res.provenance[1].suggested_citations == [2]
        # Claim 3 cited [2] falsely -> missing_citations == [2]
        assert res.provenance[2].missing_citations == [2]

    def test_uncited_factual_claims_yield_zero_citation_precision(self):
        mapper = ProvenanceMapper(claim_verifier=ClaimVerifier(nli_backend=_ProvenanceMockNLI()))
        res = mapper.verify_text(
            "Who directed Inception?",
            "Inception was directed by Christopher Nolan.",
            _passages(),
        )
        assert res.supported_claims == 1
        assert res.citation_precision == pytest.approx(0.0)
        assert 1 in res.provenance[0].suggested_citations
