"""API integration tests for Phase 8 endpoint POST /api/verification/verify and /health."""
from __future__ import annotations

import fitz
import pytest
from fastapi.testclient import TestClient

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_evidence_evaluator,
    get_hybrid_retriever,
)
from api.main import app
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.retrieval.hybrid_retriever import HybridRetriever
from tests.integration.test_retrieval_api import (
    _InMemoryBM25Stub,
    _InMemorySemanticStub,
    _StubReranker,
)


class _VerificationStubNLI(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        out: list[NLIProbs] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            if "unsupported" in h or "mars" in h:
                out.append(NLIProbs(entailment=0.05, neutral=0.90, contradiction=0.05))
            elif "relevance and coverage" in p and "relevance and coverage" in h:
                out.append(NLIProbs(entailment=0.91, neutral=0.07, contradiction=0.02))
            else:
                out.append(NLIProbs(entailment=0.88, neutral=0.09, contradiction=0.03))
        return out


def _sample_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    text = " ".join(
        f"Sentence {i} explains how Evidence Sufficiency Modeling evaluates relevance and coverage."
        for i in range(1, 10)
    )
    page.insert_textbox(fitz.Rect(72, 72, 540, 720), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def client():
    fresh_store = InMemoryDocumentStore()
    fresh_retriever = HybridRetriever(
        bm25_retriever=_InMemoryBM25Stub(),  # type: ignore[arg-type]
        semantic_retriever=_InMemorySemanticStub(),  # type: ignore[arg-type]
        reranker=_StubReranker(),
    )
    fresh_evaluator = EvidenceEvaluator(nli_backend=_VerificationStubNLI())

    app.dependency_overrides[get_document_store] = lambda: fresh_store
    app.dependency_overrides[get_hybrid_retriever] = lambda: fresh_retriever
    app.dependency_overrides[get_evidence_evaluator] = lambda: fresh_evaluator
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestVerificationAPI:
    def test_health_reports_phase_8_active(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == "0.8.0"
        assert data["components_active"]["claim_verification"] is True

    def test_verify_with_explicit_passages_flags_hallucination(self, client: TestClient):
        resp = client.post(
            "/api/verification/verify",
            json={
                "query": "What does ESM evaluate?",
                "answer_text": (
                    "Evidence Sufficiency Modeling evaluates relevance and coverage [1]. "
                    "It also runs spacecraft trajectories on Mars [1]."
                ),
                "passages": [
                    {
                        "text": "Evidence Sufficiency Modeling evaluates relevance and coverage.",
                        "document_name": "esm_paper.pdf",
                        "page_number": 3,
                    }
                ],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_claims"] == 2
        assert body["supported_claims"] == 1
        assert body["insufficient_claims"] == 1
        assert body["faithfulness_score"] == pytest.approx(0.5)
        assert body["hallucination_rate"] == pytest.approx(0.5)
        assert body["overall_verified"] is False
        assert body["provenance"][0]["verified_citation_ids"] == [1]
        assert body["provenance"][1]["missing_citations"] == [1]

    def test_verify_against_uploaded_store_when_passages_omitted(self, client: TestClient):
        # Empty store returns 400 when passages omitted
        r_empty = client.post(
            "/api/verification/verify",
            json={"query": "What is ESM?", "answer_text": "ESM evaluates relevance [1]."},
        )
        assert r_empty.status_code == 400

        # Upload PDF then verify against retrieved chunks
        assert (
            client.post(
                "/api/documents/upload",
                files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
            ).status_code
            == 201
        )
        resp = client.post(
            "/api/verification/verify",
            json={
                "query": "How does Evidence Sufficiency Modeling evaluate relevance and coverage?",
                "answer_text": "Evidence Sufficiency Modeling evaluates relevance and coverage [1].",
                "top_k": 2,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_claims"] == 1
        assert body["supported_claims"] == 1
        assert body["overall_verified"] is True
