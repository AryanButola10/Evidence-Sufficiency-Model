"""
tests/integration/test_evidence_api.py

API integration tests for Phase 4 endpoint POST /api/evidence/evaluate and /health.
"""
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


class _StubNLI(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        return [NLIProbs(entailment=0.76, neutral=0.18, contradiction=0.06) for _ in pairs]


def _sample_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    text = " ".join(
        f"Sentence {i} states that Evidence Sufficiency Modeling evaluates relevance, entailment, and coverage."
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
    fresh_evaluator = EvidenceEvaluator(nli_backend=_StubNLI())

    app.dependency_overrides[get_document_store] = lambda: fresh_store
    app.dependency_overrides[get_hybrid_retriever] = lambda: fresh_retriever
    app.dependency_overrides[get_evidence_evaluator] = lambda: fresh_evaluator
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestEvidenceAPI:
    def test_health_reports_phase_4_active(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == "0.4.0"
        assert data["components_active"]["evidence_evaluation"] is True

    def test_evaluate_requires_uploaded_documents(self, client: TestClient):
        resp = client.post("/api/evidence/evaluate", json={"query": "evidence sufficiency"})
        assert resp.status_code == 400

    def test_upload_then_evaluate_returns_all_five_scores(self, client: TestClient):
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
        )
        assert upload.status_code == 201

        resp = client.post(
            "/api/evidence/evaluate",
            json={"query": "Does Evidence Sufficiency Modeling evaluate relevance and coverage?", "top_k": 3},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_passages_evaluated"] >= 1
        assert body["summary"]["max_entailment"] == pytest.approx(0.76)
        assert body["summary"]["collective_coverage"] > 0.0
        scores = body["passage_scores"][0]["scores"]
        for key in ("relevance", "entailment", "contradiction", "source_reliability", "coverage"):
            assert 0.0 <= scores[key] <= 1.0
