"""
tests/integration/test_decision_api.py

API integration tests for Phase 6 endpoint POST /api/decision/run and /health.
"""
from __future__ import annotations

import fitz
import pytest
from fastapi.testclient import TestClient

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_esm_model,
    get_evidence_evaluator,
    get_hybrid_retriever,
)
from api.main import app
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.retrieval.hybrid_retriever import HybridRetriever
from tests.integration.test_retrieval_api import (
    _InMemoryBM25Stub,
    _InMemorySemanticStub,
    _StubReranker,
)


class _StubNLI(BaseNLIBackend):
    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        return [NLIProbs(entailment=0.80, neutral=0.15, contradiction=0.05) for _ in pairs]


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
    fresh_evaluator = EvidenceEvaluator(nli_backend=_StubNLI())
    fresh_esm = EvidenceSufficiencyModel()

    app.dependency_overrides[get_document_store] = lambda: fresh_store
    app.dependency_overrides[get_hybrid_retriever] = lambda: fresh_retriever
    app.dependency_overrides[get_evidence_evaluator] = lambda: fresh_evaluator
    app.dependency_overrides[get_esm_model] = lambda: fresh_esm
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestDecisionAPI:
    def test_health_reports_phase_6_active(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == "0.6.0"
        assert data["components_active"]["adaptive_decision"] is True

    def test_decision_requires_uploaded_documents(self, client: TestClient):
        resp = client.post("/api/decision/run", json={"query": "evidence sufficiency"})
        assert resp.status_code == 400

    def test_decision_run_returns_trace_and_final_decision(self, client: TestClient):
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
        )
        assert upload.status_code == 201

        resp = client.post(
            "/api/decision/run",
            json={
                "query": "How does Evidence Sufficiency Modeling evaluate relevance and coverage?",
                "max_iterations": 2,
                "top_k_per_iteration": 3,
                "strategy": "gated",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["final_decision"] in ("ANSWER", "ABSTAIN")
        assert body["iterations_executed"] >= 1
        assert len(body["decision_trace"]) == body["iterations_executed"]
        assert body["total_selected_passages"] >= 1
        assert body["final_esm"]["strategy"] == "gated"
