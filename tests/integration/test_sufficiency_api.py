"""
tests/integration/test_sufficiency_api.py

API integration tests for Phase 5 endpoint POST /api/sufficiency/evaluate and /health.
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
        return [NLIProbs(entailment=0.72, neutral=0.22, contradiction=0.06) for _ in pairs]


def _sample_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    text = " ".join(
        f"Sentence {i} explains how Evidence Sufficiency Modeling evaluates relevance, reliability, and coverage."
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


class TestSufficiencyAPI:
    def test_health_reports_phase_5_active(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == "0.5.0"
        assert data["components_active"]["evidence_sufficiency_model"] is True

    def test_sufficiency_requires_uploaded_documents(self, client: TestClient):
        resp = client.post("/api/sufficiency/evaluate", json={"query": "evidence sufficiency"})
        assert resp.status_code == 400

    def test_upload_and_evaluate_sufficiency_with_strategy_and_ablation(self, client: TestClient):
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
        )
        assert upload.status_code == 201

        resp = client.post(
            "/api/sufficiency/evaluate",
            json={
                "query": "How does Evidence Sufficiency Modeling evaluate relevance and coverage?",
                "top_k": 3,
                "strategy": "gated",
                "disabled_signals": ["entailment"],
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        esm = body["esm"]
        assert esm["strategy"] == "gated"
        assert esm["disabled_signals"] == ["entailment"]
        assert esm["recommended_action"] in ("ANSWER", "RETRIEVE_MORE", "ABSTAIN")
        assert 0.0 <= esm["sufficiency_score"] <= 1.0
        assert 0.0 <= esm["confidence"] <= 1.0
        assert len(esm["signal_contributions"]) == 5
        assert body["evidence"]["total_passages_evaluated"] >= 1

    def test_disabling_all_signals_returns_422_instead_of_500(self, client: TestClient):
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
        )
        assert upload.status_code == 201

        resp = client.post(
            "/api/sufficiency/evaluate",
            json={
                "query": "How does Evidence Sufficiency Modeling work?",
                "disabled_signals": [
                    "relevance",
                    "entailment",
                    "contradiction",
                    "source_reliability",
                    "coverage",
                ],
            },
        )
        assert resp.status_code == 422
        assert "positive weight" in resp.json()["detail"]
