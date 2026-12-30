"""
tests/integration/test_query_api.py

API integration tests for Phase 7 endpoint POST /api/query and /health.
"""
from __future__ import annotations

import fitz
import pytest
from fastapi.testclient import TestClient

from api.dependencies import (
    InMemoryDocumentStore,
    get_answer_generator,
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
from src.generation.answer_generator import AnswerGenerator
from src.generation.llm_provider import LLMProvider, LLMResponse
from src.retrieval.hybrid_retriever import HybridRetriever
from tests.integration.test_retrieval_api import (
    _InMemoryBM25Stub,
    _InMemorySemanticStub,
    _StubReranker,
)


class _StubNLI(BaseNLIBackend):
    def __init__(self, entailment: float = 0.85, contradiction: float = 0.05) -> None:
        self.entailment = entailment
        self.contradiction = contradiction

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        return [
            NLIProbs(
                entailment=self.entailment,
                neutral=max(0.0, 1.0 - self.entailment - self.contradiction),
                contradiction=self.contradiction,
            )
            for _ in pairs
        ]


class _StubLLM(LLMProvider):
    def __init__(self, raise_error: Exception | None = None) -> None:
        self.raise_error = raise_error
        self.called = False

    @property
    def provider_name(self) -> str:
        return "stub-ollama"

    @property
    def active_model(self) -> str:
        return "stub-llama"

    def health_check(self) -> bool:
        return self.raise_error is None

    def generate(self, prompt: str, system_prompt: str | None = None, **kwargs) -> LLMResponse:
        self.called = True
        if self.raise_error is not None:
            raise self.raise_error
        return LLMResponse(
            content="Evidence Sufficiency Modeling evaluates relevance and coverage [1].",
            model=self.active_model,
            provider=self.provider_name,
            total_tokens=42,
        )


def _sample_pdf(suffix: str = "") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    text = " ".join(
        f"Sentence {i}{suffix} explains how Evidence Sufficiency Modeling evaluates relevance and coverage."
        for i in range(1, 10)
    )
    page.insert_textbox(fitz.Rect(72, 72, 540, 720), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def make_client():
    def _factory(nli: BaseNLIBackend | None = None, llm: LLMProvider | None = None):
        fresh_store = InMemoryDocumentStore()
        fresh_retriever = HybridRetriever(
            bm25_retriever=_InMemoryBM25Stub(),  # type: ignore[arg-type]
            semantic_retriever=_InMemorySemanticStub(),  # type: ignore[arg-type]
            reranker=_StubReranker(),
        )
        fresh_evaluator = EvidenceEvaluator(nli_backend=nli or _StubNLI())
        fresh_esm = EvidenceSufficiencyModel()
        fresh_gen = AnswerGenerator(llm_provider=llm or _StubLLM())

        app.dependency_overrides[get_document_store] = lambda: fresh_store
        app.dependency_overrides[get_hybrid_retriever] = lambda: fresh_retriever
        app.dependency_overrides[get_evidence_evaluator] = lambda: fresh_evaluator
        app.dependency_overrides[get_esm_model] = lambda: fresh_esm
        app.dependency_overrides[get_answer_generator] = lambda: fresh_gen
        return TestClient(app)

    yield _factory
    app.dependency_overrides.clear()


class TestQueryAPI:
    def test_health_reports_phase_7_active(self, make_client):
        with make_client() as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["components_active"]["answer_generation"] is True
            assert data["components_active"]["claim_verification"] is True

    def test_query_requires_uploaded_documents(self, make_client):
        with make_client() as client:
            resp = client.post("/api/query", json={"query": "What is evidence sufficiency?"})
            assert resp.status_code == 400

    def test_query_answer_flow_returns_grounded_answer_and_citations(self, make_client):
        llm = _StubLLM()
        with make_client(llm=llm) as client:
            assert (
                client.post(
                    "/api/documents/upload",
                    files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
                ).status_code
                == 201
            )

            resp = client.post(
                "/api/query",
                json={
                    "query": "How does Evidence Sufficiency Modeling evaluate relevance and coverage?",
                    "top_k": 3,
                    "strategy": "gated",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["final_decision"] == "ANSWER"
            assert body["answer"]["abstained"] is False
            assert body["answer"]["llm_provider"] == "stub-ollama"
            assert len(body["answer"]["cited_sources"]) == 1
            assert body["answer"]["cited_sources"][0]["citation_id"] == 1
            assert llm.called is True
            assert body["verification"]["total_claims"] == 1
            assert body["verification"]["supported_claims"] == 1
            assert body["verification"]["faithfulness_score"] == 1.0
            assert body["verification"]["overall_verified"] is True

    def test_query_abstain_flow_skips_llm_call(self, make_client):
        llm = _StubLLM()
        # High contradiction forces abstention
        nli = _StubNLI(entailment=0.05, contradiction=0.90)
        with make_client(nli=nli, llm=llm) as client:
            for idx, fname in enumerate(("esm_a.pdf", "esm_b.pdf")):
                assert (
                    client.post(
                        "/api/documents/upload",
                        files={"file": (fname, _sample_pdf(f"_{idx}"), "application/pdf")},
                    ).status_code
                    == 201
                )

            resp = client.post(
                "/api/query",
                json={
                    "query": "How does Evidence Sufficiency Modeling evaluate relevance?",
                    "top_k": 3,
                    "max_iterations": 1,
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["final_decision"] == "ABSTAIN"
            assert body["answer"]["abstained"] is True
            assert llm.called is False
            assert body["verification"]["abstained"] is True
            assert body["verification"]["total_claims"] == 0
            assert body["verification"]["overall_verified"] is True

    def test_offline_llm_returns_503(self, make_client):
        llm = _StubLLM(raise_error=ConnectionError("Ollama daemon is not running."))
        with make_client(llm=llm) as client:
            assert (
                client.post(
                    "/api/documents/upload",
                    files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
                ).status_code
                == 201
            )

            resp = client.post(
                "/api/query",
                json={
                    "query": "How does Evidence Sufficiency Modeling evaluate relevance and coverage?",
                    "top_k": 3,
                },
            )
            assert resp.status_code == 503
            assert "Ollama" in resp.json()["detail"]

    def test_use_eval_model_works_even_after_default_cached_llm(self, make_client, monkeypatch):
        from src.generation.llm_factory import LLMFactory

        dev_llm = _StubLLM()
        eval_llm = _StubLLM()
        monkeypatch.setattr(LLMFactory, "create", staticmethod(lambda: dev_llm))
        monkeypatch.setattr(LLMFactory, "create_for_evaluation", staticmethod(lambda: eval_llm))

        # Use an uninjected AnswerGenerator() like production dependencies.py
        fresh_gen = AnswerGenerator()
        with make_client() as client:
            app.dependency_overrides[get_answer_generator] = lambda: fresh_gen
            assert (
                client.post(
                    "/api/documents/upload",
                    files={"file": ("esm.pdf", _sample_pdf(), "application/pdf")},
                ).status_code
                == 201
            )

            # First call caches dev_llm on fresh_gen._llm
            r1 = client.post(
                "/api/query",
                json={"query": "How does Evidence Sufficiency Modeling evaluate relevance?", "top_k": 3},
            )
            assert r1.status_code == 200
            assert dev_llm.called is True
            assert eval_llm.called is False

            # Second call with use_eval_model=True must still invoke eval_llm
            r2 = client.post(
                "/api/query",
                json={
                    "query": "How does Evidence Sufficiency Modeling evaluate relevance?",
                    "top_k": 3,
                    "use_eval_model": True,
                },
            )
            assert r2.status_code == 200
            assert eval_llm.called is True
