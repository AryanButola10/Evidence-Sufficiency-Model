"""
tests/integration/test_retrieval_api.py

API integration tests for Phase 3 retrieval endpoints (/api/retrieval/*) and /health.
Uses FastAPI TestClient with dependency overrides for isolated testing.
"""
from __future__ import annotations

import fitz
import pytest
from fastapi.testclient import TestClient

from api.dependencies import (
    InMemoryDocumentStore,
    get_document_store,
    get_hybrid_retriever,
)
from api.main import app
from src.document_processing.metadata_manager import DocumentChunk
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedPassage
from src.retrieval.reranker import BaseReranker


class _InMemoryBM25Stub:
    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        added = 0
        for c in chunks:
            if c.chunk_id not in self._chunks:
                self._chunks[c.chunk_id] = c
                added += 1
        return added

    def retrieve(self, query: str, top_k: int = 10, exclude_chunk_ids=None):
        q_words = set(query.lower().split())
        scored = []
        for c in self._chunks.values():
            overlap = len(q_words & set(c.text.lower().split()))
            if overlap > 0:
                scored.append((c, float(overlap)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievedPassage(chunk=c, score=s, rank=i, method="bm25", bm25_score=s)
            for i, (c, s) in enumerate(scored[:top_k], start=1)
        ]


class _InMemorySemanticStub:
    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}

    @property
    def total_chunks(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks.clear()

    def index_chunks(self, chunks: list[DocumentChunk]) -> int:
        added = 0
        for c in chunks:
            if c.chunk_id not in self._chunks:
                self._chunks[c.chunk_id] = c
                added += 1
        return added

    def retrieve(self, query: str, top_k: int = 10, exclude_chunk_ids=None):
        chunks = list(self._chunks.values())[:top_k]
        return [
            RetrievedPassage(chunk=c, score=0.85, rank=i, method="semantic", semantic_score=0.85)
            for i, c in enumerate(chunks, start=1)
        ]


class _StubReranker(BaseReranker):
    def rerank(self, query: str, passages: list[RetrievedPassage], top_k=None):
        reranked = [
            RetrievedPassage(
                chunk=p.chunk,
                score=0.9,
                rank=i,
                method="reranked",
                bm25_score=p.bm25_score,
                semantic_score=p.semantic_score,
                rrf_score=p.rrf_score,
                rerank_score=0.9,
            )
            for i, p in enumerate(passages[:top_k], start=1)
        ]
        return reranked


def _make_pdf() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    text = " ".join(
        f"Sentence {i} discusses evidence sufficiency scoring, hybrid retrieval, and citation provenance."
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
    app.dependency_overrides[get_document_store] = lambda: fresh_store
    app.dependency_overrides[get_hybrid_retriever] = lambda: fresh_retriever
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestRetrievalAPI:
    """Integration tests for /health and /api/retrieval/* endpoints."""

    def test_health_reports_phase_3_active(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["version"] == "0.3.0"
        assert data["components_active"]["hybrid_retrieval"] is True

    def test_index_and_search_require_documents_first(self, client: TestClient):
        assert client.post("/api/retrieval/index").status_code == 400
        assert (
            client.post("/api/retrieval/search", json={"query": "evidence sufficiency"}).status_code
            == 400
        )

    def test_upload_index_search_and_stats_flow(self, client: TestClient):
        upload_resp = client.post(
            "/api/documents/upload",
            files={"file": ("rag.pdf", _make_pdf(), "application/pdf")},
        )
        assert upload_resp.status_code == 201
        total_chunks = upload_resp.json()["total_chunks"]

        index_resp = client.post("/api/retrieval/index")
        assert index_resp.status_code == 200
        assert index_resp.json()["total_store_chunks"] == total_chunks
        assert index_resp.json()["bm25_added"] == total_chunks

        stats_resp = client.get("/api/retrieval/stats")
        assert stats_resp.status_code == 200
        assert stats_resp.json()["bm25_indexed_chunks"] == total_chunks
        assert stats_resp.json()["semantic_indexed_chunks"] == total_chunks

        search_resp = client.post(
            "/api/retrieval/search",
            json={"query": "evidence sufficiency", "top_k": 3, "mode": "hybrid"},
        )
        assert search_resp.status_code == 200
        body = search_resp.json()
        assert body["total_returned"] >= 1
        assert body["passages"][0]["method"] == "reranked"
        assert body["diagnostics"]["reranked_candidates"] >= 1
