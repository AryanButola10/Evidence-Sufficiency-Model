"""
tests/integration/test_documents_api.py

API integration tests for health and Phase 2 document endpoints.
Overrides get_document_store with a fresh InMemoryDocumentStore per test.
"""
from __future__ import annotations

import fitz
import pytest
from fastapi.testclient import TestClient

from api.dependencies import InMemoryDocumentStore, get_document_store
from api.main import app


def _build_sample_pdf(num_sentences: int = 12) -> bytes:
    """Generate a valid in-memory PDF with enough words for default chunking (min 30 words)."""
    doc = fitz.open()
    page = doc.new_page()
    text = " ".join(
        f"Sentence {i} explains how evidence sufficiency evaluates relevance and entailment."
        for i in range(1, num_sentences + 1)
    )
    # Use insert_textbox so text wraps within page margins instead of clipping off the right edge.
    page.insert_textbox(fitz.Rect(72, 72, 540, 720), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture
def client():
    fresh_store = InMemoryDocumentStore()
    app.dependency_overrides[get_document_store] = lambda: fresh_store
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_reports_phase_2_active(self, client: TestClient):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["components_active"]["document_processing"] is True


class TestDocumentsAPI:
    """Tests for /api/documents upload, listing, and chunk retrieval."""

    def test_list_documents_initially_empty(self, client: TestClient):
        resp = client.get("/api/documents")
        assert resp.status_code == 200
        assert resp.json() == {"total_documents": 0, "documents": []}

    def test_upload_list_and_get_chunks_flow(self, client: TestClient):
        pdf_bytes = _build_sample_pdf()

        upload_resp = client.post(
            "/api/documents/upload",
            files={"file": ("evidence.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201
        uploaded = upload_resp.json()
        assert uploaded["document_name"] == "evidence.pdf"
        assert uploaded["total_pages"] == 1
        assert uploaded["total_chunks"] >= 1
        assert uploaded["total_words"] >= 30
        assert uploaded["avg_words_per_chunk"] > 0

        doc_id = uploaded["document_id"]

        list_resp = client.get("/api/documents")
        assert list_resp.status_code == 200
        listed = list_resp.json()
        assert listed["total_documents"] == 1
        assert listed["documents"][0]["document_id"] == doc_id

        chunks_resp = client.get(f"/api/documents/{doc_id}/chunks")
        assert chunks_resp.status_code == 200
        chunks_data = chunks_resp.json()
        assert chunks_data["document_id"] == doc_id
        assert chunks_data["total_chunks"] == uploaded["total_chunks"]
        assert len(chunks_data["chunks"]) == uploaded["total_chunks"]
        assert chunks_data["chunks"][0]["page_number"] == 1

    def test_upload_rejects_non_pdf_file(self, client: TestClient):
        resp = client.post(
            "/api/documents/upload",
            files={"file": ("notes.txt", b"plain text", "text/plain")},
        )
        assert resp.status_code == 400
        assert "Only PDF files" in resp.json()["detail"]

    def test_upload_rejects_empty_pdf_file(self, client: TestClient):
        resp = client.post(
            "/api/documents/upload",
            files={"file": ("empty.pdf", b"", "application/pdf")},
        )
        assert resp.status_code == 400
        assert "empty" in resp.json()["detail"].lower()

    def test_upload_rejects_corrupted_pdf_with_422(self, client: TestClient):
        resp = client.post(
            "/api/documents/upload",
            files={"file": ("bad.pdf", b"not-a-pdf", "application/pdf")},
        )
        assert resp.status_code == 422

    def test_get_chunks_unknown_document_returns_404(self, client: TestClient):
        resp = client.get("/api/documents/non-existent-id/chunks")
        assert resp.status_code == 404
