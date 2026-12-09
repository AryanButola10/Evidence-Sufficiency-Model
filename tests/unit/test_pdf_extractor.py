"""
tests/unit/test_pdf_extractor.py

Unit tests for PyMuPDF-based PDF extraction (Phase 2).
Uses synthetic in-memory PDFs generated with fitz so no external binary files are required.
"""
from __future__ import annotations

import fitz
import pytest

from src.document_processing.chunker import ChunkingConfig
from src.document_processing.pdf_extractor import PDFExtractor


def make_pdf_bytes(pages_text: list[str], password: str | None = None) -> bytes:
    """Create an in-memory PDF from a list of per-page text strings."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_textbox(fitz.Rect(72, 72, 540, 720), text)

    if password:
        pdf_bytes = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw="owner-secret",
        )
    else:
        pdf_bytes = doc.tobytes()

    doc.close()
    return pdf_bytes


class TestPDFExtractor:
    """Tests for PDFExtractor.process_pdf and PDFExtractor.process_pdf_file."""

    def test_extracts_multipage_pdf_into_chunks(self):
        page1 = " ".join(
            f"Page one sentence {i} describes hybrid retrieval with BM25 and dense vectors."
            for i in range(1, 5)
        )
        page2 = " ".join(
            f"Page two sentence {i} explains evidence sufficiency modeling and abstention."
            for i in range(1, 5)
        )
        pdf_bytes = make_pdf_bytes([page1, page2])

        extractor = PDFExtractor(
            ChunkingConfig(chunk_size=60, overlap_size=10, min_chunk_size=10)
        )
        result = extractor.process_pdf(
            pdf_bytes=pdf_bytes,
            filename="research.pdf",
            source_metadata={"author": "Aryan"},
        )

        assert result.document_name == "research.pdf"
        assert result.total_pages == 2
        assert result.total_chunks >= 2
        assert result.total_words > 0
        assert all(c.document_id == result.document_id for c in result.chunks)
        assert all(c.source_metadata.get("author") == "Aryan" for c in result.chunks)
        assert {c.page_number for c in result.chunks} == {1, 2}

    def test_corrupted_pdf_raises_value_error(self):
        extractor = PDFExtractor()
        with pytest.raises(ValueError, match="Cannot open PDF"):
            extractor.process_pdf(b"not-a-valid-pdf", "corrupt.pdf")

    def test_encrypted_pdf_raises_value_error(self):
        pdf_bytes = make_pdf_bytes(["Protected content with enough words."], password="secret")
        extractor = PDFExtractor()
        with pytest.raises(ValueError, match="password-protected"):
            extractor.process_pdf(pdf_bytes, "locked.pdf")

    def test_blank_pdf_without_text_raises_runtime_error(self):
        pdf_bytes = make_pdf_bytes([""])
        extractor = PDFExtractor()
        with pytest.raises(RuntimeError, match="No text could be extracted"):
            extractor.process_pdf(pdf_bytes, "blank.pdf")

    def test_process_pdf_file_success_and_validation(self, tmp_path):
        extractor = PDFExtractor(
            ChunkingConfig(chunk_size=60, overlap_size=10, min_chunk_size=10)
        )

        with pytest.raises(FileNotFoundError):
            extractor.process_pdf_file(tmp_path / "missing.pdf")

        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("hello")
        with pytest.raises(ValueError, match="not a PDF"):
            extractor.process_pdf_file(txt_file)

        pdf_file = tmp_path / "valid.pdf"
        text = " ".join(
            f"Sentence {i} contains enough words to pass the minimum chunk threshold."
            for i in range(1, 5)
        )
        pdf_file.write_bytes(make_pdf_bytes([text]))

        result = extractor.process_pdf_file(pdf_file)
        assert result.document_name == "valid.pdf"
        assert result.total_chunks >= 1
