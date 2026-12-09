"""
tests/unit/test_chunker.py

Unit tests for DocumentChunk, ProcessedDocument, and SentenceAwareChunker (Phase 2).
"""
from __future__ import annotations

from src.document_processing.chunker import ChunkingConfig, SentenceAwareChunker
from src.document_processing.metadata_manager import DocumentChunk, ProcessedDocument


class TestMetadataModels:
    """Tests for DocumentChunk and ProcessedDocument data models."""

    def test_document_chunk_create_populates_id_and_word_count(self):
        chunk = DocumentChunk.create(
            document_id="doc-1",
            document_name="sample.pdf",
            chunk_index=0,
            text="Evidence sufficiency depends on multiple quality signals.",
            page_number=2,
            start_char=10,
            end_char=67,
            source_metadata={"domain": "arxiv.org"},
        )

        assert chunk.chunk_id
        assert chunk.word_count == 7
        assert chunk.page_number == 2
        assert chunk.to_dict()["source_metadata"] == {"domain": "arxiv.org"}
        assert "sample.pdf" in repr(chunk)

    def test_processed_document_from_chunks_aggregates_stats(self):
        chunks = [
            DocumentChunk.create("doc-1", "a.pdf", 0, "One two three four."),
            DocumentChunk.create("doc-1", "a.pdf", 1, "Five six seven."),
        ]
        doc = ProcessedDocument.from_chunks(
            document_id="doc-1",
            document_name="a.pdf",
            chunks=chunks,
            total_pages=3,
        )

        assert doc.total_pages == 3
        assert doc.total_chunks == 2
        assert doc.total_words == 7
        assert doc.to_summary_dict()["total_chunks"] == 2


class TestSentenceAwareChunker:
    """Tests for sentence-boundary preservation, overlap, and multi-page chunking."""

    def test_empty_text_returns_no_chunks(self):
        chunker = SentenceAwareChunker()
        assert chunker.chunk_document("", "doc-1", "empty.pdf") == []
        assert chunker.chunk_document("   \n ", "doc-1", "empty.pdf") == []

    def test_filters_chunks_below_min_chunk_size(self):
        chunker = SentenceAwareChunker(
            ChunkingConfig(chunk_size=50, overlap_size=10, min_chunk_size=20)
        )
        short_text = "This short text only has eight words."
        assert chunker.chunk_document(short_text, "doc-1", "short.pdf") == []

    def test_preserves_sentence_boundaries_and_overlap(self):
        sentences = [
            f"Sentence number {i} provides verifiable evidence for claim evaluation."
            for i in range(1, 9)
        ]
        text = " ".join(sentences)

        chunker = SentenceAwareChunker(
            ChunkingConfig(chunk_size=22, overlap_size=10, min_chunk_size=5)
        )
        chunks = chunker.chunk_document(
            text=text,
            document_id="doc-1",
            document_name="paper.pdf",
            page_number=1,
            source_metadata={"topic": "rag"},
        )

        assert len(chunks) >= 2
        for idx, chunk in enumerate(chunks):
            assert chunk.chunk_index == idx
            assert chunk.page_number == 1
            assert chunk.start_char < chunk.end_char
            assert chunk.word_count == len(chunk.text.split())
            assert chunk.source_metadata == {"topic": "rag"}
            assert chunk.text.endswith(".")

        # Overlap means the end of chunk 0 shares at least one sentence with chunk 1
        first_sentences = {s.strip(" .") for s in chunks[0].text.split(". ") if s.strip()}
        second_sentences = {s.strip(" .") for s in chunks[1].text.split(". ") if s.strip()}
        assert first_sentences & second_sentences

    def test_chunk_pages_merges_short_pages_and_tracks_offsets(self):
        chunker = SentenceAwareChunker(
            ChunkingConfig(chunk_size=40, overlap_size=8, min_chunk_size=15)
        )
        long_page = " ".join(
            f"Detailed sentence {i} discusses evidence sufficiency scoring across passages."
            for i in range(1, 7)
        )
        pages = [
            (1, "Chapter One."),  # Short page (< 15 words) -> merges into page 2
            (2, long_page),
        ]

        chunks = chunker.chunk_pages(
            pages=pages,
            document_id="doc-2",
            document_name="report.pdf",
        )

        assert len(chunks) >= 1
        assert chunks[0].page_number == 1
        assert "Chapter One." in chunks[0].text
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
