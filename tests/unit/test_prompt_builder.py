"""
tests/unit/test_prompt_builder.py

Unit tests for GroundedPromptBuilder (Phase 7).
"""
from __future__ import annotations

import pytest

from src.document_processing.metadata_manager import DocumentChunk
from src.generation.prompt_builder import GroundedPromptBuilder
from src.retrieval.models import RetrievedPassage


def _passage(doc_name: str, page: int | None, text: str) -> RetrievedPassage:
    chunk = DocumentChunk.create(
        document_id="doc-1",
        document_name=doc_name,
        chunk_index=0,
        text=text,
        page_number=page,
    )
    return RetrievedPassage(chunk=chunk, score=0.9, rank=1, method="reranked")


class TestGroundedPromptBuilder:
    def test_builds_numbered_sources_and_citation_map(self):
        builder = GroundedPromptBuilder()
        p1 = _passage("paper_a.pdf", 3, "BGE-M3 produces 1024-dimensional dense vectors.")
        p2 = _passage("notes_b.pdf", None, "Reciprocal Rank Fusion uses k=60.")

        sys_prompt, user_prompt, refs = builder.build(
            query="How does retrieval work?",
            passages=[p1, p2],
            uncovered_aspects=["qdrant"],
            has_conflict=True,
        )

        assert "ONLY on the provided numbered evidence passages" in sys_prompt
        assert "[1] Source: paper_a.pdf (page 3)" in user_prompt
        assert "[2] Source: notes_b.pdf (page N/A)" in user_prompt
        assert "qdrant" in user_prompt
        assert "discrepancies transparently" in user_prompt
        assert len(refs) == 2
        assert refs[0].citation_id == 1
        assert refs[0].document_name == "paper_a.pdf"
        assert refs[1].page_number is None

    def test_validates_non_empty_query_and_passages(self):
        builder = GroundedPromptBuilder()
        p = _passage("a.pdf", 1, "Evidence text.")
        with pytest.raises(ValueError, match="non-empty"):
            builder.build("   ", [p])
        with pytest.raises(ValueError, match="At least one passage"):
            builder.build("Valid question?", [])
