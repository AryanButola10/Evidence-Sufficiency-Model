"""
src/generation/models.py

Structured output models for Phase 7 Grounded Answer Generation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

DecisionLabel = Literal["ANSWER", "ABSTAIN"]


@dataclass
class CitationRef:
    """Reference linking an inline `[N]` citation to a retrieved DocumentChunk."""

    citation_id: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    snippet: str

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "snippet": self.snippet,
        }


@dataclass
class GeneratedAnswer:
    """Grounded response (or safe abstention) produced after Phase 6 decision."""

    query: str
    decision: DecisionLabel
    answer_text: str
    abstained: bool
    cited_sources: list[CitationRef] = field(default_factory=list)
    available_sources: list[CitationRef] = field(default_factory=list)
    invalid_citation_ids: list[int] = field(default_factory=list)
    llm_provider: str | None = None
    model: str | None = None
    total_tokens: int = 0

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "decision": self.decision,
            "answer_text": self.answer_text,
            "abstained": self.abstained,
            "cited_sources": [c.to_dict() for c in self.cited_sources],
            "available_sources": [c.to_dict() for c in self.available_sources],
            "invalid_citation_ids": self.invalid_citation_ids,
            "llm_provider": self.llm_provider,
            "model": self.model,
            "total_tokens": self.total_tokens,
        }
