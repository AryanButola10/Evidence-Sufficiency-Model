"""
src/verification/models.py

Structured output models for Phase 8 Claim-Level Verification and Provenance.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ClaimSupportLabel = Literal["SUPPORTED", "CONTRADICTED", "INSUFFICIENT"]


@dataclass
class ExtractedClaim:
    """Atomic factual claim decomposed from a generated answer."""

    claim_id: int
    claim_text: str
    cited_ids: list[int] = field(default_factory=list)
    source_sentence: str = ""

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "cited_ids": list(self.cited_ids),
            "source_sentence": self.source_sentence,
        }


@dataclass
class ClaimEvidenceMatch:
    """NLI verification score linking a single claim to one retrieved passage."""

    citation_id: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    snippet: str
    entailment_score: float
    neutral_score: float
    contradiction_score: float
    was_cited: bool
    supports_claim: bool
    contradicts_claim: bool

    def to_dict(self) -> dict:
        return {
            "citation_id": self.citation_id,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_name": self.document_name,
            "page_number": self.page_number,
            "snippet": self.snippet,
            "entailment_score": round(self.entailment_score, 4),
            "neutral_score": round(self.neutral_score, 4),
            "contradiction_score": round(self.contradiction_score, 4),
            "was_cited": self.was_cited,
            "supports_claim": self.supports_claim,
            "contradicts_claim": self.contradicts_claim,
        }


@dataclass
class VerifiedClaim:
    """Verification verdict for a single factual claim against retrieved evidence."""

    claim_id: int
    claim_text: str
    label: ClaimSupportLabel
    confidence: float
    entailment_score: float
    contradiction_score: float
    cited_ids: list[int] = field(default_factory=list)
    citation_valid: bool = False
    supporting_sources: list[ClaimEvidenceMatch] = field(default_factory=list)
    contradicting_sources: list[ClaimEvidenceMatch] = field(default_factory=list)
    best_source: ClaimEvidenceMatch | None = None

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "entailment_score": round(self.entailment_score, 4),
            "contradiction_score": round(self.contradiction_score, 4),
            "cited_ids": list(self.cited_ids),
            "citation_valid": self.citation_valid,
            "supporting_sources": [s.to_dict() for s in self.supporting_sources],
            "contradicting_sources": [s.to_dict() for s in self.contradicting_sources],
            "best_source": self.best_source.to_dict() if self.best_source else None,
        }


@dataclass
class ProvenanceEntry:
    """Provenance and citation-audit record mapping one claim to source documents."""

    claim_id: int
    claim_text: str
    label: ClaimSupportLabel
    cited_ids: list[int] = field(default_factory=list)
    verified_citation_ids: list[int] = field(default_factory=list)
    missing_citations: list[int] = field(default_factory=list)
    suggested_citations: list[int] = field(default_factory=list)
    sources: list[ClaimEvidenceMatch] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "label": self.label,
            "cited_ids": list(self.cited_ids),
            "verified_citation_ids": list(self.verified_citation_ids),
            "missing_citations": list(self.missing_citations),
            "suggested_citations": list(self.suggested_citations),
            "sources": [s.to_dict() for s in self.sources],
        }


@dataclass
class VerificationResult:
    """Complete claim-level verification and provenance report for one answer."""

    query: str
    abstained: bool
    claims: list[VerifiedClaim] = field(default_factory=list)
    provenance: list[ProvenanceEntry] = field(default_factory=list)
    total_claims: int = 0
    supported_claims: int = 0
    contradicted_claims: int = 0
    insufficient_claims: int = 0
    faithfulness_score: float = 1.0
    hallucination_rate: float = 0.0
    citation_precision: float = 1.0
    overall_verified: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "abstained": self.abstained,
            "claims": [c.to_dict() for c in self.claims],
            "provenance": [p.to_dict() for p in self.provenance],
            "total_claims": self.total_claims,
            "supported_claims": self.supported_claims,
            "contradicted_claims": self.contradicted_claims,
            "insufficient_claims": self.insufficient_claims,
            "faithfulness_score": round(self.faithfulness_score, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "citation_precision": round(self.citation_precision, 4),
            "overall_verified": self.overall_verified,
            "notes": list(self.notes),
        }
