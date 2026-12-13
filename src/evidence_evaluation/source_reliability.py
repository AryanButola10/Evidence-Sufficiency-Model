"""
src/evidence_evaluation/source_reliability.py

Dimension 4 of Evidence Evaluation: Heuristic Source Reliability.

Produces an interpretable trust score in [0.0, 1.0] from chunk source metadata
and document identifiers. Supports explicit metadata overrides so Phase 10
controlled reliability perturbation experiments can inject low/high-trust
sources cleanly.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.document_processing.metadata_manager import DocumentChunk

_HIGH_TRUST_MARKERS = (
    ".gov",
    ".edu",
    "arxiv.org",
    "pubmed",
    "ncbi.nlm.nih.gov",
    "doi.org",
    "ieee.org",
    "acm.org",
    "nature.com",
    "who.int",
    "wikipedia",
    "peer_reviewed",
    "official",
    "encyclopedia",
)

_LOW_TRUST_MARKERS = (
    "unverified",
    "rumor",
    "blog",
    "forum",
    "social_media",
    "reddit",
    "twitter",
    "anonymous",
    "synthetic_unreliable",
)


@dataclass
class SourceReliabilityAssessment:
    score: float
    tier: str
    reason: str


class SourceReliabilityScorer:
    """
    Transparent rule-based source reliability scorer.

    Baseline prior for plain user-uploaded PDFs without explicit domain tags is
    0.55 ('medium') so local research documents are neither blindly trusted as
    1.0 nor unfairly zeroed out.
    """

    def __init__(
        self,
        default_baseline: float = 0.55,
        high_trust_score: float = 0.85,
        low_trust_score: float = 0.25,
    ) -> None:
        self.default_baseline = default_baseline
        self.high_trust_score = high_trust_score
        self.low_trust_score = low_trust_score

    def score_chunk(self, chunk: DocumentChunk) -> SourceReliabilityAssessment:
        meta = chunk.source_metadata or {}

        # Explicit score override (used in controlled perturbation experiments)
        for key in ("reliability_score", "trust_score"):
            if key in meta and meta[key] is not None:
                score = max(0.0, min(1.0, float(meta[key])))
                tier = "high" if score >= 0.75 else ("low" if score < 0.40 else "medium")
                return SourceReliabilityAssessment(
                    score=score,
                    tier=tier,
                    reason=f"Explicit metadata '{key}'={score:.2f}",
                )

        # Combine searchable metadata signals
        signal_parts = [
            str(meta.get("domain", "")),
            str(meta.get("url", "")),
            str(meta.get("source_type", "")),
            str(meta.get("publisher", "")),
            chunk.document_name,
        ]
        combined = " ".join(signal_parts).lower()

        if any(marker in combined for marker in _LOW_TRUST_MARKERS):
            base = self.low_trust_score
            tier = "low"
            reason = "Matched low-trust source marker"
        elif any(marker in combined for marker in _HIGH_TRUST_MARKERS):
            base = self.high_trust_score
            tier = "high"
            reason = "Matched high-trust academic/official/reference marker"
        else:
            base = self.default_baseline
            tier = "medium"
            reason = "Neutral baseline for standard/local document"

        # Small transparency bonus for verifiable provenance metadata fields
        bonus = 0.0
        if meta.get("author"):
            bonus += 0.04
        if meta.get("date") or meta.get("year") or meta.get("published_at"):
            bonus += 0.03
        if meta.get("url") or meta.get("doi") or meta.get("publisher"):
            bonus += 0.03

        final_score = max(0.0, min(1.0, base + bonus))
        if bonus > 0:
            reason = f"{reason} (+{bonus:.2f} metadata completeness)"

        return SourceReliabilityAssessment(score=final_score, tier=tier, reason=reason)
