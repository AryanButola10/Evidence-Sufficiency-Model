"""
src/verification/claim_verifier.py

NLI-based Claim Verifier for Phase 8.

Evaluates each extracted factual claim against the retrieved evidence pool in a
single batched pass through BaseNLIBackend (shared with Phase 4 EvidenceEvaluator
when wired together so DeBERTa-v3 is only loaded once in memory).
"""
from __future__ import annotations

from config import get_logger
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.retrieval.models import RetrievedPassage
from src.verification.models import (
    ClaimEvidenceMatch,
    ClaimSupportLabel,
    ExtractedClaim,
    VerifiedClaim,
)

logger = get_logger(__name__)


class ClaimVerifier:
    """Checks extracted factual claims against retrieved passages via NLI."""

    def __init__(
        self,
        nli_backend: BaseNLIBackend | None = None,
        entailment_threshold: float = 0.50,
        contradiction_threshold: float = 0.50,
        snippet_chars: int = 240,
    ) -> None:
        if not 0.0 <= entailment_threshold <= 1.0:
            raise ValueError("entailment_threshold must be between 0.0 and 1.0.")
        if not 0.0 <= contradiction_threshold <= 1.0:
            raise ValueError("contradiction_threshold must be between 0.0 and 1.0.")

        self.nli_backend: BaseNLIBackend = nli_backend or DeBERTaNLIBackend()
        self.entailment_threshold = entailment_threshold
        self.contradiction_threshold = contradiction_threshold
        self.snippet_chars = max(40, snippet_chars)

    def _make_snippet(self, text: str) -> str:
        clean = " ".join(text.split())
        if len(clean) <= self.snippet_chars:
            return clean
        return clean[: self.snippet_chars - 1].rstrip() + "…"

    def verify_claims(
        self,
        claims: list[ExtractedClaim],
        passages: list[RetrievedPassage],
    ) -> list[VerifiedClaim]:
        """
        Verify each claim against all retrieved passages in one batched NLI call.

        Args:
            claims: Extracted atomic claims (with 1-indexed `cited_ids`).
            passages: Retrieved passages ordered [1..K] matching citation numbering.

        Returns:
            List of VerifiedClaim objects preserving claim order.
        """
        if not claims:
            return []

        if not passages:
            return [
                VerifiedClaim(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    label="INSUFFICIENT",
                    confidence=1.0,
                    entailment_score=0.0,
                    contradiction_score=0.0,
                    cited_ids=list(claim.cited_ids),
                    citation_valid=False,
                    supporting_sources=[],
                    contradicting_sources=[],
                    best_source=None,
                )
                for claim in claims
            ]

        # Build flat (premise=passage, hypothesis=claim) matrix for one batched forward pass
        pairs: list[tuple[str, str]] = [
            (passage.chunk.text, claim.claim_text)
            for claim in claims
            for passage in passages
        ]
        nli_scores = self.nli_backend.predict_pairs(pairs)

        num_passages = len(passages)
        verified_claims: list[VerifiedClaim] = []

        for c_idx, claim in enumerate(claims):
            cited_set = set(claim.cited_ids)
            matches: list[ClaimEvidenceMatch] = []

            for p_idx, passage in enumerate(passages):
                cit_id = p_idx + 1
                probs = nli_scores[c_idx * num_passages + p_idx]
                supports = (
                    probs.entailment >= self.entailment_threshold
                    and probs.entailment > probs.contradiction
                )
                contradicts = (
                    probs.contradiction >= self.contradiction_threshold
                    and probs.contradiction > probs.entailment
                )
                matches.append(
                    ClaimEvidenceMatch(
                        citation_id=cit_id,
                        chunk_id=passage.chunk.chunk_id,
                        document_id=passage.chunk.document_id,
                        document_name=passage.chunk.document_name,
                        page_number=passage.chunk.page_number,
                        snippet=self._make_snippet(passage.chunk.text),
                        entailment_score=probs.entailment,
                        neutral_score=probs.neutral,
                        contradiction_score=probs.contradiction,
                        was_cited=(cit_id in cited_set),
                        supports_claim=supports,
                        contradicts_claim=contradicts,
                    )
                )

            supporting = sorted(
                (m for m in matches if m.supports_claim),
                key=lambda m: m.entailment_score,
                reverse=True,
            )
            contradicting = sorted(
                (m for m in matches if m.contradicts_claim),
                key=lambda m: m.contradiction_score,
                reverse=True,
            )

            best_ent_match = max(matches, key=lambda m: m.entailment_score)
            best_con_match = max(matches, key=lambda m: m.contradiction_score)
            max_ent = best_ent_match.entailment_score
            max_con = best_con_match.contradiction_score

            label: ClaimSupportLabel
            if (
                max_con >= self.contradiction_threshold
                and max_con > max_ent
            ):
                label = "CONTRADICTED"
                confidence = max_con
                best_source = best_con_match
            elif supporting:
                label = "SUPPORTED"
                confidence = supporting[0].entailment_score
                best_source = supporting[0]
            else:
                label = "INSUFFICIENT"
                best_source = best_ent_match
                confidence = max(best_ent_match.neutral_score, 1.0 - max_ent - max_con)

            # Citation validity: factual claim must have >=1 inline citation,
            # every cited ID must exist in [1..K], and every cited passage must support it.
            in_range = [cid for cid in claim.cited_ids if 1 <= cid <= num_passages]
            out_of_range = [cid for cid in claim.cited_ids if cid < 1 or cid > num_passages]
            cited_matches = [m for m in matches if m.was_cited]
            citation_valid = (
                bool(in_range)
                and not out_of_range
                and all(m.supports_claim for m in cited_matches)
            )

            verified_claims.append(
                VerifiedClaim(
                    claim_id=claim.claim_id,
                    claim_text=claim.claim_text,
                    label=label,
                    confidence=min(max(confidence, 0.0), 1.0),
                    entailment_score=max_ent,
                    contradiction_score=max_con,
                    cited_ids=list(claim.cited_ids),
                    citation_valid=citation_valid,
                    supporting_sources=supporting,
                    contradicting_sources=contradicting,
                    best_source=best_source,
                )
            )

        logger.debug(
            "Verified {total} claims — supported={sup}, contradicted={con}, insufficient={ins}",
            total=len(verified_claims),
            sup=sum(1 for c in verified_claims if c.label == "SUPPORTED"),
            con=sum(1 for c in verified_claims if c.label == "CONTRADICTED"),
            ins=sum(1 for c in verified_claims if c.label == "INSUFFICIENT"),
        )
        return verified_claims
