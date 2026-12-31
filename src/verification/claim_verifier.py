"""
src/verification/claim_verifier.py

NLI-based Claim Verifier for Phase 8.

Evaluates each extracted factual claim against the retrieved evidence pool in a
single batched pass through BaseNLIBackend (shared with Phase 4 EvidenceEvaluator
when wired together so DeBERTa-v3 is only loaded once in memory).
"""
from __future__ import annotations

from config import get_logger
from src.document_processing.text_cleaner import split_into_sentences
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

    @staticmethod
    def _passage_windows(text: str, window_size: int = 2) -> list[str]:
        """
        Split long multi-sentence passages into overlapping 2-sentence windows
        so DeBERTa-v3 NLI (512-token limit) checks each claim without truncation
        or dilution across unrelated paragraphs. Short passages stay unsplit.
        """
        sentences = split_into_sentences(text)
        if len(sentences) <= 3:
            return [text]
        step = 1 if len(sentences) <= 10 else 2
        windows = [
            " ".join(sentences[i : i + window_size])
            for i in range(0, len(sentences) - window_size + 1, step)
        ]
        # Ensure the final sentence is always covered when step == 2
        if (len(sentences) - window_size) % step != 0:
            windows.append(" ".join(sentences[-window_size:]))
        return windows or [text]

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

        passage_windows = [self._passage_windows(p.chunk.text) for p in passages]

        # Build flat (premise=window, hypothesis=claim) matrix for one batched forward pass
        pairs: list[tuple[str, str]] = []
        pair_meta: list[tuple[int, int, str]] = []
        for c_idx, claim in enumerate(claims):
            for p_idx, windows in enumerate(passage_windows):
                for win_text in windows:
                    pairs.append((win_text, claim.claim_text))
                    pair_meta.append((c_idx, p_idx, win_text))

        nli_scores = self.nli_backend.predict_pairs(pairs)

        # Aggregate window-level NLI scores back to per-(claim, passage) best matches
        best_ent_window: dict[tuple[int, int], tuple[str, object]] = {}
        best_con_window: dict[tuple[int, int], tuple[str, object]] = {}
        for (c_idx, p_idx, win_text), probs in zip(pair_meta, nli_scores):
            key = (c_idx, p_idx)
            if key not in best_ent_window or probs.entailment > best_ent_window[key][1].entailment:  # type: ignore[attr-defined]
                best_ent_window[key] = (win_text, probs)
            if (
                key not in best_con_window
                or probs.contradiction > best_con_window[key][1].contradiction  # type: ignore[attr-defined]
            ):
                best_con_window[key] = (win_text, probs)

        num_passages = len(passages)
        verified_claims: list[VerifiedClaim] = []

        for c_idx, claim in enumerate(claims):
            cited_set = set(claim.cited_ids)
            matches: list[ClaimEvidenceMatch] = []

            for p_idx, passage in enumerate(passages):
                cit_id = p_idx + 1
                ent_win_text, ent_probs = best_ent_window[(c_idx, p_idx)]
                con_win_text, con_probs = best_con_window[(c_idx, p_idx)]
                ent_score = float(ent_probs.entailment)  # type: ignore[attr-defined]
                ent_win_con = float(ent_probs.contradiction)  # type: ignore[attr-defined]
                neu_score = float(ent_probs.neutral)  # type: ignore[attr-defined]
                con_score = float(con_probs.contradiction)  # type: ignore[attr-defined]
                con_win_ent = float(con_probs.entailment)  # type: ignore[attr-defined]

                supports = ent_score >= self.entailment_threshold and ent_score > ent_win_con
                contradicts = (
                    con_score >= self.contradiction_threshold
                    and con_score > con_win_ent
                    and not supports
                )
                matched_text = (
                    con_win_text if contradicts else ent_win_text
                )
                matches.append(
                    ClaimEvidenceMatch(
                        citation_id=cit_id,
                        chunk_id=passage.chunk.chunk_id,
                        document_id=passage.chunk.document_id,
                        document_name=passage.chunk.document_name,
                        page_number=passage.chunk.page_number,
                        snippet=self._make_snippet(matched_text),
                        entailment_score=ent_score,
                        neutral_score=neu_score,
                        contradiction_score=con_score,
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
            non_supporting = [m for m in matches if not m.supports_claim]
            best_con_match = max(
                non_supporting or matches,
                key=lambda m: m.contradiction_score,
            )
            max_ent = best_ent_match.entailment_score
            max_con = best_con_match.contradiction_score if non_supporting else 0.0

            cited_contradicted = any(
                m.contradicts_claim and m.was_cited and not m.supports_claim for m in matches
            )
            label: ClaimSupportLabel
            if cited_contradicted or (not supporting and contradicting):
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
