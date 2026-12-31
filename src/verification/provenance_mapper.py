"""
src/verification/provenance_mapper.py

Maps verified claims to supporting source documents, audits inline citation
accuracy, and computes aggregate faithfulness and hallucination metrics.
"""
from __future__ import annotations

from config import get_logger
from src.generation.models import GeneratedAnswer
from src.retrieval.models import RetrievedPassage
from src.verification.claim_extractor import ClaimExtractor
from src.verification.claim_verifier import ClaimVerifier
from src.verification.models import (
    ClaimEvidenceMatch,
    ProvenanceEntry,
    VerificationResult,
    VerifiedClaim,
)

logger = get_logger(__name__)


class ProvenanceMapper:
    """
    Combines ClaimExtractor + ClaimVerifier outputs into claim-to-source provenance
    records and answer-level reliability metrics (faithfulness, hallucination rate,
    and citation precision).
    """

    def __init__(
        self,
        claim_extractor: ClaimExtractor | None = None,
        claim_verifier: ClaimVerifier | None = None,
    ) -> None:
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.claim_verifier = claim_verifier or ClaimVerifier()

    def build_provenance(
        self,
        verified_claims: list[VerifiedClaim],
        num_passages: int,
    ) -> list[ProvenanceEntry]:
        """Create ProvenanceEntry audit records linking each claim to source passages."""
        entries: list[ProvenanceEntry] = []

        for vc in verified_claims:
            supporting_ids = [s.citation_id for s in vc.supporting_sources]
            supporting_id_set = set(supporting_ids)

            verified_cites = [
                cid
                for cid in vc.cited_ids
                if 1 <= cid <= num_passages and cid in supporting_id_set
            ]
            missing_cites = [
                cid
                for cid in vc.cited_ids
                if cid < 1 or cid > num_passages or cid not in supporting_id_set
            ]
            cited_set = set(vc.cited_ids)
            suggested_cites = [cid for cid in supporting_ids if cid not in cited_set]

            # Combine supporting + contradicting provenance matches uniquely by citation_id
            seen_ids: set[int] = set()
            sources: list[ClaimEvidenceMatch] = []
            for src in [*vc.supporting_sources, *vc.contradicting_sources]:
                if src.citation_id not in seen_ids:
                    seen_ids.add(src.citation_id)
                    sources.append(src)
            if not sources and vc.best_source is not None:
                sources.append(vc.best_source)

            entries.append(
                ProvenanceEntry(
                    claim_id=vc.claim_id,
                    claim_text=vc.claim_text,
                    label=vc.label,
                    cited_ids=list(vc.cited_ids),
                    verified_citation_ids=verified_cites,
                    missing_citations=missing_cites,
                    suggested_citations=suggested_cites,
                    sources=sources,
                )
            )

        return entries

    def verify_text(
        self,
        query: str,
        answer_text: str,
        passages: list[RetrievedPassage],
        abstained: bool = False,
        invalid_citation_ids: list[int] | None = None,
    ) -> VerificationResult:
        """
        Extract claims from `answer_text`, verify against `passages`, and map provenance.

        Useful directly for RAGTruth post-generation verification as well as live
        EndToEndRAGResult checks.
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if abstained:
            return VerificationResult(
                query=query,
                abstained=True,
                claims=[],
                provenance=[],
                total_claims=0,
                supported_claims=0,
                contradicted_claims=0,
                insufficient_claims=0,
                faithfulness_score=1.0,
                hallucination_rate=0.0,
                citation_precision=1.0,
                overall_verified=True,
                notes=["System abstained from factual generation; zero unverified claims emitted."],
            )

        extracted = self.claim_extractor.extract(answer_text)
        verified_claims = self.claim_verifier.verify_claims(extracted, passages)
        provenance = self.build_provenance(verified_claims, num_passages=len(passages))

        total = len(verified_claims)
        supported = sum(1 for c in verified_claims if c.label == "SUPPORTED")
        contradicted = sum(1 for c in verified_claims if c.label == "CONTRADICTED")
        insufficient = sum(1 for c in verified_claims if c.label == "INSUFFICIENT")

        if total == 0:
            faithfulness = 0.0
            hallucination_rate = 0.0
            overall_verified = False
            notes = ["No verifiable factual claims could be extracted from the generated answer."]
        else:
            faithfulness = supported / total
            hallucination_rate = (contradicted + insufficient) / total
            overall_verified = contradicted == 0 and insufficient == 0
            notes = []

        total_cites = sum(len(p.cited_ids) for p in provenance)
        verified_cites = sum(len(p.verified_citation_ids) for p in provenance)
        if total_cites > 0:
            citation_precision = verified_cites / total_cites
        else:
            citation_precision = 0.0 if total > 0 else 1.0

        if contradicted > 0:
            notes.append(f"{contradicted} claim(s) directly contradicted retrieved evidence.")
        if insufficient > 0:
            notes.append(f"{insufficient} claim(s) lacked sufficient supporting evidence.")
        if invalid_citation_ids:
            notes.append(
                f"Answer contained out-of-range citation ID(s): {invalid_citation_ids}."
            )
            overall_verified = False
        bad_cites = sum(len(p.missing_citations) for p in provenance)
        if bad_cites > 0:
            notes.append(f"{bad_cites} inline citation(s) did not entail their accompanying claim.")
        uncited_supported = sum(
            1 for p in provenance if p.label == "SUPPORTED" and not p.cited_ids
        )
        if uncited_supported > 0:
            notes.append(
                f"{uncited_supported} supported claim(s) lacked inline citations; "
                "provenance suggestions were attached."
            )

        logger.info(
            "Claim verification complete — claims={tot}, supported={sup}, contradicted={con}, "
            "insufficient={ins}, faithfulness={faith:.3f}, cit_prec={cprec:.3f}",
            tot=total,
            sup=supported,
            con=contradicted,
            ins=insufficient,
            faith=faithfulness,
            cprec=citation_precision,
        )

        return VerificationResult(
            query=query,
            abstained=False,
            claims=verified_claims,
            provenance=provenance,
            total_claims=total,
            supported_claims=supported,
            contradicted_claims=contradicted,
            insufficient_claims=insufficient,
            faithfulness_score=faithfulness,
            hallucination_rate=hallucination_rate,
            citation_precision=citation_precision,
            overall_verified=overall_verified,
            notes=notes,
        )

    def verify_answer(
        self,
        answer: GeneratedAnswer,
        passages: list[RetrievedPassage],
    ) -> VerificationResult:
        """Verify a Phase 7 GeneratedAnswer against the Phase 6 evidence pool."""
        return self.verify_text(
            query=answer.query,
            answer_text=answer.answer_text,
            passages=passages,
            abstained=answer.abstained,
            invalid_citation_ids=answer.invalid_citation_ids,
        )
