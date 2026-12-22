"""
src/verification/__init__.py

Public exports for Phase 8 Claim-Level Verification & Provenance.
"""
from src.verification.claim_extractor import ClaimExtractor
from src.verification.claim_verifier import ClaimVerifier
from src.verification.models import (
    ClaimEvidenceMatch,
    ClaimSupportLabel,
    ExtractedClaim,
    ProvenanceEntry,
    VerificationResult,
    VerifiedClaim,
)
from src.verification.provenance_mapper import ProvenanceMapper

__all__ = [
    "ClaimEvidenceMatch",
    "ClaimExtractor",
    "ClaimSupportLabel",
    "ClaimVerifier",
    "ExtractedClaim",
    "ProvenanceEntry",
    "ProvenanceMapper",
    "VerificationResult",
    "VerifiedClaim",
]
