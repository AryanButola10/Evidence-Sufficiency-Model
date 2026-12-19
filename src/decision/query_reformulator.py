"""
src/decision/query_reformulator.py

Deterministic targeted query reformulation for Phase 6 RETRIEVE_MORE iterations.

Design principle:
    Uses structured evidence diagnostics from Phase 4 & 5 (`uncovered_aspects`,
    `covered_aspects`, `has_conflict`) to steer follow-up retrieval toward
    missing information hops or independent corroboration, without requiring an
    extra LLM call or relying on LLM self-reflection.
"""
from __future__ import annotations

from config import get_logger
from src.evidence_evaluation.models import EvidenceEvaluationResult
from src.evidence_sufficiency.models import ESMResult

logger = get_logger(__name__)


class TargetedQueryReformulator:
    """Generates non-duplicate targeted follow-up retrieval queries."""

    def reformulate(
        self,
        original_query: str,
        evaluation: EvidenceEvaluationResult,
        esm_result: ESMResult,
        used_queries: set[str],
    ) -> str:
        """
        Build a targeted follow-up query prioritized by:
            1. Missing query aspects (`uncovered_aspects`) paired with anchor aspects
            2. Individual uncovered aspect queries for deeper multi-hop coverage
            3. Conflict resolution terms when inter-passage contradiction exists
            4. Expanded/broadened fallback phrasing if earlier queries were tried
        """
        candidates: list[str] = []

        uncovered = [a.strip() for a in evaluation.uncovered_aspects if a.strip()]
        covered = [a.strip() for a in evaluation.covered_aspects if a.strip()]

        if uncovered:
            anchors = covered[:2]
            focused_terms = uncovered + [a for a in anchors if a not in uncovered]
            candidates.append(" ".join(focused_terms))
            candidates.append(f"{original_query.strip()} {' '.join(uncovered)}")
            # Individual aspect-focused fallbacks for multi-iteration sweeps
            for aspect in uncovered:
                if anchors:
                    candidates.append(f"{aspect} {anchors[0]}")
                candidates.append(aspect)

        if esm_result.assessment.has_conflict:
            all_aspects = [a.strip() for a in evaluation.query_aspects if a.strip()]
            core = " ".join(all_aspects) if all_aspects else original_query.strip()
            candidates.append(f"{core} verified official record")
            candidates.append(f"{original_query.strip()} independent source")
            candidates.append(f"{core} primary source facts")

        # Fallback query variations
        aspect_str = " ".join(evaluation.query_aspects)
        if aspect_str:
            candidates.append(aspect_str)
        candidates.append(f"{original_query.strip()} details evidence")
        candidates.append(original_query.strip())

        normalized_used = {" ".join(q.lower().split()) for q in used_queries}
        for candidate in candidates:
            norm = " ".join(candidate.lower().split())
            if norm and norm not in normalized_used:
                logger.debug("Reformulated follow-up query: '{q}'", q=candidate)
                return candidate

        return original_query.strip()
