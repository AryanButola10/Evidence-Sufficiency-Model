"""
scripts/demo_phase5.py

Phase 5 Demonstration Script — Evidence Sufficiency Model (ESM).

Runs completely offline (no model downloads needed) on structured Phase 4
EvidenceEvaluationResult objects to demonstrate:
    1. All three decision regimes: ANSWER, RETRIEVE_MORE, ABSTAIN
    2. Comparison of aggregation strategies: weighted_sum vs gated vs min_bottleneck
    3. Conflict override behavior
    4. Signal ablation (removing contradiction detection)

Run from project root:
    python scripts/demo_phase5.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evidence_evaluation.models import (
    ContradictionConflict,
    EvidenceEvaluationResult,
    PassageEvidenceScore,
)
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel


def _make_eval(
    query: str,
    rel: float,
    ent: float,
    con: float,
    trust: float,
    cov: float,
    uncovered: list[str],
    conflicts: int = 0,
) -> EvidenceEvaluationResult:
    p = PassageEvidenceScore(
        chunk_id="chunk-1",
        document_id="doc-1",
        document_name="source.pdf",
        page_number=1,
        relevance=rel,
        entailment=ent,
        contradiction=con,
        source_reliability=trust,
        coverage=cov,
    )
    conflict_objs = [
        ContradictionConflict(
            chunk_id_a="chunk-1",
            chunk_id_b="chunk-2",
            contradiction_score=con,
            document_a="official.gov.pdf",
            document_b="blog.pdf",
            snippet_a="Founded in 1995...",
            snippet_b="Founded in 2001...",
        )
        for _ in range(conflicts)
    ]
    return EvidenceEvaluationResult(
        query=query,
        passage_scores=[p],
        conflicts=conflict_objs,
        query_aspects=["aspect1", "aspect2", "aspect3"],
        covered_aspects=[] if cov == 0 else ["aspect1"],
        uncovered_aspects=uncovered,
        max_relevance=rel,
        mean_relevance=rel * 0.95,
        max_entailment=ent,
        mean_entailment=ent,
        max_contradiction=con,
        mean_contradiction=con,
        mean_source_reliability=trust,
        collective_coverage=cov,
    )


def main() -> None:
    scenarios = [
        (
            "Scenario 1 — Strong, Consistent, Complete Evidence",
            _make_eval(
                "What nationality was the director of Inception?",
                rel=0.90,
                ent=0.65,
                con=0.02,
                trust=0.88,
                cov=1.00,
                uncovered=[],
            ),
        ),
        (
            "Scenario 2 — Partial Multi-Hop Coverage (Missing Aspect)",
            _make_eval(
                "What nationality was the director of Inception?",
                rel=0.85,
                ent=0.10,
                con=0.02,
                trust=0.88,
                cov=0.33,
                uncovered=["nationality", "director"],
            ),
        ),
        (
            "Scenario 3 — High Relevance but Conflicting Passages",
            _make_eval(
                "When was Alpha Research Lab founded?",
                rel=0.85,
                ent=0.45,
                con=0.92,
                trust=0.70,
                cov=1.00,
                uncovered=[],
                conflicts=1,
            ),
        ),
        (
            "Scenario 4 — Irrelevant Trusted Documents (Topical Mismatch)",
            _make_eval(
                "Who won the 2026 Mars Cup?",
                rel=0.08,
                ent=0.00,
                con=0.00,
                trust=0.85,
                cov=0.00,
                uncovered=["2026", "mars cup"],
            ),
        ),
    ]

    print("=" * 76)
    print("Phase 5 — Evidence Sufficiency Model (ESM) Comparison Demo")
    print("=" * 76)

    for title, evaluation in scenarios:
        print(f"\n{title}")
        print("-" * 76)
        for strategy in ("weighted_sum", "gated", "min_bottleneck"):
            esm = EvidenceSufficiencyModel(ESMConfig(strategy=strategy))  # type: ignore[arg-type]
            res = esm.evaluate_sufficiency(evaluation)
            print(
                f"  [{strategy:14s}] score={res.sufficiency_score:.3f} | "
                f"conf={res.confidence:.3f} | action={res.recommended_action:13s} "
                f"| conflict_override={res.assessment.conflict_override_applied}"
            )

    # Ablation check on Scenario 3 (Conflicting Evidence)
    print("\n" + "=" * 76)
    print("Ablation Demonstration on Scenario 3 (Removing 'contradiction' signal)")
    print("=" * 76)
    conflict_eval = scenarios[2][1]
    full_res = EvidenceSufficiencyModel(ESMConfig(strategy="gated")).evaluate_sufficiency(conflict_eval)
    ablated_res = EvidenceSufficiencyModel(
        ESMConfig(strategy="gated", disabled_signals=frozenset({"contradiction"}))
    ).evaluate_sufficiency(conflict_eval)
    print(
        f"  Full ESM (gated):               score={full_res.sufficiency_score:.3f}, "
        f"action={full_res.recommended_action}"
    )
    print(
        f"  Without contradiction signal:   score={ablated_res.sufficiency_score:.3f}, "
        f"action={ablated_res.recommended_action}"
    )


if __name__ == "__main__":
    main()
