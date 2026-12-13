"""
scripts/demo_phase4.py

Phase 4 Demonstration Script — Five-Dimensional Evidence Evaluation.

Run with deterministic mock NLI (instant, zero downloads):
    python scripts/demo_phase4.py --mock

Run with live cross-encoder/nli-deberta-v3-base (downloads ~0.7-0.8 GB on first run):
    python scripts/demo_phase4.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend
from src.retrieval.models import RetrievedPassage


class _ToyRuleNLIBackend(BaseNLIBackend):
    """Lightweight deterministic NLI stub for offline --mock demo."""

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        results: list[NLIProbs] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            # Detect synthetic year conflict (1995 vs 2001)
            if ("1995" in p and "2001" in h) or ("2001" in p and "1995" in h):
                results.append(NLIProbs(entailment=0.04, neutral=0.08, contradiction=0.88))
            elif any(w in p for w in ("nolan", "british-american", "directed inception")):
                results.append(NLIProbs(entailment=0.78, neutral=0.18, contradiction=0.04))
            else:
                results.append(NLIProbs(entailment=0.20, neutral=0.70, contradiction=0.10))
        return results


def _make_passage(
    doc_name: str,
    text: str,
    rerank_score: float,
    semantic_score: float,
    rank: int,
    source_metadata: dict,
) -> RetrievedPassage:
    chunk = DocumentChunk.create(
        document_id=f"doc-{rank}",
        document_name=doc_name,
        chunk_index=0,
        text=text,
        page_number=1,
        source_metadata=source_metadata,
    )
    return RetrievedPassage(
        chunk=chunk,
        score=rerank_score,
        rank=rank,
        method="reranked",
        semantic_score=semantic_score,
        rerank_score=rerank_score,
    )


def _print_result(title: str, evaluator: EvidenceEvaluator, query: str, passages: list[RetrievedPassage]) -> None:
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)
    print(f"Query: {query}\n")

    result = evaluator.evaluate(query=query, passages=passages)
    print("Set-level Summary:")
    print(
        f"  max_relevance={result.max_relevance:.3f} | max_entailment={result.max_entailment:.3f} "
        f"| max_contradiction={result.max_contradiction:.3f}"
    )
    print(
        f"  mean_source_reliability={result.mean_source_reliability:.3f} "
        f"| collective_coverage={result.collective_coverage:.3f}"
    )
    print(f"  query_aspects={result.query_aspects}")
    print(f"  covered={result.covered_aspects} | uncovered={result.uncovered_aspects}")
    print(f"  conflicts_detected={len(result.conflicts)}")

    for idx, ps in enumerate(result.passage_scores, start=1):
        print(
            f"\n  [{idx}] {ps.document_name} (tier={ps.reliability_tier}) -> "
            f"rel={ps.relevance:.3f}, ent={ps.entailment:.3f}, "
            f"con={ps.contradiction:.3f}, trust={ps.source_reliability:.3f}, cov={ps.coverage:.3f}"
        )
        print(f"      matched_aspects={ps.matched_aspects}")

    for conflict in result.conflicts:
        print(
            f"\n  [CONFLICT] {conflict.document_a} vs {conflict.document_b} "
            f"(contradiction={conflict.contradiction_score:.3f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Evidence Evaluation Demo")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use offline rule-based NLI instead of downloading DeBERTa-v3.",
    )
    args = parser.parse_args()

    print(f"Mode: {'OFFLINE MOCK' if args.mock else 'LIVE (DeBERTa-v3 NLI)'}")
    evaluator = EvidenceEvaluator(nli_backend=_ToyRuleNLIBackend()) if args.mock else EvidenceEvaluator()

    # Scenario A: Multi-hop complementary evidence (HotpotQA style)
    _print_result(
        "Scenario A — Complementary Multi-Hop Evidence",
        evaluator,
        "What nationality was the director of Inception?",
        [
            _make_passage(
                "wikipedia_inception.pdf",
                "Inception is a 2010 science fiction film directed by Christopher Nolan.",
                rerank_score=0.91,
                semantic_score=0.84,
                rank=1,
                source_metadata={"domain": "wikipedia.org", "year": 2024},
            ),
            _make_passage(
                "wikipedia_nolan.pdf",
                "Christopher Nolan holds British-American dual nationality and is a filmmaker.",
                rerank_score=0.88,
                semantic_score=0.79,
                rank=2,
                source_metadata={"domain": "wikipedia.org", "year": 2024},
            ),
        ],
    )

    # Scenario B: Conflicting dates + low-trust source
    _print_result(
        "Scenario B — Contradictory & Low-Trust Evidence",
        evaluator,
        "When was the Alpha Research Lab founded and who funded it?",
        [
            _make_passage(
                "official_report.gov.pdf",
                "Alpha Research Lab was founded in 1995 in Zurich.",
                rerank_score=0.85,
                semantic_score=0.76,
                rank=1,
                source_metadata={"domain": "science.gov", "author": "Dr. Patel", "year": 2022},
            ),
            _make_passage(
                "random_forum_blog.pdf",
                "Alpha Research Lab was founded in 2001 according to an anonymous post.",
                rerank_score=0.74,
                semantic_score=0.69,
                rank=2,
                source_metadata={"source_type": "blog"},
            ),
        ],
    )


if __name__ == "__main__":
    main()
