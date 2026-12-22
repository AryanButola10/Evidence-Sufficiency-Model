"""
scripts/demo_phase8.py

Phase 8 Demonstration Script — Claim-Level Verification & Provenance (Phases 3 -> 8).

Run offline with deterministic mock NLI + LLM (instant, zero downloads):
    python scripts/demo_phase8.py --mock

Run with live DeBERTa-v3 NLI + Ollama/Groq configured in .env:
    python scripts/demo_phase8.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.demo_phase6 import _ToyEmbedder, _ToyNLI, _ToyReranker
from scripts.demo_phase7 import _MockLLMProvider
from src.decision.models import AdaptiveDecisionConfig
from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.evidence_sufficiency.esm_config import ESMConfig
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.generation.answer_generator import AnswerGenerator
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievedPassage
from src.retrieval.semantic_retriever import SemanticRetriever
from src.verification.claim_verifier import ClaimVerifier
from src.verification.provenance_mapper import ProvenanceMapper


class _Phase8MockNLI(BaseNLIBackend):
    """Rule-based mock NLI aware of both Phase 4 passages and Phase 8 atomic claims."""

    def predict_pairs(self, pairs: list[tuple[str, str]]) -> list[NLIProbs]:
        results: list[NLIProbs] = []
        for premise, hypothesis in pairs:
            p = premise.lower()
            h = hypothesis.lower()
            # Conflict scenario (Alpha Research Lab)
            if "1995" in p and "2001" in p:
                results.append(NLIProbs(entailment=0.05, neutral=0.03, contradiction=0.92))
            elif "founded in 2001" in h and "founded in 1995" in p:
                results.append(NLIProbs(entailment=0.02, neutral=0.03, contradiction=0.95))
            # Multi-hop Inception + Nolan claims
            elif "christopher nolan" in p and "inception" in p and "director" in h and "nolan" in h:
                results.append(NLIProbs(entailment=0.91, neutral=0.07, contradiction=0.02))
            elif "director" in h and "director" not in p:
                results.append(NLIProbs(entailment=0.08, neutral=0.87, contradiction=0.05))
            elif "british and american" in p and ("nationality" in h or "citizenship" in h):
                results.append(NLIProbs(entailment=0.94, neutral=0.04, contradiction=0.02))
            # Unsupported hallucination probe
            elif "academy awards" in h or "oscar" in h or "mars" in h:
                results.append(NLIProbs(entailment=0.04, neutral=0.91, contradiction=0.05))
            elif "founded in 1995" in p and "founded in 1995" in h:
                results.append(NLIProbs(entailment=0.93, neutral=0.05, contradiction=0.02))
            # Fallback to toy Phase 6 evaluation scoring
            else:
                results.extend(_ToyNLI().predict_pairs([(premise, hypothesis)]))
        return results


def _print_sources(passages: list[RetrievedPassage]) -> None:
    if not passages:
        print("Reference Passages: (none)")
        return
    print("Reference Passages (checked by NLI):")
    for idx, p in enumerate(passages, start=1):
        page = f"p.{p.chunk.page_number}" if p.chunk.page_number is not None else "p.N/A"
        print(f'  [{idx}] {p.chunk.document_name} ({page}): "{p.chunk.text.strip()}"')


def _print_verification(
    title: str, ver, passages: list[RetrievedPassage] | None = None
) -> None:
    print(f"\n--- {title} ---")
    if passages is not None:
        _print_sources(passages)
    print(
        f"Summary: Abstained={ver.abstained} | Claims={ver.total_claims} | "
        f"Supported={ver.supported_claims} | Contradicted={ver.contradicted_claims} | "
        f"Insufficient={ver.insufficient_claims}"
    )
    print(
        f"Metrics: Faithfulness={ver.faithfulness_score:.3f} | "
        f"Hallucination Rate={ver.hallucination_rate:.3f} | "
        f"Citation Precision={ver.citation_precision:.3f} | "
        f"Overall Verified={ver.overall_verified}"
    )
    for claim, prov in zip(ver.claims, ver.provenance):
        print(
            f"  [Claim {claim.claim_id}] {claim.label:<12} "
            f"(ent={claim.entailment_score:.2f}, con={claim.contradiction_score:.2f}, "
            f"cit_valid={claim.citation_valid}) :: {claim.claim_text}"
        )
        print(
            f"      cited={prov.cited_ids} | verified={prov.verified_citation_ids} | "
            f"bad={prov.missing_citations} | suggested={prov.suggested_citations}"
        )
        if claim.supporting_sources:
            for src in claim.supporting_sources:
                page = f"p.{src.page_number}" if src.page_number is not None else "p.N/A"
                print(
                    f'      matched_ref -> [{src.citation_id}] {src.document_name} ({page}): '
                    f'"{src.snippet}"'
                )
        elif claim.contradicting_sources:
            for src in claim.contradicting_sources:
                page = f"p.{src.page_number}" if src.page_number is not None else "p.N/A"
                print(
                    f'      conflict_ref -> [{src.citation_id}] {src.document_name} ({page}): '
                    f'"{src.snippet}"'
                )
        else:
            checked_refs = (
                ", ".join(
                    f"[{idx}] {p.chunk.document_name}"
                    for idx, p in enumerate(passages or [], start=1)
                )
                or "none"
            )
            print(
                f"      evidence_note -> Not entailed by any reference passage ({checked_refs})."
            )
    if ver.notes:
        print(f"Notes: {ver.notes}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 Claim Verification Demo")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with deterministic mock NLI + LLM (no DeBERTa download or Ollama required).",
    )
    args = parser.parse_args()

    mode_label = "OFFLINE MOCK" if args.mock else "LIVE (DeBERTa-v3 NLI + Configured LLM)"
    print("=" * 78)
    print(f"Phase 8 — Claim-Level Verification & Provenance Demo ({mode_label})")
    print("=" * 78)

    chunks = [
        DocumentChunk.create(
            "d1",
            "wikipedia_inception.pdf",
            0,
            "Inception is a 2010 science fiction film; Christopher Nolan served as its director.",
            page_number=1,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d2",
            "wikipedia_nolan.pdf",
            0,
            "Christopher Nolan holds British and American dual nationality.",
            page_number=2,
            source_metadata={"domain": "wikipedia.org"},
        ),
        DocumentChunk.create(
            "d3",
            "official_report.gov.pdf",
            0,
            "Alpha Research Lab was founded in 1995.",
            page_number=1,
            source_metadata={"domain": "science.gov"},
        ),
        DocumentChunk.create(
            "d4",
            "random_blog.com.pdf",
            0,
            "Alpha Research Lab was founded in 2001.",
            page_number=4,
            source_metadata={"domain": "blogspot.com"},
        ),
    ]

    retriever = HybridRetriever(
        bm25_retriever=BM25Retriever(),
        semantic_retriever=SemanticRetriever(embedder=_ToyEmbedder()),
        reranker=_ToyReranker(),
    )
    retriever.index_chunks(chunks)

    nli_backend: BaseNLIBackend = _Phase8MockNLI() if args.mock else DeBERTaNLIBackend()
    evaluator = EvidenceEvaluator(nli_backend=nli_backend)
    esm = EvidenceSufficiencyModel(ESMConfig(strategy="gated"))
    answer_gen = AnswerGenerator(llm_provider=_MockLLMProvider() if args.mock else None)
    mapper = ProvenanceMapper(claim_verifier=ClaimVerifier(nli_backend=nli_backend))

    pipeline = AdaptiveRAGPipeline(
        retriever=retriever,
        evaluator=evaluator,
        esm_model=esm,
        decision_config=AdaptiveDecisionConfig(
            max_iterations=3, top_k_per_iteration=1, candidate_k=4
        ),
        answer_generator=answer_gen,
        provenance_mapper=mapper,
    )

    # Case 1: Full Phases 3 -> 8 end-to-end ANSWER + verification
    res1 = pipeline.run_with_generation("What nationality was the director of Inception?")
    print(f"\n[Case 1] Final Decision: {res1.decision_result.final_decision}")
    print(f"Answer: {res1.answer.answer_text}")
    _print_verification(
        "Case 1 Verification (Multi-Hop Grounded Answer)",
        res1.verification,
        passages=res1.decision_result.selected_passages,
    )

    # Case 2: Post-generation Hallucination Audit (mixed supported + unsupported + wrong citation)
    sample_passages = [
        RetrievedPassage(chunk=chunks[0], score=0.92, rank=1, method="reranked"),
        RetrievedPassage(chunk=chunks[1], score=0.89, rank=2, method="reranked"),
    ]
    hallucinated_answer = (
        "Inception was directed by Christopher Nolan [1]. "
        "Christopher Nolan won seven Academy Awards for Inception [2]."
    )
    ver2 = mapper.verify_text(
        query="Who directed Inception and what awards did he win?",
        answer_text=hallucinated_answer,
        passages=sample_passages,
    )
    print(f"\n[Case 2] Candidate Answer Being Audited:\n{hallucinated_answer}")
    _print_verification(
        "Case 2 Verification (Hallucination & Citation Audit)",
        ver2,
        passages=sample_passages,
    )

    # Case 3: Abstention bypasses LLM and records clean zero-hallucination verification
    pipeline.decision_engine.config = AdaptiveDecisionConfig(
        max_iterations=3, top_k_per_iteration=2, candidate_k=5
    )
    res3 = pipeline.run_with_generation("When was Alpha Research Lab founded?")
    print(f"\n[Case 3] Final Decision: {res3.decision_result.final_decision}")
    print(f"Answer: {res3.answer.answer_text}")
    _print_verification(
        "Case 3 Verification (Safe Abstention)",
        res3.verification,
        passages=res3.decision_result.selected_passages,
    )


if __name__ == "__main__":
    main()
