"""
tests/unit/test_answer_generator.py

Unit tests for AnswerGenerator and inline citation extraction (Phase 7).
"""
from __future__ import annotations

import pytest

from src.decision.models import AdaptiveDecisionResult
from src.document_processing.metadata_manager import DocumentChunk
from src.evidence_evaluation.models import EvidenceEvaluationResult
from src.evidence_sufficiency.models import ESMAssessment, ESMResult
from src.generation.answer_generator import AnswerGenerator, extract_citation_ids
from src.generation.llm_provider import LLMProvider, LLMResponse
from src.retrieval.models import RetrievedPassage


class _MockLLM(LLMProvider):
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str | None, float]] = []

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def active_model(self) -> str:
        return "mock-model"

    def health_check(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        **kwargs,
    ) -> LLMResponse:
        self.calls.append((prompt, system_prompt, temperature))
        return LLMResponse(
            content=self.reply,
            model=self.active_model,
            provider=self.provider_name,
            prompt_tokens=100,
            completion_tokens=20,
            total_tokens=120,
        )


def _passage(cid: str, doc: str, page: int, text: str) -> RetrievedPassage:
    chunk = DocumentChunk(
        chunk_id=cid,
        document_id="doc-1",
        document_name=doc,
        chunk_index=0,
        text=text,
        page_number=page,
        start_char=0,
        end_char=len(text),
        word_count=len(text.split()),
    )
    return RetrievedPassage(chunk=chunk, score=0.9, rank=1, method="reranked")


def _decision_result(final_decision: str, passages: list[RetrievedPassage]) -> AdaptiveDecisionResult:
    return AdaptiveDecisionResult(
        original_query="What did the study find?",
        final_decision=final_decision,  # type: ignore[arg-type]
        stop_reason="Test stop reason.",
        iterations_executed=1,
        selected_passages=passages,
        final_evaluation=EvidenceEvaluationResult(
            query="What did the study find?",
            passage_scores=[],
            conflicts=[],
            query_aspects=["study", "find"],
            covered_aspects=["study"],
            uncovered_aspects=["find"] if final_decision == "ABSTAIN" else [],
        ),
        final_esm=ESMResult(
            query="What did the study find?",
            sufficiency_score=0.80 if final_decision == "ANSWER" else 0.25,
            confidence=0.78 if final_decision == "ANSWER" else 0.22,
            recommended_action=final_decision,  # type: ignore[arg-type]
            strategy="gated",
            signal_contributions=[],
            assessment=ESMAssessment(
                summary="summary",
                has_conflict=(final_decision == "ABSTAIN"),
            ),
        ),
        decision_trace=[],
    )


class TestCitationExtraction:
    def test_extracts_single_and_grouped_citations_in_order(self):
        assert extract_citation_ids("Fact A [2]. Fact B [1, 3] and [2].") == [2, 1, 3]
        assert extract_citation_ids("No citations here.") == []


class TestAnswerGenerator:
    def test_generate_parses_valid_and_invalid_citations(self):
        p1 = _passage("c1", "doc1.pdf", 2, "Alpha Lab was founded in 1995.")
        p2 = _passage("c2", "doc2.pdf", 5, "Alpha Lab is located in Zurich.")
        llm = _MockLLM("Alpha Lab was founded in 1995 [1] in Zurich [2, 99].")
        gen = AnswerGenerator(llm_provider=llm)

        ans = gen.generate("Where and when was Alpha Lab founded?", [p1, p2])

        assert ans.decision == "ANSWER"
        assert ans.abstained is False
        assert [c.chunk_id for c in ans.cited_sources] == ["c1", "c2"]
        assert ans.invalid_citation_ids == [99]
        assert ans.total_tokens == 120
        assert llm.calls[0][2] == 0.1

    def test_generate_abstains_without_calling_llm_when_no_passages(self):
        llm = _MockLLM("Should not be called")
        gen = AnswerGenerator(llm_provider=llm)

        ans = gen.generate("Any question?", [])
        assert ans.abstained is True
        assert ans.decision == "ABSTAIN"
        assert llm.calls == []

    def test_generate_from_decision_skips_llm_on_abstain(self):
        p1 = _passage("c1", "doc1.pdf", 1, "Conflicting evidence.")
        llm = _MockLLM("Should never run on ABSTAIN")
        gen = AnswerGenerator(llm_provider=llm)

        abstain_res = _decision_result("ABSTAIN", [p1])
        ans = gen.generate_from_decision(abstain_res)

        assert ans.abstained is True
        assert ans.decision == "ABSTAIN"
        assert "Test stop reason." in ans.answer_text
        assert "Conflicting statements" in ans.answer_text
        assert llm.calls == []

    def test_generate_from_decision_invokes_llm_on_answer(self):
        p1 = _passage("c1", "doc1.pdf", 1, "Verified fact.")
        llm = _MockLLM("The study found a verified fact [1].")
        gen = AnswerGenerator(llm_provider=llm)

        ans = gen.generate_from_decision(_decision_result("ANSWER", [p1]))
        assert ans.abstained is False
        assert ans.decision == "ANSWER"
        assert len(ans.cited_sources) == 1
        assert len(llm.calls) == 1

    def test_blank_query_raises_value_error(self):
        gen = AnswerGenerator(llm_provider=_MockLLM("unused"))
        with pytest.raises(ValueError, match="non-empty"):
            gen.generate("   ", [_passage("c1", "d.pdf", 1, "text")])

    def test_empty_llm_reply_raises_runtime_error(self):
        gen = AnswerGenerator(llm_provider=_MockLLM("   "))
        with pytest.raises(RuntimeError, match="empty response"):
            gen.generate("What happened?", [_passage("c1", "d.pdf", 1, "Fact.")])
