"""Unit tests for Phase 8 ClaimExtractor."""
from __future__ import annotations

from src.generation.llm_provider import LLMProvider, LLMResponse
from src.verification.claim_extractor import ClaimExtractor


class _StubClaimLLM(LLMProvider):
    def __init__(self, reply: str, should_fail: bool = False) -> None:
        self._reply = reply
        self._should_fail = should_fail

    @property
    def provider_name(self) -> str:
        return "stub-llm"

    @property
    def active_model(self) -> str:
        return "stub-model"

    def health_check(self) -> bool:
        return not self._should_fail

    def generate(self, prompt: str, system_prompt: str | None = None, **kwargs) -> LLMResponse:
        if self._should_fail:
            raise RuntimeError("LLM unavailable")
        return LLMResponse(
            content=self._reply,
            model=self.active_model,
            provider=self.provider_name,
        )


class TestClaimExtractor:
    def test_empty_answer_returns_no_claims(self):
        extractor = ClaimExtractor()
        assert extractor.extract("   \n  ") == []

    def test_strips_citations_and_preserves_grouped_ids(self):
        extractor = ClaimExtractor()
        claims = extractor.extract(
            "The Eiffel Tower stands in Paris [1, 2]. Dr. Gustave Eiffel built it in 1889 [2]."
        )
        assert len(claims) == 2
        assert claims[0].claim_text == "The Eiffel Tower stands in Paris."
        assert claims[0].cited_ids == [1, 2]
        assert claims[1].claim_text == "Dr. Gustave Eiffel built it in 1889."
        assert claims[1].cited_ids == [2]

    def test_avoids_splitting_abbreviations_and_decimals(self):
        extractor = ClaimExtractor()
        claims = extractor.extract(
            "U.S. researchers measured an ESM score of 0.85 vs. 0.60 in Dr. Smith's trial [1]."
        )
        assert len(claims) == 1
        assert "0.85" in claims[0].claim_text
        assert claims[0].cited_ids == [1]

    def test_splits_compound_clauses_with_separate_citations_without_breaking_noun_phrases(self):
        extractor = ClaimExtractor()
        # Should NOT split "British and American"
        noun_claims = extractor.extract(
            "Christopher Nolan holds British and American dual nationality [2]."
        )
        assert len(noun_claims) == 1

        # SHOULD split two full independent clauses joined by ", and" or ", whereas"
        compound_claims = extractor.extract(
            "Inception was directed by Christopher Nolan [1], and he holds British citizenship [2]."
        )
        assert len(compound_claims) == 2
        assert compound_claims[0].cited_ids == [1]
        assert compound_claims[1].cited_ids == [2]

        comp_claims = extractor.extract(
            "Self-RAG critiques its output using reflection tokens [1], "
            "whereas original RAG uses fixed passage retrieval [2]."
        )
        assert len(comp_claims) == 2
        assert comp_claims[0].cited_ids == [1]
        assert comp_claims[1].cited_ids == [2]

        # Shared trailing citation applies to both halves when split
        shared_cite_claims = extractor.extract(
            "Self-RAG outputs a retrieval token on demand, "
            "whereas original RAG retrieves a fixed set of passages [2]."
        )
        assert len(shared_cite_claims) == 2
        assert shared_cite_claims[0].cited_ids == [2]
        assert shared_cite_claims[1].cited_ids == [2]

        # Elliptical contrast endings ("does not") must NOT become dangling fragments
        elliptical_claims = extractor.extract(
            "Self-RAG provides segment-level self-assessment citations, "
            "whereas conventional RAG does not [2]."
        )
        assert len(elliptical_claims) == 1
        assert elliptical_claims[0].cited_ids == [2]

    def test_handles_bullet_lists_and_deduplicates(self):
        extractor = ClaimExtractor()
        claims = extractor.extract(
            "- Paris is the capital of France [1].\n"
            "- Paris is the capital of France [2].\n"
            "- The Seine flows through Paris [1]."
        )
        assert len(claims) == 2
        assert claims[0].cited_ids == [1, 2]
        assert claims[1].cited_ids == [1]

    def test_llm_extractor_parses_json_and_falls_back_on_failure(self):
        good_llm = _StubClaimLLM(
            '["Inception was directed by Christopher Nolan [1].", '
            '"Nolan holds dual citizenship [2]."]'
        )
        claims = ClaimExtractor(llm_provider=good_llm, use_llm=True).extract("irrelevant")
        assert len(claims) == 2
        assert claims[0].cited_ids == [1]
        assert claims[1].cited_ids == [2]

        bad_llm = _StubClaimLLM("not valid json", should_fail=True)
        fallback_claims = ClaimExtractor(llm_provider=bad_llm, use_llm=True).extract(
            "Alpha Lab was founded in 1995 [1]."
        )
        assert len(fallback_claims) == 1
        assert fallback_claims[0].claim_text == "Alpha Lab was founded in 1995."
