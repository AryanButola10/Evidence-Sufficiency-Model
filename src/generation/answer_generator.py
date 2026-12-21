"""
src/generation/answer_generator.py

Phase 7 Grounded Answer Generation module.

Consumes selected evidence from Phase 6 (or direct passages), invokes the
provider-agnostic LLMProvider (Ollama or Groq), extracts inline `[N]` citations,
flags any out-of-range citation IDs, and builds safe abstention responses when
AdaptiveDecisionResult.final_decision == "ABSTAIN".
"""
from __future__ import annotations

import re

from config import get_logger
from src.decision.models import AdaptiveDecisionResult
from src.generation.llm_factory import LLMFactory
from src.generation.llm_provider import LLMProvider
from src.generation.models import CitationRef, GeneratedAnswer
from src.generation.prompt_builder import GroundedPromptBuilder
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)

# Matches [1], [2], [1, 2], [1,3]
_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citation_ids(text: str) -> list[int]:
    """Return unique 1-based citation numbers in order of first appearance."""
    seen: set[int] = set()
    ordered: list[int] = []
    for group in _CITATION_GROUP_RE.findall(text or ""):
        for raw_num in group.split(","):
            num = int(raw_num.strip())
            if num not in seen:
                seen.add(num)
                ordered.append(num)
    return ordered


class AnswerGenerator:
    """
    Provider-agnostic grounded answer generator.

    Does not participate in evidence scoring or sufficiency decisions — it runs
    only after Phase 6 produces an AdaptiveDecisionResult.
    """

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        prompt_builder: GroundedPromptBuilder | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        use_eval_model: bool = False,
    ) -> None:
        self._llm = llm_provider
        self._has_custom_llm = llm_provider is not None
        self._use_eval_model = use_eval_model
        self.prompt_builder = prompt_builder or GroundedPromptBuilder()
        self.temperature = temperature
        self.max_tokens = max_tokens

    @property
    def has_custom_llm(self) -> bool:
        """True when an explicit LLMProvider instance was injected."""
        return self._has_custom_llm

    def _get_llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = (
                LLMFactory.create_for_evaluation()
                if self._use_eval_model
                else LLMFactory.create()
            )
        return self._llm

    def build_abstention_answer(self, decision_result: AdaptiveDecisionResult) -> GeneratedAnswer:
        """Build a transparent abstention response without calling the LLM."""
        missing = decision_result.final_evaluation.uncovered_aspects
        has_conflict = decision_result.final_esm.assessment.has_conflict

        details: list[str] = [
            "I cannot provide a reliable factual answer because the retrieved evidence "
            "did not meet the sufficiency threshold."
        ]
        details.append(f"Reason: {decision_result.stop_reason}")
        if missing:
            details.append(f"Missing query aspects: {', '.join(missing)}.")
        if has_conflict:
            details.append("Conflicting statements were detected across retrieved passages.")

        available_sources = [
            CitationRef(
                citation_id=idx,
                chunk_id=p.chunk.chunk_id,
                document_id=p.chunk.document_id,
                document_name=p.chunk.document_name,
                page_number=p.chunk.page_number,
                snippet=p.chunk.preview(160),
            )
            for idx, p in enumerate(decision_result.selected_passages, start=1)
        ]

        return GeneratedAnswer(
            query=decision_result.original_query,
            decision="ABSTAIN",
            answer_text=" ".join(details),
            abstained=True,
            cited_sources=[],
            available_sources=available_sources,
            invalid_citation_ids=[],
            llm_provider=None,
            model=None,
            total_tokens=0,
        )

    def generate(
        self,
        query: str,
        passages: list[RetrievedPassage],
        uncovered_aspects: list[str] | None = None,
        has_conflict: bool = False,
    ) -> GeneratedAnswer:
        """Generate a grounded response with inline citations from passages."""
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if not passages:
            return GeneratedAnswer(
                query=query,
                decision="ABSTAIN",
                answer_text=(
                    "I cannot answer this question because no relevant evidence passages "
                    "were retrieved."
                ),
                abstained=True,
            )

        system_prompt, user_prompt, source_refs = self.prompt_builder.build(
            query=query,
            passages=passages,
            uncovered_aspects=uncovered_aspects,
            has_conflict=has_conflict,
        )

        llm = self._get_llm()
        llm_response = llm.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        answer_text = (llm_response.content or "").strip()
        if not answer_text:
            raise RuntimeError(
                f"LLM provider '{llm_response.provider}' ({llm_response.model}) "
                "returned an empty response."
            )
        parsed_ids = extract_citation_ids(answer_text)
        ref_by_id = {ref.citation_id: ref for ref in source_refs}

        cited_sources = [ref_by_id[cid] for cid in parsed_ids if cid in ref_by_id]
        invalid_ids = [cid for cid in parsed_ids if cid not in ref_by_id]

        if invalid_ids:
            logger.warning(
                "LLM emitted out-of-range citation IDs {ids} (available 1..{n})",
                ids=invalid_ids,
                n=len(source_refs),
            )

        logger.info(
            "Generated grounded answer — provider={prov}, model={mod}, cited={c}/{tot}, tokens={tok}",
            prov=llm_response.provider,
            mod=llm_response.model,
            c=len(cited_sources),
            tot=len(source_refs),
            tok=llm_response.total_tokens_used,
        )

        return GeneratedAnswer(
            query=query,
            decision="ANSWER",
            answer_text=answer_text,
            abstained=False,
            cited_sources=cited_sources,
            available_sources=source_refs,
            invalid_citation_ids=invalid_ids,
            llm_provider=llm_response.provider,
            model=llm_response.model,
            total_tokens=llm_response.total_tokens_used,
        )

    def generate_from_decision(self, decision_result: AdaptiveDecisionResult) -> GeneratedAnswer:
        """Consume Phase 6 AdaptiveDecisionResult -> ABSTAIN cleanly or generate grounded answer."""
        if decision_result.final_decision == "ABSTAIN":
            logger.info(
                "Abstaining from generation per Phase 6 decision (reason='{r}')",
                r=decision_result.stop_reason,
            )
            return self.build_abstention_answer(decision_result)

        return self.generate(
            query=decision_result.original_query,
            passages=decision_result.selected_passages,
            uncovered_aspects=decision_result.final_evaluation.uncovered_aspects,
            has_conflict=decision_result.final_esm.assessment.has_conflict,
        )
