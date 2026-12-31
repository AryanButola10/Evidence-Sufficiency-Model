"""
src/generation/prompt_builder.py

Evidence-grounded prompt construction for Phase 7 Answer Generation.

Formats selected DocumentChunks as numbered sources `[1]`, `[2]`, ... and
instructs the LLM to cite inline and refuse unsupported speculation.
"""
from __future__ import annotations

from src.generation.models import CitationRef
from src.retrieval.models import RetrievedPassage

DEFAULT_SYSTEM_PROMPT = (
    "You are a reliability-oriented research assistant. Follow these rules strictly:\n"
    "1. Base every factual statement ONLY on the provided numbered evidence passages.\n"
    "2. Connect facts across passages directly when they share an entity "
    "(e.g., if one passage names a person and another states their attribute, state both clearly).\n"
    "3. Write short, direct factual sentences without meta-commentary about missing details.\n"
    "4. Put the exact matching citation tag inside EACH sentence right before the period\n"
    "   (e.g. '...seq2seq model [1].'). Never put a separate citations list at the end.\n"
    "5. Do NOT invent names, dates, numbers, or facts from outside the passages."
)


class GroundedPromptBuilder:
    """Builds grounded system/user prompts and structured citation maps."""

    def __init__(self, system_prompt: str | None = None) -> None:
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT

    def build(
        self,
        query: str,
        passages: list[RetrievedPassage],
        uncovered_aspects: list[str] | None = None,
        has_conflict: bool = False,
    ) -> tuple[str, str, list[CitationRef]]:
        """
        Format query and evidence passages into (system_prompt, user_prompt, source_refs).
        """
        if not query or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        if not passages:
            raise ValueError("At least one passage is required to build a grounded prompt.")

        source_refs: list[CitationRef] = []
        blocks: list[str] = []

        for idx, passage in enumerate(passages, start=1):
            chunk = passage.chunk
            page_str = f"page {chunk.page_number}" if chunk.page_number is not None else "page N/A"
            source_refs.append(
                CitationRef(
                    citation_id=idx,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    page_number=chunk.page_number,
                    snippet=chunk.preview(160),
                )
            )
            blocks.append(
                f"[{idx}] Source: {chunk.document_name} ({page_str})\n"
                f"{chunk.text.strip()}\n"
                f"[/{idx}]"
            )

        notes: list[str] = []
        if uncovered_aspects:
            notes.append(
                "Note: The following query aspects were not fully matched in retrieved text: "
                + ", ".join(uncovered_aspects)
                + ". Only state facts directly supported by the passages."
            )
        if has_conflict:
            notes.append(
                "Note: Potential disagreement was detected across sources. "
                "Report discrepancies transparently with citations."
            )

        notes_block = ("\n\n" + "\n".join(notes)) if notes else ""
        evidence_block = "\n\n".join(blocks)

        user_prompt = (
            f"Question:\n{query.strip()}\n\n"
            f"Retrieved Evidence:\n{evidence_block}"
            f"{notes_block}\n\n"
            "Answer the question directly using short factual sentences built ONLY from "
            "the passages above. Put the matching [1]..[K] citation tag inside every sentence "
            "right before the period (do not list citations at the end)."
        )
        return self.system_prompt, user_prompt, source_refs
