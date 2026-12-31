"""
src/verification/claim_extractor.py

Extracts atomic factual claims from generated answers for Phase 8 verification.

Supports:
1. Fast, deterministic rule-based sentence and independent-clause extraction
   (abbreviation-safe, citation-preserving, strips `[N]` markers from claim text
   so downstream DeBERTa-v3 NLI scores clean natural language).
2. Optional LLM-assisted decomposition when an LLMProvider is explicitly passed,
   with automatic fallback to rule-based extraction on parse or provider failure.
"""
from __future__ import annotations

import json
import re

from config import get_logger
from src.generation.answer_generator import extract_citation_ids
from src.generation.llm_provider import LLMProvider
from src.verification.models import ExtractedClaim

logger = get_logger(__name__)

_CITATION_TAG_RE = re.compile(r"\s*\[(?:\d+(?:\s*,\s*\d+)*)\]")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_MULTISPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")

# Common abbreviations that must not trigger sentence breaks
_ABBREVIATIONS = (
    "dr",
    "mr",
    "mrs",
    "ms",
    "prof",
    "sr",
    "jr",
    "vs",
    "etc",
    "eg",
    "e.g",
    "ie",
    "i.e",
    "fig",
    "no",
    "pp",
    "st",
    "vol",
    "al",
    "u.s",
    "u.k",
)

# Finite verbs / auxiliaries indicating an independent factual clause on RHS of "and"
_CLAUSE_VERB_RE = re.compile(
    r"\b(is|are|was|were|be|been|has|have|had|do|does|did|can|could|will|would|"
    r"may|might|holds|hold|won|wins|directed|directs|founded|created|built|"
    r"established|located|published|reported|showed|indicated|stated|contains|"
    r"includes|produces|uses|evaluates|combines|requires|supports|contradicts|"
    r"critiques|retrieves|generates|improves|compares|differs|relies|depends)\b",
    re.IGNORECASE,
)

# Elliptical predicate endings (e.g., "whereas conventional RAG does not")
# must not be split into context-free fragments that fail NLI in isolation.
_ELLIPTICAL_END_RE = re.compile(
    r"(?:\b(?:do|does|did|is|are|was|were|has|have|had|can|could|will|would|may|might|should|must)"
    r"(?:\s+not)?|\b(?:don't|doesn't|didn't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|"
    r"cannot|can't|couldn't|won't|wouldn't|shouldn't|mustn't))[.!?]?$",
    re.IGNORECASE,
)

# Non-factual boilerplate / refusal phrases to ignore if emitted alone
_META_ONLY_RE = re.compile(
    r"^(?:i\s+cannot\s+provide\s+a\s+reliable\s+factual\s+answer|"
    r"based\s+on\s+the\s+(?:provided\s+)?evidence\s+only,?)$",
    re.IGNORECASE,
)


def _protect_dots(text: str) -> str:
    """Temporarily replace non-sentence-ending periods (decimals, abbreviations)."""
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", text)
    # Multi-letter dotted acronyms like U.S. or Ph.D.
    protected = re.sub(r"\b([A-Za-z])\.([A-Za-z])\.", r"\1<DOT>\2<DOT>", protected)
    for abbr in _ABBREVIATIONS:
        escaped = re.escape(abbr)
        protected = re.sub(
            rf"\b({escaped})\.",
            r"\1<DOT>",
            protected,
            flags=re.IGNORECASE,
        )
    return protected


def _restore_dots(text: str) -> str:
    return text.replace("<DOT>", ".")


def _clean_claim_text(raw: str) -> str:
    """Remove inline citation markers `[1]`/`[1, 2]` and normalize whitespace/punctuation."""
    without_cites = _CITATION_TAG_RE.sub("", raw)
    collapsed = _MULTISPACE_RE.sub(" ", without_cites).strip()
    collapsed = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", collapsed)
    # Strip trailing dangling comma/semicolon from clause splits
    collapsed = collapsed.strip(" \t\r\n;:")
    return collapsed


def _split_into_sentences(text: str) -> list[str]:
    """Split multi-line / multi-sentence text cleanly while preserving citations."""
    sentences: list[str] = []
    for raw_line in text.splitlines():
        line = _LIST_PREFIX_RE.sub("", raw_line).strip()
        if not line:
            continue
        protected = _protect_dots(line)
        # Split on ., !, ? followed by whitespace and either start of next sentence or quote
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", protected)
        for part in parts:
            restored = _restore_dots(part).strip()
            if restored:
                sentences.append(restored)
    return sentences


def _split_compound_clauses(sentence: str) -> list[str]:
    """
    Conservatively split compound sentences on `; ` or `, and ` / ` [N] and ` when
    both halves form meaningful independent clauses (avoids breaking noun phrases
    like 'British and American dual nationality').
    """
    # Step 1: semicolon splits
    segments = [seg.strip() for seg in re.split(r"\s*;\s+", sentence) if seg.strip()]

    final_clauses: list[str] = []
    for seg in segments:
        # Check for ", and/whereas/while/but " or citation before conjunctions
        match = re.search(
            r",\s+(?:and|whereas|while|but)\s+|(?<=\])\s+(?:and|whereas|while|but)\s+",
            seg,
            re.IGNORECASE,
        )
        if match:
            sep_word = match.group(0).lower()
            left = seg[: match.start()].strip()
            right = seg[match.end() :].strip()
            left_clean = _clean_claim_text(left)
            right_clean = _clean_claim_text(right)
            is_contrast_marker = "whereas" in sep_word or "while" in sep_word
            if (
                len(left_clean.split()) >= 4
                and len(right_clean.split()) >= 4
                and not _ELLIPTICAL_END_RE.search(right_clean)
                and (
                    is_contrast_marker
                    or (
                        _CLAUSE_VERB_RE.search(left_clean)
                        and _CLAUSE_VERB_RE.search(right_clean)
                    )
                )
            ):
                final_clauses.extend([left, right])
                continue
        final_clauses.append(seg)

    return final_clauses


class ClaimExtractor:
    """
    Decomposes a generated answer into atomic factual claims with citation links.

    Deterministic rule-based extraction runs by default so verification adds zero
    extra LLM latency and remains reproducible in offline tests and benchmarks.
    """

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        use_llm: bool = False,
        split_compound_clauses: bool = True,
        min_claim_words: int = 3,
    ) -> None:
        self.llm_provider = llm_provider
        self.use_llm = use_llm and llm_provider is not None
        self.split_compound_clauses = split_compound_clauses
        self.min_claim_words = max(1, min_claim_words)

    def extract(self, answer_text: str) -> list[ExtractedClaim]:
        """Extract ordered, deduplicated atomic claims from generated answer text."""
        cleaned = (answer_text or "").strip()
        if not cleaned:
            return []

        if self.use_llm and self.llm_provider is not None:
            llm_claims = self._extract_with_llm(cleaned)
            if llm_claims:
                return llm_claims
            logger.warning("LLM claim extraction returned no claims; falling back to rule extractor.")

        return self._extract_rule_based(cleaned)

    def _extract_rule_based(self, answer_text: str) -> list[ExtractedClaim]:
        sentences = _split_into_sentences(answer_text)
        claims: list[ExtractedClaim] = []
        seen_norm: dict[str, ExtractedClaim] = {}

        for sentence in sentences:
            sentence_cites = extract_citation_ids(sentence)
            clauses = _split_compound_clauses(sentence) if self.split_compound_clauses else [sentence]
            shared_trailing_cites = (
                sentence_cites
                if len(clauses) > 1
                and sentence_cites
                and not any(extract_citation_ids(c) for c in clauses[:-1])
                else []
            )

            for clause in clauses:
                clause_cites = extract_citation_ids(clause)
                # Inherit sentence-level citations when unsplit, or when a trailing
                # citation sits only at the end of a multi-clause sentence.
                effective_cites = clause_cites or (
                    sentence_cites if len(clauses) == 1 else shared_trailing_cites
                )
                claim_text = _clean_claim_text(clause)
                if not claim_text or _META_ONLY_RE.match(claim_text):
                    continue
                if len(claim_text.split()) < self.min_claim_words:
                    continue

                # Ensure clean ending punctuation
                if claim_text[-1] not in ".!?":
                    claim_text = f"{claim_text}."

                norm_key = re.sub(r"\W+", " ", claim_text.lower()).strip()
                if norm_key in seen_norm:
                    existing = seen_norm[norm_key]
                    for cid in effective_cites:
                        if cid not in existing.cited_ids:
                            existing.cited_ids.append(cid)
                    continue

                claim = ExtractedClaim(
                    claim_id=len(claims) + 1,
                    claim_text=claim_text,
                    cited_ids=list(effective_cites),
                    source_sentence=sentence,
                )
                claims.append(claim)
                seen_norm[norm_key] = claim

        logger.debug("Extracted {count} atomic claim(s) via rule-based extractor", count=len(claims))
        return claims

    def _extract_with_llm(self, answer_text: str) -> list[ExtractedClaim]:
        """Optional LLM-assisted atomic claim decomposition with JSON parsing."""
        assert self.llm_provider is not None
        prompt = (
            "Break the following answer into atomic, self-contained factual claims.\n"
            "Preserve any inline citation numbers [1], [2] belonging to each claim.\n"
            "Return ONLY a JSON array of strings, with no markdown fences or extra text.\n\n"
            f"Answer:\n{answer_text}"
        )
        try:
            response = self.llm_provider.generate(
                prompt=prompt,
                system_prompt="You are a precise factual claim decomposition assistant.",
                temperature=0.0,
                max_tokens=512,
            )
            raw = response.content.strip()
            # Strip optional markdown code fences if emitted
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE | re.DOTALL)
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                return []
        except Exception as exc:
            logger.warning("LLM claim extraction failed ({err}); using rule fallback.", err=str(exc))
            return []

        claims: list[ExtractedClaim] = []
        seen_norm: set[str] = set()
        for item in parsed:
            if not isinstance(item, str):
                continue
            cites = extract_citation_ids(item)
            text = _clean_claim_text(item)
            if not text or len(text.split()) < self.min_claim_words:
                continue
            if text[-1] not in ".!?":
                text = f"{text}."
            norm_key = re.sub(r"\W+", " ", text.lower()).strip()
            if norm_key in seen_norm:
                continue
            seen_norm.add(norm_key)
            claims.append(
                ExtractedClaim(
                    claim_id=len(claims) + 1,
                    claim_text=text,
                    cited_ids=cites,
                    source_sentence=item.strip(),
                )
            )
        return claims
