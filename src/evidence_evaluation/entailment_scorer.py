"""
src/evidence_evaluation/entailment_scorer.py

Dimension 2 of Evidence Evaluation: NLI Entailment.

Estimates whether each retrieved passage entails/supports the information
requirement expressed by the query, using a shared DeBERTa-v3 NLI backend.

Research note:
    Pre-generation query-passage NLI evaluates P(entailment | premise=passage,
    hypothesis=query) before any LLM answer exists. Because queries are often
    questions rather than declarative claims, this serves as an empirical support
    proxy rather than exact claim entailment (which runs post-generation in Phase 8).
"""
from __future__ import annotations

import re
from collections.abc import Callable

from config import get_logger
from src.evidence_evaluation.coverage_estimator import extract_query_aspects
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)

_WHAT_ATTR_RE = re.compile(
    r"^what\s+(.+?)\s+(is|was|are|were)\s+(?:(the|a|an)\s+)?(.+)$",
    re.IGNORECASE,
)
_AUX_VERB_WH_RE = re.compile(
    r"^(when|where|why|how)\s+(is|was|are|were)\s+(.+?)\s+"
    r"(located|founded|built|born|directed|created|established|made|written|"
    r"discovered|invented|held|done|used|evaluated)(.*)$",
    re.IGNORECASE,
)
_WHO_Q_RE = re.compile(r"^who\s+(.+)$", re.IGNORECASE)


def default_query_hypothesis(query: str) -> str:
    """
    Convert an interrogative query into a natural declarative NLI hypothesis.

    MNLI-trained NLI checkpoints (e.g. cross-encoder/nli-deberta-v3-base) are
    trained on declarative premise/hypothesis pairs. Converting structured WH
    questions (e.g. "What nationality was the director of Inception?") into
    natural existential statements ("The nationality of the director of Inception
    was stated.") lets DeBERTa-v3 evaluate both single-passage and combined
    multi-hop entailment accurately without interrogative syntax artifacts.
    """
    cleaned = query.strip().strip("\"'“”‘’").strip()
    if not cleaned:
        return ""
    if not cleaned.endswith("?"):
        return cleaned if cleaned[-1] in ".!" else f"{cleaned}."

    core = cleaned[:-1].strip()
    if not core:
        return ""

    # Pattern 1: "What <attribute> is/was <subject>?" -> "The <attribute> of [det] <subject> was stated."
    m_what = _WHAT_ATTR_RE.match(core)
    if m_what:
        attr = m_what.group(1).strip()
        aux = m_what.group(2).lower()
        det = m_what.group(3)
        subj = m_what.group(4).strip()
        if len(attr.split()) <= 4 and subj:
            subj_phrase = f"{det.lower()} {subj}" if det else subj
            return f"The {attr} of {subj_phrase} {aux} stated."

    # Pattern 2: "When/Where/Why/How is/was <subject> <past-participle>?" -> "<Subject> <aux> <verb>."
    m_aux = _AUX_VERB_WH_RE.match(core)
    if m_aux:
        aux = m_aux.group(2).lower()
        subj = m_aux.group(3).strip()
        verb = m_aux.group(4).lower()
        tail = m_aux.group(5) or ""
        return f"{subj} {aux} {verb}{tail}.".replace("..", ".")

    # Pattern 3: "Who <predicate>?" -> "It is known who <predicate>."
    m_who = _WHO_Q_RE.match(core)
    if m_who:
        rest = m_who.group(1).strip()
        if rest:
            return f"It is known who {rest}."

    # Pattern 4: Compound or natural WH queries with >=3 non-stopword aspects
    # (e.g., "where did Aryan complete his internship and what was his timeline?")
    aspects = extract_query_aspects(core)
    if len(aspects) >= 3:
        topic_phrase = " ".join(aspects)
        return f"Information about {topic_phrase} is provided."

    # Safe fallback for open-ended queries like "What is RAG?" or short queries
    return f"This passage provides information to answer: {core}."


class EntailmentScorer:
    """Computes NLI probability distributions for (passage, query) pairs."""

    def __init__(
        self,
        nli_backend: BaseNLIBackend | None = None,
        hypothesis_formatter: Callable[[str], str] | None = None,
    ) -> None:
        self.nli_backend: BaseNLIBackend = nli_backend or DeBERTaNLIBackend()
        self.hypothesis_formatter = hypothesis_formatter or default_query_hypothesis

    def score_passages(self, query: str, passages: list[RetrievedPassage]) -> list[NLIProbs]:
        """Return NLIProbs(entailment, neutral, contradiction) for each passage."""
        if not passages:
            return []
        if not query or not query.strip():
            return [NLIProbs(entailment=0.0, neutral=1.0, contradiction=0.0) for _ in passages]

        hypothesis = self.hypothesis_formatter(query)
        pairs = [(p.chunk.text, hypothesis) for p in passages]
        results = self.nli_backend.predict_pairs(pairs)

        logger.debug(
            "Scored entailment for {n} passages (max_ent={m:.3f})",
            n=len(results),
            m=max((r.entailment for r in results), default=0.0),
        )
        return results

    def score_collective(
        self,
        query: str,
        passages: list[RetrievedPassage],
        max_passages: int = 5,
    ) -> NLIProbs:
        """
        Evaluate joint multi-hop entailment over combined retrieved passages.

        In multi-hop QA (e.g. HotpotQA), no single chunk may entail the full query,
        yet concatenating the retrieved chunks jointly entails the answer premise.
        """
        if not passages or not query or not query.strip():
            return NLIProbs(entailment=0.0, neutral=1.0, contradiction=0.0)

        selected = [p.chunk.text.strip() for p in passages[:max_passages] if p.chunk.text.strip()]
        if not selected:
            return NLIProbs(entailment=0.0, neutral=1.0, contradiction=0.0)

        # Keep combined premise within ~360 words (~470 tokens) so DeBERTa-v3's 512-token
        # limit never silently truncates later hops (Passages 2..K).
        per_passage_budget = max(60, 360 // len(selected))
        snippets = [" ".join(text.split()[:per_passage_budget]) for text in selected]
        combined_premise = " ".join(snippets)

        hypothesis = self.hypothesis_formatter(query)
        prob = self.nli_backend.predict_pair(combined_premise, hypothesis)
        logger.debug(
            "Scored collective multi-hop entailment across {n} passages (ent={e:.3f})",
            n=min(len(passages), max_passages),
            e=prob.entailment,
        )
        return prob
