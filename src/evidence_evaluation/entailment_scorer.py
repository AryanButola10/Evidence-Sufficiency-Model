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

from collections.abc import Callable

from config import get_logger
from src.evidence_evaluation.models import NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)


def default_query_hypothesis(query: str) -> str:
    """
    Convert an interrogative query into a declarative NLI hypothesis.

    MNLI-trained NLI checkpoints (e.g. cross-encoder/nli-deberta-v3-base) are
    trained on declarative premise/hypothesis pairs. Passing a raw '?' question
    as the hypothesis can trigger false contradiction spikes; wrapping questions
    into a declarative statement avoids interrogative syntax artifacts.
    """
    cleaned = query.strip()
    if not cleaned:
        return ""
    if cleaned.endswith("?"):
        return f"This passage provides information to answer: {cleaned[:-1].strip()}."
    if cleaned[-1] not in ".!":
        return f"{cleaned}."
    return cleaned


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
