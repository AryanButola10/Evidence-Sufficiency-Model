"""
src/evidence_evaluation/contradiction_detector.py

Dimension 3 of Evidence Evaluation: Contradiction Detection.

Detects two forms of conflict:
    1. Inter-passage contradiction: pairs of top retrieved passages that make
       incompatible statements (e.g., different dates, numbers, or claims).
    2. Query-passage contradiction: passages whose NLI contradiction score against
       the query/premise is elevated.

Inter-passage checking is bounded to the top `max_passages` (default 5) so
pairwise NLI calls remain O(N^2) with N <= 5 (at most 10 unordered / 20 directed
pairs), keeping latency fast on Apple Silicon M4.
"""
from __future__ import annotations

from config import get_logger
from src.evidence_evaluation.models import ContradictionConflict, NLIProbs
from src.evidence_evaluation.nli_backend import BaseNLIBackend, DeBERTaNLIBackend
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)


class ContradictionDetector:
    """
    Pairwise NLI contradiction detector across retrieved passages.

    By default (`include_query_contradiction=False`), contradiction is measured
    strictly between retrieved declarative passages (p_i vs p_j). Query-level
    NLI contradiction against raw interrogative questions is excluded by default
    because MNLI-trained models (like DeBERTa-v3) often assign high contradiction
    scores when pairing a declarative passage with an interrogative question.
    """

    def __init__(
        self,
        nli_backend: BaseNLIBackend | None = None,
        conflict_threshold: float = 0.50,
        max_passages: int = 5,
        include_query_contradiction: bool = False,
    ) -> None:
        if not 0.0 <= conflict_threshold <= 1.0:
            raise ValueError("conflict_threshold must be in [0.0, 1.0].")
        if max_passages < 1:
            raise ValueError("max_passages must be >= 1.")
        self.nli_backend: BaseNLIBackend = nli_backend or DeBERTaNLIBackend()
        self.conflict_threshold = conflict_threshold
        self.max_passages = max_passages
        self.include_query_contradiction = include_query_contradiction

    def detect(
        self,
        query: str,
        passages: list[RetrievedPassage],
        query_nli_probs: list[NLIProbs] | None = None,
    ) -> tuple[list[float], list[ContradictionConflict]]:
        """
        Compute per-passage contradiction scores and record pairwise conflicts.

        Returns:
            Tuple of:
                - per_passage_contradiction: list[float] aligned with `passages`
                - conflicts: list[ContradictionConflict] sorted descending by severity
        """
        if not passages:
            return [], []

        if self.include_query_contradiction and query_nli_probs:
            per_passage = [
                float(query_nli_probs[i].contradiction) if i < len(query_nli_probs) else 0.0
                for i in range(len(passages))
            ]
        else:
            per_passage = [0.0 for _ in passages]

        checked_count = min(len(passages), self.max_passages)
        if checked_count < 2:
            return per_passage, []

        # Build both directions (i -> j and j -> i) for symmetric conflict assessment
        index_pairs: list[tuple[int, int]] = []
        text_pairs: list[tuple[str, str]] = []
        for i in range(checked_count):
            for j in range(i + 1, checked_count):
                index_pairs.append((i, j))
                text_pairs.append((passages[i].chunk.text, passages[j].chunk.text))
                text_pairs.append((passages[j].chunk.text, passages[i].chunk.text))

        nli_outputs = self.nli_backend.predict_pairs(text_pairs)

        conflicts: list[ContradictionConflict] = []
        for pair_idx, (i, j) in enumerate(index_pairs):
            fwd = nli_outputs[2 * pair_idx].contradiction
            rev = nli_outputs[2 * pair_idx + 1].contradiction
            pair_score = max(float(fwd), float(rev))

            per_passage[i] = max(per_passage[i], pair_score)
            per_passage[j] = max(per_passage[j], pair_score)

            if pair_score >= self.conflict_threshold:
                conflicts.append(
                    ContradictionConflict(
                        chunk_id_a=passages[i].chunk.chunk_id,
                        chunk_id_b=passages[j].chunk.chunk_id,
                        contradiction_score=pair_score,
                        document_a=passages[i].chunk.document_name,
                        document_b=passages[j].chunk.document_name,
                        snippet_a=passages[i].chunk.preview(120),
                        snippet_b=passages[j].chunk.preview(120),
                    )
                )

        conflicts.sort(key=lambda c: c.contradiction_score, reverse=True)
        logger.debug(
            "Contradiction check across {n} passages found {k} conflicts (max={m:.3f})",
            n=checked_count,
            k=len(conflicts),
            m=max(per_passage, default=0.0),
        )
        return per_passage, conflicts
