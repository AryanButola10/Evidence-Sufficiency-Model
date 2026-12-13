"""
src/evidence_evaluation/coverage_estimator.py

Dimension 5 of Evidence Evaluation: Query Aspect Coverage.

Measures how much of the query's information requirement is addressed both
per passage and collectively across the retrieved evidence set.

Why collective coverage + uncovered_aspects matter:
    In multi-hop QA (HotpotQA), no single passage may answer the whole query,
    while two complementary passages together cover 100% of query aspects.
    Conversely, if an aspect remains uncovered across all retrieved chunks,
    `uncovered_aspects` directly informs Phase 6 targeted follow-up retrieval.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.retrieval.bm25_retriever import tokenize
from src.retrieval.models import RetrievedPassage

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "may", "might", "must", "of", "on", "or",
    "should", "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "to", "was", "were", "what", "when", "where", "which", "who",
    "whom", "whose", "why", "will", "with", "would",
}

_ENTITY_PHRASE_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9-]+(?:\s+[A-Z][a-zA-Z0-9-]+)+)\b")


@dataclass
class CoverageAnalysis:
    query_aspects: list[str]
    per_passage_coverage: list[float]
    per_passage_matched: list[list[str]]
    collective_coverage: float
    covered_aspects: list[str]
    uncovered_aspects: list[str]


def extract_query_aspects(query: str) -> list[str]:
    """
    Extract normalized key information aspects (phrases and content tokens)
    from a query deterministically without external NLP downloads.
    """
    if not query or not query.strip():
        return []

    aspects: list[str] = []
    seen: set[str] = set()

    # Preserve multi-word capitalized entity phrases first (e.g., "Christopher Nolan")
    for phrase in _ENTITY_PHRASE_RE.findall(query):
        norm = " ".join(tokenize(phrase))
        if norm and norm not in seen:
            aspects.append(norm)
            seen.add(norm)

    # Add remaining non-stopword content tokens (keep >= 2 chars)
    for tok in tokenize(query):
        if tok in _STOPWORDS or len(tok) < 2:
            continue
        # Avoid adding sub-tokens already represented inside a multi-word phrase?
        # Keep single tokens as well if they aren't duplicated as singletons
        if tok not in seen and not any(tok in phrase.split() for phrase in aspects):
            aspects.append(tok)
            seen.add(tok)

    # Fallback if the query consisted solely of stopwords
    if not aspects:
        for tok in tokenize(query):
            if tok not in seen:
                aspects.append(tok)
                seen.add(tok)

    return aspects


class CoverageEstimator:
    """Computes per-passage and collective set-level aspect coverage."""

    def evaluate(self, query: str, passages: list[RetrievedPassage]) -> CoverageAnalysis:
        aspects = extract_query_aspects(query)
        if not aspects or not passages:
            return CoverageAnalysis(
                query_aspects=aspects,
                per_passage_coverage=[0.0] * len(passages),
                per_passage_matched=[[] for _ in passages],
                collective_coverage=0.0,
                covered_aspects=[],
                uncovered_aspects=list(aspects),
            )

        per_passage_cov: list[float] = []
        per_passage_matched: list[list[str]] = []
        all_covered: set[str] = set()

        for passage in passages:
            normalized_text = " ".join(tokenize(passage.chunk.text))
            token_set = set(normalized_text.split())

            matched: list[str] = []
            for aspect in aspects:
                if " " in aspect:
                    # Multi-word phrase check on normalized token stream
                    if f" {aspect} " in f" {normalized_text} ":
                        matched.append(aspect)
                elif aspect in token_set:
                    matched.append(aspect)

            all_covered.update(matched)
            per_passage_matched.append(matched)
            per_passage_cov.append(len(matched) / len(aspects))

        covered_list = [a for a in aspects if a in all_covered]
        uncovered_list = [a for a in aspects if a not in all_covered]
        collective = len(covered_list) / len(aspects)

        return CoverageAnalysis(
            query_aspects=aspects,
            per_passage_coverage=per_passage_cov,
            per_passage_matched=per_passage_matched,
            collective_coverage=collective,
            covered_aspects=covered_list,
            uncovered_aspects=uncovered_list,
        )
