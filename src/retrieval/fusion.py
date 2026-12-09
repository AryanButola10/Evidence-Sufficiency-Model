"""
src/retrieval/fusion.py

Reciprocal Rank Fusion (RRF) and duplicate removal.

Why RRF instead of raw score averaging?
    BM25 scores are unbounded (e.g., 0 to 25+), while cosine similarities from
    BGE-M3 live in [-1, 1]. Averaging raw scores would let BM25 dominate unless
    calibrated per corpus. RRF (Cormack et al., 2009) depends only on ranks:

        RRF(d) = sum_{r in retrievers}  weight_r / (k + rank_r(d))

    with k = 60 as the standard damping constant.
"""
from __future__ import annotations

from config import get_logger
from src.retrieval.models import RetrievedPassage

logger = get_logger(__name__)


def _normalize_text_key(text: str) -> str:
    """Normalize whitespace and casing for near-exact duplicate detection."""
    return " ".join(text.lower().split())


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedPassage]],
    weights: list[float] | None = None,
    rrf_k: int = 60,
    deduplicate_text: bool = True,
    top_k: int | None = None,
) -> tuple[list[RetrievedPassage], int]:
    """
    Fuse multiple ranked passage lists with Reciprocal Rank Fusion and remove duplicates.

    Args:
        ranked_lists:     List of ranked RetrievedPassage lists (e.g., [bm25, semantic]).
        weights:          Optional per-list weights (defaults to equal weights of 1.0).
        rrf_k:            RRF smoothing constant (standard value: 60).
        deduplicate_text: If True, also deduplicates distinct chunk_ids whose
                          normalized text is identical, keeping the higher-RRF item.
        top_k:            Optional cap on returned fused passages.

    Returns:
        Tuple of (fused_passages sorted descending by rrf_score, duplicates_removed_count).
    """
    if rrf_k < 0:
        raise ValueError(f"rrf_k must be non-negative, got {rrf_k}")
    if not ranked_lists:
        return [], 0

    if weights is None:
        list_weights = [1.0] * len(ranked_lists)
    else:
        if len(weights) != len(ranked_lists):
            raise ValueError(
                f"weights length ({len(weights)}) must match ranked_lists length ({len(ranked_lists)})"
            )
        list_weights = list(weights)

    merged_by_id: dict[str, RetrievedPassage] = {}
    rrf_scores: dict[str, float] = {}
    id_duplicates = 0

    for ranked, weight in zip(ranked_lists, list_weights):
        seen_in_list: set[str] = set()
        for idx, passage in enumerate(ranked, start=1):
            cid = passage.chunk.chunk_id
            if cid in seen_in_list:
                id_duplicates += 1
                continue
            seen_in_list.add(cid)

            rank = passage.rank if passage.rank > 0 else idx
            contribution = weight / (rrf_k + rank)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + contribution

            if cid not in merged_by_id:
                merged_by_id[cid] = RetrievedPassage(
                    chunk=passage.chunk,
                    score=0.0,
                    rank=0,
                    method="rrf",
                    bm25_score=passage.bm25_score,
                    semantic_score=passage.semantic_score,
                    rrf_score=0.0,
                    rerank_score=passage.rerank_score,
                )
            else:
                id_duplicates += 1
                existing = merged_by_id[cid]
                if existing.bm25_score is None and passage.bm25_score is not None:
                    existing.bm25_score = passage.bm25_score
                if existing.semantic_score is None and passage.semantic_score is not None:
                    existing.semantic_score = passage.semantic_score

    # Sort all merged unique chunk IDs by fused RRF score descending
    fused = list(merged_by_id.values())
    for passage in fused:
        fused_score = rrf_scores[passage.chunk.chunk_id]
        passage.rrf_score = fused_score
        passage.score = fused_score

    fused.sort(key=lambda p: p.score, reverse=True)

    # Optional text-level deduplication (e.g., if the same PDF was uploaded twice)
    text_duplicates = 0
    if deduplicate_text:
        deduped: list[RetrievedPassage] = []
        seen_texts: set[str] = set()
        for passage in fused:
            text_key = _normalize_text_key(passage.chunk.text)
            if text_key in seen_texts:
                text_duplicates += 1
                continue
            seen_texts.add(text_key)
            deduped.append(passage)
        fused = deduped

    if top_k is not None and top_k >= 0:
        fused = fused[:top_k]

    for new_rank, passage in enumerate(fused, start=1):
        passage.rank = new_rank

    total_removed = id_duplicates + text_duplicates
    logger.debug(
        "RRF fused {n} passages (removed {dup} duplicates)",
        n=len(fused),
        dup=total_removed,
    )
    return fused, total_removed
