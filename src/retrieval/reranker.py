"""
src/retrieval/reranker.py

Cross-encoder reranking using BAAI/bge-reranker-base.

Why rerank after RRF?
    Bi-encoders (BGE-M3) and BM25 score query and document independently,
    trading cross-attention accuracy for speed. A cross-encoder feeds
    (query, passage) jointly through transformer attention layers to produce
    much sharper relevance rankings over the top candidate set.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

from config import get_logger, settings
from src.retrieval.models import RetrievedPassage
from src.retrieval.semantic_retriever import resolve_torch_device

logger = get_logger(__name__)


def _sigmoid(logit: float) -> float:
    """Map raw cross-encoder logit smoothly to (0, 1) without overflow."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


class BaseReranker(ABC):
    """Abstract cross-encoder reranker interface (mockable in unit tests)."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """Score and reorder passages for a query."""


class BGEReranker(BaseReranker):
    """
    Lazy-loaded BGE cross-encoder reranker via sentence-transformers.

    Hardware note:
        BAAI/bge-reranker-base uses ~0.5-1.1 GB RAM on Apple Silicon MPS/CPU
        and is loaded only on the first rerank() call.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name or settings.reranker_model
        self.preferred_device = device or settings.reranker_device
        self.batch_size = batch_size
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for BGEReranker. "
                "Install it with: uv pip install sentence-transformers torch"
            ) from exc

        resolved_device = resolve_torch_device(self.preferred_device)
        logger.info(
            "Loading reranker model '{model}' on device='{device}'",
            model=self.model_name,
            device=resolved_device,
        )
        # Disable CrossEncoder's built-in activation so predict() returns raw logits
        # and _sigmoid() in rerank() applies a single logit-to-probability mapping.
        self._model = CrossEncoder(
            self.model_name,
            device=resolved_device,
            activation_fn=torch.nn.Identity(),
        )
        return self._model

    def rerank(
        self,
        query: str,
        passages: list[RetrievedPassage],
        top_k: int | None = None,
    ) -> list[RetrievedPassage]:
        """Score (query, passage.chunk.text) pairs and return passages sorted descending."""
        if not passages or not query or not query.strip():
            return []

        model = self._load_model()
        pairs = [(query, p.chunk.text) for p in passages]
        raw_scores = model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )

        reranked: list[RetrievedPassage] = []
        for passage, raw_score in zip(passages, raw_scores):
            norm_score = _sigmoid(float(raw_score))
            reranked.append(
                RetrievedPassage(
                    chunk=passage.chunk,
                    score=norm_score,
                    rank=0,
                    method="reranked",
                    bm25_score=passage.bm25_score,
                    semantic_score=passage.semantic_score,
                    rrf_score=passage.rrf_score,
                    rerank_score=norm_score,
                )
            )

        reranked.sort(key=lambda p: p.score, reverse=True)
        if top_k is not None and top_k >= 0:
            reranked = reranked[:top_k]

        for rank_idx, passage in enumerate(reranked, start=1):
            passage.rank = rank_idx

        logger.debug(
            "Reranked {n} candidates → returned {k} passages",
            n=len(passages),
            k=len(reranked),
        )
        return reranked
