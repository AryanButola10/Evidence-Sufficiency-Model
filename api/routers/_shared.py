"""
api/routers/_shared.py

Shared router helpers for syncing document chunks into retrieval backends and
applying per-request ESM strategy/ablation overrides.
"""
from __future__ import annotations

from dataclasses import replace

from fastapi import HTTPException, status

from api.dependencies import InMemoryDocumentStore
from src.evidence_sufficiency.esm_config import AggregationStrategy, SignalName
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalMode


def sync_retriever_with_store(
    store: InMemoryDocumentStore,
    retriever: HybridRetriever,
    mode: RetrievalMode,
) -> None:
    """Sync any unindexed chunks from `store` into the active retrieval backend(s)."""
    chunks = store.get_all_chunks()
    try:
        if chunks:
            if mode == "bm25":
                retriever.bm25.index_chunks(chunks)
            elif mode == "semantic":
                retriever.semantic.index_chunks(chunks)
            else:
                retriever.index_chunks(chunks)

        if retriever.total_indexed_chunks == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No indexed chunks available. Upload a document first.",
            )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


def resolve_esm_override(
    base_esm: EvidenceSufficiencyModel,
    strategy: AggregationStrategy | None,
    disabled_signals: list[SignalName] | None,
) -> EvidenceSufficiencyModel:
    """Build a per-request EvidenceSufficiencyModel when overrides are provided."""
    if strategy is None and disabled_signals is None:
        return base_esm

    new_disabled = (
        frozenset(disabled_signals)
        if disabled_signals is not None
        else base_esm.config.disabled_signals
    )
    try:
        override_cfg = replace(
            base_esm.config,
            strategy=strategy or base_esm.config.strategy,
            disabled_signals=new_disabled,
        )
        return EvidenceSufficiencyModel(config=override_cfg)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
