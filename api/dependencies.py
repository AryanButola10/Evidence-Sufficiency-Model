"""
api/dependencies.py

Shared FastAPI dependencies — in-memory document store for Phase 2.

In Phase 3, the DocumentStore will be replaced by Qdrant (vector DB)
for persistent storage. This in-memory version is for development only.

Usage in routers:
    from api.dependencies import get_document_store
    store: DocumentStore = Depends(get_document_store)
"""
from __future__ import annotations

from fastapi import Depends

from src.decision.models import AdaptiveDecisionConfig
from src.document_processing.metadata_manager import DocumentChunk, ProcessedDocument
from src.evidence_evaluation.evidence_evaluator import EvidenceEvaluator
from src.evidence_sufficiency.esm_model import EvidenceSufficiencyModel
from src.generation.answer_generator import AnswerGenerator
from src.orchestration.pipeline import AdaptiveRAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.verification.claim_verifier import ClaimVerifier
from src.verification.provenance_mapper import ProvenanceMapper


class InMemoryDocumentStore:
    """
    Thread-safe in-memory store for processed documents.

    Stores ProcessedDocument objects keyed by document_id.
    This will be replaced by Qdrant in Phase 3.
    """

    def __init__(self) -> None:
        self._documents: dict[str, ProcessedDocument] = {}

    def add_document(self, doc: ProcessedDocument) -> None:
        self._documents[doc.document_id] = doc

    def get_document(self, document_id: str) -> ProcessedDocument | None:
        return self._documents.get(document_id)

    def delete_document(self, document_id: str) -> bool:
        return self._documents.pop(document_id, None) is not None

    def list_documents(self) -> list[ProcessedDocument]:
        return list(self._documents.values())

    def get_chunks(self, document_id: str) -> list[DocumentChunk]:
        doc = self._documents.get(document_id)
        return doc.chunks if doc else []

    def get_all_chunks(self) -> list[DocumentChunk]:
        chunks = []
        for doc in self._documents.values():
            chunks.extend(doc.chunks)
        return chunks

    @property
    def total_documents(self) -> int:
        return len(self._documents)

    @property
    def total_chunks(self) -> int:
        return sum(len(doc.chunks) for doc in self._documents.values())


# Singleton store — lives for the duration of the server process
_document_store = InMemoryDocumentStore()
_hybrid_retriever: HybridRetriever | None = None
_evidence_evaluator: EvidenceEvaluator | None = None
_esm_model: EvidenceSufficiencyModel | None = None
_adaptive_config: AdaptiveDecisionConfig | None = None
_answer_generator: AnswerGenerator | None = None


def get_document_store() -> InMemoryDocumentStore:
    """FastAPI dependency that returns the shared document store."""
    return _document_store


def get_hybrid_retriever() -> HybridRetriever:
    """FastAPI dependency returning the shared HybridRetriever instance."""
    global _hybrid_retriever
    if _hybrid_retriever is None:
        _hybrid_retriever = HybridRetriever()
    return _hybrid_retriever


def get_evidence_evaluator() -> EvidenceEvaluator:
    """FastAPI dependency returning the shared EvidenceEvaluator instance."""
    global _evidence_evaluator
    if _evidence_evaluator is None:
        _evidence_evaluator = EvidenceEvaluator()
    return _evidence_evaluator


def get_esm_model() -> EvidenceSufficiencyModel:
    """FastAPI dependency returning the shared EvidenceSufficiencyModel instance."""
    global _esm_model
    if _esm_model is None:
        _esm_model = EvidenceSufficiencyModel()
    return _esm_model


def get_answer_generator() -> AnswerGenerator:
    """FastAPI dependency returning the shared AnswerGenerator instance."""
    global _answer_generator
    if _answer_generator is None:
        _answer_generator = AnswerGenerator()
    return _answer_generator


def get_provenance_mapper(
    evaluator: EvidenceEvaluator = Depends(get_evidence_evaluator),
) -> ProvenanceMapper:
    """FastAPI dependency returning a ProvenanceMapper sharing the active NLI backend."""
    return ProvenanceMapper(claim_verifier=ClaimVerifier(nli_backend=evaluator.nli_backend))


def get_adaptive_pipeline() -> AdaptiveRAGPipeline:
    """FastAPI dependency building an AdaptiveRAGPipeline from shared components."""
    global _adaptive_config
    if _adaptive_config is None:
        _adaptive_config = AdaptiveDecisionConfig()
    evaluator = get_evidence_evaluator()
    return AdaptiveRAGPipeline(
        retriever=get_hybrid_retriever(),
        evaluator=evaluator,
        esm_model=get_esm_model(),
        decision_config=_adaptive_config,
        answer_generator=get_answer_generator(),
        provenance_mapper=get_provenance_mapper(evaluator),
    )
