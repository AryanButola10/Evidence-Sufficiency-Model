"""
api/schemas/response_schemas.py
Pydantic response models for all API endpoints.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class DocumentChunkResponse(BaseModel):
    """A single evidence chunk as returned by the API."""
    chunk_id: str
    document_id: str
    document_name: str
    chunk_index: int
    text: str
    page_number: int | None
    start_char: int
    end_char: int
    word_count: int
    source_metadata: dict


class DocumentUploadResponse(BaseModel):
    """Response after successfully uploading and processing a PDF."""
    document_id: str = Field(description="Unique ID assigned to this document.")
    document_name: str = Field(description="Original filename.")
    total_pages: int = Field(description="Total pages in the PDF.")
    total_chunks: int = Field(description="Total evidence chunks created.")
    total_words: int = Field(description="Total words across all chunks.")
    avg_words_per_chunk: float = Field(description="Average chunk size in words.")
    message: str = Field(description="Human-readable status message.")


class DocumentListItem(BaseModel):
    """Summary of a document in the document store."""
    document_id: str
    document_name: str
    total_pages: int
    total_chunks: int
    total_words: int


class DocumentListResponse(BaseModel):
    """List of all uploaded documents."""
    total_documents: int
    documents: list[DocumentListItem]


class ChunkListResponse(BaseModel):
    """All chunks for a specific document."""
    document_id: str
    document_name: str
    total_chunks: int
    chunks: list[DocumentChunkResponse]


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    phase: str
    llm_provider: str
    active_model: str
    qdrant_mode: str
    components_active: dict


class StageScoresResponse(BaseModel):
    """Per-stage retrieval scores for a candidate passage."""
    bm25: float | None = None
    semantic: float | None = None
    rrf: float | None = None
    rerank: float | None = None


class RetrievedPassageResponse(BaseModel):
    """A retrieved DocumentChunk paired with stage provenance scores."""
    chunk: DocumentChunkResponse
    score: float
    rank: int
    method: str
    stage_scores: StageScoresResponse


class RetrievalDiagnosticsResponse(BaseModel):
    """Candidate and deduplication counts across retrieval stages."""
    bm25_candidates: int
    semantic_candidates: int
    fused_candidates: int
    deduplicated_removed: int
    reranked_candidates: int


class RetrievalSearchResponse(BaseModel):
    """Response returned by POST /api/retrieval/search."""
    query: str
    mode: str
    total_returned: int
    diagnostics: RetrievalDiagnosticsResponse
    passages: list[RetrievedPassageResponse]


class RetrievalIndexResponse(BaseModel):
    """Response returned after indexing stored document chunks."""
    total_store_chunks: int
    bm25_added: int
    semantic_added: int
    message: str


class RetrievalStatsResponse(BaseModel):
    """Current counts of indexed chunks across stores."""
    store_documents: int
    store_chunks: int
    bm25_indexed_chunks: int
    semantic_indexed_chunks: int


class PassageEvidenceScoresDetail(BaseModel):
    relevance: float
    entailment: float
    contradiction: float
    source_reliability: float
    coverage: float
    nli_neutral: float


class PassageEvidenceScoreResponse(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    scores: PassageEvidenceScoresDetail
    reliability_tier: str
    reliability_reason: str
    matched_aspects: list[str]


class ContradictionConflictResponse(BaseModel):
    chunk_id_a: str
    chunk_id_b: str
    contradiction_score: float
    document_a: str
    document_b: str
    snippet_a: str
    snippet_b: str


class EvidenceSummaryResponse(BaseModel):
    max_relevance: float
    mean_relevance: float
    max_entailment: float
    mean_entailment: float
    max_contradiction: float
    mean_contradiction: float
    mean_source_reliability: float
    collective_coverage: float
    conflict_count: int


class CoverageDetailsResponse(BaseModel):
    query_aspects: list[str]
    covered_aspects: list[str]
    uncovered_aspects: list[str]


class EvidenceEvaluateResponse(BaseModel):
    """Response returned by POST /api/evidence/evaluate."""
    query: str
    total_passages_evaluated: int
    summary: EvidenceSummaryResponse
    coverage_details: CoverageDetailsResponse
    conflicts: list[ContradictionConflictResponse]
    passage_scores: list[PassageEvidenceScoreResponse]


class SignalContributionResponse(BaseModel):
    signal: str
    raw_value: float
    effective_value: float
    weight: float
    contribution: float
    enabled: bool


class ESMAssessmentResponse(BaseModel):
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    has_conflict: bool
    conflict_override_applied: bool
    uncovered_aspects: list[str]


class ESMResultResponse(BaseModel):
    query: str
    sufficiency_score: float
    confidence: float
    recommended_action: str
    strategy: str
    disabled_signals: list[str]
    signal_contributions: list[SignalContributionResponse]
    assessment: ESMAssessmentResponse


class SufficiencyEvaluateResponse(BaseModel):
    """Response returned by POST /api/sufficiency/evaluate."""
    esm: ESMResultResponse
    evidence: EvidenceEvaluateResponse


class DecisionStepResponse(BaseModel):
    iteration: int
    query_used: str
    new_passages_count: int
    total_pool_count: int
    esm_score: float
    confidence: float
    esm_recommended_action: str
    decision_taken: str
    reason: str
    uncovered_aspects: list[str]
    has_conflict: bool


class AdaptiveDecisionResponse(BaseModel):
    """Response returned by POST /api/decision/run."""
    original_query: str
    final_decision: str
    stop_reason: str
    iterations_executed: int
    total_selected_passages: int
    final_esm: ESMResultResponse
    final_evaluation: EvidenceEvaluateResponse
    selected_passages: list[RetrievedPassageResponse]
    decision_trace: list[DecisionStepResponse]


class CitationRefResponse(BaseModel):
    citation_id: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    snippet: str


class GeneratedAnswerResponse(BaseModel):
    query: str
    decision: str
    answer_text: str
    abstained: bool
    cited_sources: list[CitationRefResponse]
    available_sources: list[CitationRefResponse]
    invalid_citation_ids: list[int]
    llm_provider: str | None = None
    model: str | None = None
    total_tokens: int = 0


class ClaimEvidenceMatchResponse(BaseModel):
    citation_id: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None
    snippet: str
    entailment_score: float
    neutral_score: float
    contradiction_score: float
    was_cited: bool
    supports_claim: bool
    contradicts_claim: bool


class VerifiedClaimResponse(BaseModel):
    claim_id: int
    claim_text: str
    label: str
    confidence: float
    entailment_score: float
    contradiction_score: float
    cited_ids: list[int]
    citation_valid: bool
    supporting_sources: list[ClaimEvidenceMatchResponse]
    contradicting_sources: list[ClaimEvidenceMatchResponse]
    best_source: ClaimEvidenceMatchResponse | None = None


class ProvenanceEntryResponse(BaseModel):
    claim_id: int
    claim_text: str
    label: str
    cited_ids: list[int]
    verified_citation_ids: list[int]
    missing_citations: list[int]
    suggested_citations: list[int]
    sources: list[ClaimEvidenceMatchResponse]


class VerificationResultResponse(BaseModel):
    """Response returned by Phase 8 claim-level verification & provenance."""
    query: str
    abstained: bool
    claims: list[VerifiedClaimResponse]
    provenance: list[ProvenanceEntryResponse]
    total_claims: int
    supported_claims: int
    contradicted_claims: int
    insufficient_claims: int
    faithfulness_score: float
    hallucination_rate: float
    citation_precision: float
    overall_verified: bool
    notes: list[str]


class QueryResponse(AdaptiveDecisionResponse):
    """Response returned by POST /api/query (Phases 3-8)."""
    answer: GeneratedAnswerResponse
    verification: VerificationResultResponse | None = None
