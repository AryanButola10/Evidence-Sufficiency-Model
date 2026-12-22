/**
 * Shared TypeScript contracts matching the FastAPI response and request schemas.
 */

export type RetrievalMode = "hybrid" | "bm25" | "semantic";
export type AggregationStrategy = "weighted_sum" | "gated" | "min_bottleneck";
export type SignalName =
  | "relevance"
  | "entailment"
  | "contradiction"
  | "source_reliability"
  | "coverage";

export interface HealthResponse {
  status: string;
  version: string;
  phase: string;
  llm_provider: string;
  active_model: string;
  qdrant_mode: string;
  components_active: Record<string, boolean>;
}

export interface DocumentChunk {
  chunk_id: string;
  document_id: string;
  document_name: string;
  chunk_index: number;
  text: string;
  page_number: number | null;
  start_char: number;
  end_char: number;
  word_count: number;
  source_metadata: Record<string, unknown>;
}

export interface DocumentListItem {
  document_id: string;
  document_name: string;
  total_pages: number;
  total_chunks: number;
  total_words: number;
}

export interface DocumentListResponse {
  total_documents: number;
  documents: DocumentListItem[];
}

export interface DocumentUploadResponse {
  document_id: string;
  document_name: string;
  total_pages: number;
  total_chunks: number;
  total_words: number;
  avg_words_per_chunk: number;
  message: string;
}

export interface ChunkListResponse {
  document_id: string;
  document_name: string;
  total_chunks: number;
  chunks: DocumentChunk[];
}

export interface DeleteDocumentResponse {
  deleted: boolean;
  document_id: string;
  remaining_documents: number;
  remaining_chunks: number;
}

export interface StageScores {
  bm25: number | null;
  semantic: number | null;
  rrf: number | null;
  rerank: number | null;
}

export interface RetrievedPassage {
  chunk: DocumentChunk;
  score: number;
  rank: number;
  method: string;
  stage_scores: StageScores;
}

export interface PassageEvidenceScoresDetail {
  relevance: number;
  entailment: number;
  contradiction: number;
  source_reliability: number;
  coverage: number;
  nli_neutral: number;
}

export interface PassageEvidenceScore {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  scores: PassageEvidenceScoresDetail;
  reliability_tier: string;
  reliability_reason: string;
  matched_aspects: string[];
}

export interface ContradictionConflict {
  chunk_id_a: string;
  chunk_id_b: string;
  contradiction_score: number;
  document_a: string;
  document_b: string;
  snippet_a: string;
  snippet_b: string;
}

export interface EvidenceSummary {
  max_relevance: number;
  mean_relevance: number;
  max_entailment: number;
  mean_entailment: number;
  max_contradiction: number;
  mean_contradiction: number;
  mean_source_reliability: number;
  collective_coverage: number;
  conflict_count: number;
}

export interface CoverageDetails {
  query_aspects: string[];
  covered_aspects: string[];
  uncovered_aspects: string[];
}

export interface EvidenceEvaluation {
  query: string;
  total_passages_evaluated: number;
  summary: EvidenceSummary;
  coverage_details: CoverageDetails;
  conflicts: ContradictionConflict[];
  passage_scores: PassageEvidenceScore[];
}

export interface SignalContribution {
  signal: SignalName | string;
  raw_value: number;
  effective_value: number;
  weight: number;
  contribution: number;
  enabled: boolean;
}

export interface ESMAssessment {
  summary: string;
  strengths: string[];
  weaknesses: string[];
  has_conflict: boolean;
  conflict_override_applied: boolean;
  uncovered_aspects: string[];
}

export interface ESMResult {
  query: string;
  sufficiency_score: number;
  confidence: number;
  recommended_action: "ANSWER" | "RETRIEVE_MORE" | "ABSTAIN" | string;
  strategy: string;
  disabled_signals: string[];
  signal_contributions: SignalContribution[];
  assessment: ESMAssessment;
}

export interface DecisionStep {
  iteration: number;
  query_used: string;
  new_passages_count: number;
  total_pool_count: number;
  esm_score: number;
  confidence: number;
  esm_recommended_action: string;
  decision_taken: string;
  reason: string;
  uncovered_aspects: string[];
  has_conflict: boolean;
}

export interface CitationRef {
  citation_id: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  snippet: string;
}

export interface GeneratedAnswer {
  query: string;
  decision: "ANSWER" | "ABSTAIN" | string;
  answer_text: string;
  abstained: boolean;
  cited_sources: CitationRef[];
  available_sources: CitationRef[];
  invalid_citation_ids: number[];
  llm_provider: string | null;
  model: string | null;
  total_tokens: number;
}

export interface ClaimEvidenceMatch {
  citation_id: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  snippet: string;
  entailment_score: number;
  neutral_score: number;
  contradiction_score: number;
  was_cited: boolean;
  supports_claim: boolean;
  contradicts_claim: boolean;
}

export interface VerifiedClaim {
  claim_id: number;
  claim_text: string;
  label: "SUPPORTED" | "CONTRADICTED" | "INSUFFICIENT" | string;
  confidence: number;
  entailment_score: number;
  contradiction_score: number;
  cited_ids: number[];
  citation_valid: boolean;
  supporting_sources: ClaimEvidenceMatch[];
  contradicting_sources: ClaimEvidenceMatch[];
  best_source: ClaimEvidenceMatch | null;
}

export interface ProvenanceEntry {
  claim_id: number;
  claim_text: string;
  label: string;
  cited_ids: number[];
  verified_citation_ids: number[];
  missing_citations: number[];
  suggested_citations: number[];
  sources: ClaimEvidenceMatch[];
}

export interface VerificationResult {
  query: string;
  abstained: boolean;
  claims: VerifiedClaim[];
  provenance: ProvenanceEntry[];
  total_claims: number;
  supported_claims: number;
  contradicted_claims: number;
  insufficient_claims: number;
  faithfulness_score: number;
  hallucination_rate: number;
  citation_precision: number;
  overall_verified: boolean;
  notes: string[];
}

export interface QueryRequest {
  query: string;
  top_k: number;
  candidate_k: number;
  max_iterations?: number | null;
  mode: RetrievalMode;
  use_reranker: boolean;
  strategy?: AggregationStrategy | null;
  disabled_signals?: SignalName[] | null;
  use_eval_model: boolean;
  verify_claims: boolean;
}

export interface QueryResponse {
  original_query: string;
  final_decision: "ANSWER" | "ABSTAIN" | string;
  stop_reason: string;
  iterations_executed: number;
  total_selected_passages: number;
  final_esm: ESMResult;
  final_evaluation: EvidenceEvaluation;
  selected_passages: RetrievedPassage[];
  decision_trace: DecisionStep[];
  answer: GeneratedAnswer;
  verification: VerificationResult | null;
}

export interface VerificationPassageInput {
  text: string;
  document_name: string;
  document_id?: string;
  page_number?: number | null;
}

export interface VerifyClaimsRequest {
  query: string;
  answer_text: string;
  passages?: VerificationPassageInput[] | null;
  top_k?: number;
  mode?: RetrievalMode;
  use_reranker?: boolean;
  abstained?: boolean;
}
