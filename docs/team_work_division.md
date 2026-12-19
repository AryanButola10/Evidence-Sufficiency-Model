# 4-Member Team Work Division & Presentation Material
**Project:** A Reliability-Oriented RAG Framework Using Evidence Sufficiency Modeling  
**Scope Covered:** Work Completed in Phases 0–5 (Plus Upcoming Ownership for Phases 6–11)

> **How to use this document for tomorrow's evaluation:**  
> Present in order **Member 1 → Member 2 → Member 3 → Member 4** (or Member 2 → 3 → 4 → 1 to follow the data flow from PDF upload to ESM decision). Each member has a clear set of modules, plain-English talking points, likely viva questions, and exact terminal commands they can demonstrate.

---

## Quick Overview Table

| Member | Core Role (Phases 0–5) | Modules Owned | Demo Script | Future Ownership (Phases 6–11) |
|---|---|---|---|---|
| **Member 1** | Architecture, FastAPI Backend & **Evidence Sufficiency Model (ESM)** | `config/`, `api/main.py`, `src/generation/`, `src/evidence_sufficiency/`, `api/routers/sufficiency.py` | `scripts/demo_phase5.py` | Phase 6 Adaptive Decision & LangGraph + Phase 10 Ablations |
| **Member 2** | **Document Ingestion & Sentence-Aware Chunking** | `src/document_processing/`, `api/routers/documents.py`, `api/schemas/` | `scripts/demo_phase2.py` | Phase 8 Citation Provenance + HotpotQA/RAGTruth Data Loaders |
| **Member 3** | **Hybrid Retrieval & Cross-Encoder Reranking** | `src/retrieval/`, `api/routers/retrieval.py` | `scripts/demo_phase3.py` | Phase 6 Targeted Re-Retrieval + Phase 10 Baselines (B1 & B2) |
| **Member 4** | **5-Dimension Evidence Evaluation & NLI** | `src/evidence_evaluation/`, `api/routers/evidence.py` | `scripts/demo_phase4.py` | Phase 7/8 Answer Generation & Claim Verification + Phase 9 Frontend |

---

## Member 1 — System Architecture, Backend & Evidence Sufficiency Model (Phases 0, 1 & 5)

### 1. What You Built & Studied
- **Project Architecture & Hardware Strategy (`implementation_plan.md`, `config/settings.py`, `config/logging_config.py`):**
  - Designed the 10-stage reliability pipeline and planned memory budgets for Apple Silicon M4 (16 GB RAM).
  - Built centralized Pydantic v2 configuration (`.env` validation, ESM thresholds `[0.35, 0.65]`, MPS device config) and Loguru logging.
- **Provider-Agnostic LLM Layer (`src/generation/`):**
  - Built `LLMProvider` (`llm_provider.py`), `OllamaProvider` (`ollama_provider.py`), `GroqProvider` (`groq_provider.py`), and `LLMFactory` (`llm_factory.py`) so the system can switch between local Llama (`llama3.2:3b` / `llama3.1:8b`) and cloud Groq (`llama-3.3-70b-versatile`) via `.env`.
- **Evidence Sufficiency Model — Core Research Contribution (`src/evidence_sufficiency/`):**
  - Built `EvidenceSufficiencyModel` (`esm_model.py`), `ESMConfig` / `ESMWeights` (`esm_config.py`), `ESMResult` (`models.py`), and `POST /api/sufficiency/evaluate` (`api/routers/sufficiency.py`).
  - Implemented three interpretable aggregation strategies (`aggregation.py`):
    1. `WeightedSumAggregator` (linear baseline hypothesis)
    2. `GatedSufficiencyAggregator` (conditions reliability and non-contradiction on topical relevance + coverage)
    3. `MinBottleneckAggregator` (conservative weakest-link scoring)
  - Added LLM-independent evidence confidence (`compute_evidence_confidence`), conflict-override blocking `ANSWER` when contradiction ≥ `0.50`, and signal ablation hooks (`disabled_signals`).

### 2. How to Explain Your Part Simply
> *"My responsibility is the overall system backbone and the central research module — the **Evidence Sufficiency Model (ESM)**. Instead of trusting the LLM's own confidence, ESM takes the five scores from our evaluation module and computes an interpretable sufficiency score (`0` to `1`), an evidence-derived confidence score, and a decision recommendation (`ANSWER`, `RETRIEVE_MORE`, or `ABSTAIN`).*
>
> *A key finding we built into `GatedSufficiencyAggregator` is that trusted sources (like `.gov`) with zero contradiction can still be completely off-topic — gating them by relevance and coverage drops irrelevant noise from `0.347` down to `0.035` (`ABSTAIN`). We also treat our initial weights as a testable baseline hypothesis and built `disabled_signals` so we can ablate every feature scientifically in Phase 10."*

### 3. Live Demo & Tests to Run
```bash
PYTHONPATH=. python scripts/health_check.py
python scripts/demo_phase5.py
pytest tests/unit/test_config.py tests/unit/test_llm_factory.py tests/unit/test_esm_aggregation.py tests/unit/test_esm_model.py tests/integration/test_sufficiency_api.py -v
```

### 4. Likely Evaluator Questions for Member 1
- **Q:** *Why separate the LLM from the ESM?*  
  **A:** LLMs are often overconfident when hallucinating. Evaluating evidence independently lets us block generation before hallucinations happen and makes decisions reproducible.
- **Q:** *How are ESM weights decided?*  
  **A:** Current weights (`0.25, 0.15, 0.20, 0.15, 0.25`) are an explicit baseline hypothesis, not claimed optimal — Phase 10 ablations and sensitivity runs will validate them empirically.

---

## Member 2 — Document Processing & Provenance Preparation (Phase 2)

### 1. What You Built & Studied
- **Data Contract (`src/document_processing/metadata_manager.py`):**
  - Designed `DocumentChunk` and `ProcessedDocument` — the core unit passed through retrieval, evidence evaluation, ESM, and future claim citations (`chunk_id`, `document_id`, `document_name`, `page_number`, `start_char`, `end_char`, `word_count`, `source_metadata`).
- **Text Normalization & Sentence Splitting (`src/document_processing/text_cleaner.py`):**
  - Cleaned PDF artifacts: ligatures (`ﬁ` → `fi`, `ﬂ` → `fl`), typographic quotes/dashes, soft hyphens, control characters, and mid-word hyphenated line breaks (`infor-\nmation` → `information`).
  - Built a two-pass sentence splitter (`split_into_sentences`) that protects abbreviations (`Dr.`, `Fig.`, `e.g.`) and decimal numbers (`3.14`).
- **Sentence-Aware Sliding-Window Chunker (`src/document_processing/chunker.py`):**
  - Splits pages into `400`-word chunks with `80`-word overlap without ever breaking mid-sentence, and merges short pages (`< 30` words) so title pages don't create noisy micro-chunks.
- **PDF Ingestion & APIs (`src/document_processing/pdf_extractor.py`, `api/routers/documents.py`, `api/schemas/`):**
  - Built PyMuPDF page-by-page extraction with error handling for corrupted, encrypted, and blank/image-only PDFs, exposed via `POST /api/documents/upload`, `GET /api/documents`, and `GET /api/documents/{id}/chunks`.

### 2. How to Explain Your Part Simply
> *"I built the document ingestion pipeline that turns raw PDFs into clean, traceable evidence chunks. Most basic chatbots chop text every 500 characters blindly, which cuts sentences in half. In our research framework, downstream NLI models (`DeBERTa-v3`) need complete sentences to judge entailment and contradiction accurately. So our `SentenceAwareChunker` accumulates complete sentences with an 80-word sliding overlap and preserves page numbers and character offsets on every `DocumentChunk` for later citation provenance."*

### 3. Live Demo & Tests to Run
```bash
python scripts/demo_phase2.py
pytest tests/unit/test_text_cleaner.py tests/unit/test_chunker.py tests/unit/test_pdf_extractor.py tests/integration/test_documents_api.py -v
```

### 4. Likely Evaluator Questions for Member 2
- **Q:** *Why 400 words per chunk with 80-word overlap?*  
  **A:** 400 English words (~500 tokens) fits within both BGE-M3's 8,192-token limit and DeBERTa-v3's 512-token window, while 20% overlap prevents facts split across boundaries from being lost.
- **Q:** *What happens if someone uploads a corrupted or password-protected PDF?*  
  **A:** `PDFExtractor` validates the file cleanly and returns HTTP `422` (`ValueError`) rather than crashing the server.

---

## Member 3 — Hybrid Retrieval & Cross-Encoder Reranking (Phase 3)

### 1. What You Built & Studied
- **Lexical Retrieval (`src/retrieval/bm25_retriever.py`):**
  - Implemented `BM25Okapi` (`rank-bm25`) with deterministic alphanumeric tokenization (`tokenize`) and `exclude_chunk_ids` support for multi-iteration retrieval.
- **Dense Semantic Retrieval (`src/retrieval/semantic_retriever.py`):**
  - Built `BaseEmbedder`, lazy-loaded `BGEM3Embedder` (`BAAI/bge-m3`, 1,024-dim L2-normalized vectors on Apple Silicon `mps` with `cpu` fallback), and `SemanticRetriever` backed by `Qdrant` (`:memory:` dev mode and server mode).
- **Rank Fusion & Deduplication (`src/retrieval/fusion.py`):**
  - Implemented **Reciprocal Rank Fusion** ($\sum \frac{w_r}{60 + \text{rank}_r}$) following Cormack et al. (SIGIR 2009), plus duplicate removal by both `chunk_id` and normalized text.
- **Cross-Encoder Reranker & Unified Pipeline (`src/retrieval/reranker.py`, `hybrid_retriever.py`, `models.py`, `api/routers/retrieval.py`):**
  - Built lazy-loaded `BGEReranker` (`BAAI/bge-reranker-base`) with overflow-safe `_sigmoid()` normalization to `(0, 1)`.
  - Exposed `"hybrid"`, `"bm25"`, and `"semantic"` modes on `HybridRetriever` plus `POST /api/retrieval/index`, `POST /api/retrieval/search`, and `GET /api/retrieval/stats`.

### 2. How to Explain Your Part Simply
> *"I built the Hybrid Retrieval engine. Semantic embeddings (`BGE-M3` in `Qdrant`) are great at understanding paraphrases, while `BM25` catches exact names, dates, and technical acronyms. Because their raw scores use different mathematical scales, we combine them using Reciprocal Rank Fusion (`RRF`), remove duplicates, and pass the top candidates to a cross-encoder (`BGE-Reranker`) that reads the query and passage together. On our live M4 test, the exact matching passage jumped to `0.7268` while unrelated passages stayed near `0.500`."*

### 3. Live Demo & Tests to Run
```bash
python scripts/demo_phase3.py --mock   # Instant offline check
python scripts/demo_phase3.py          # Live BGE-M3 + Qdrant + BGE-Reranker on MPS
pytest tests/unit/test_fusion.py tests/unit/test_reranker.py tests/unit/test_hybrid_retriever.py tests/unit/test_bm25_and_qdrant.py tests/integration/test_retrieval_api.py -v
```

### 4. Likely Evaluator Questions for Member 3
- **Q:** *Why use both a bi-encoder (`BGE-M3`) and a cross-encoder (`BGE-Reranker`)?*  
  **A:** A bi-encoder embeds all chunks ahead of time for fast vector search in Qdrant; a cross-encoder is slower but much more accurate because it runs full attention across `(query, passage)` jointly on the top 15–20 candidates.
- **Q:** *Why does `HybridRetriever` also keep a `"bm25"` mode?*  
  **A:** So Phase 10 experiments can directly benchmark **Baseline 1 (BM25-only RAG)** vs. **Baseline 2 (Hybrid + Rerank)** vs. **Full ESM-RAG** on the exact same codebase.

---

## Member 4 — 5-Dimension Evidence Evaluation & NLI (Phase 4)

### 1. What You Built & Studied
- **Shared NLI Backend (`src/evidence_evaluation/nli_backend.py`):**
  - Built `BaseNLIBackend` and lazy-loaded `DeBERTaNLIBackend` (`cross-encoder/nli-deberta-v3-base`), dynamically resolving `model.config.id2label` indices and sharing one model instance across modules (~0.7–0.8 GB RAM).
- **Five Independent Scorers (`src/evidence_evaluation/`):**
  1. `relevance_scorer.py`: blends Phase 3 `rerank_score` (`0.65`) and `semantic_score` (`0.35`) without redundant encoding, plus embedder/lexical fallbacks.
  2. `entailment_scorer.py`: frames queries as declarative hypotheses (`default_query_hypothesis`) and runs batched NLI scoring.
  3. `contradiction_detector.py`: runs symmetric pairwise NLI across top passages (`p_i` vs `p_j`), flagging `ContradictionConflict` pairs ≥ `0.50`.
  4. `source_reliability.py`: interpretable trust heuristic (`high` `.gov`/`.edu`/peer-reviewed/reference, `medium` `0.55` local PDF baseline, `low` blog/forum/unverified, plus metadata bonus and `trust_score` override for controlled perturbation experiments).
  5. `coverage_estimator.py`: extracts multi-word entities and content keywords (`extract_query_aspects`), measuring per-passage coverage and collective set coverage (`uncovered_aspects`).
- **Unified Evaluator & API (`evidence_evaluator.py`, `models.py`, `api/routers/evidence.py`):**
  - Orchestrates all 5 signals into `EvidenceEvaluationResult` and exposes `POST /api/evidence/evaluate`.

### 2. How to Explain Your Part Simply
> *"I built the 5-signal Evidence Evaluation module that inspects passages before the ESM scores them. We evaluate Relevance, NLI Entailment, Inter-Passage Contradiction, Source Reliability, and Multi-Hop Coverage independently.*
>
> *One real bug we caught during live `DeBERTa-v3` testing: because MNLI models expect declarative statements, passing a raw question ending in `?` caused false contradiction spikes (`0.998`) even on compatible Wikipedia passages. By isolating `ContradictionDetector` to pairwise passage comparisons and converting questions into declarative hypotheses, false contradiction dropped to **`0.000`** on compatible passages while real factual conflicts (`1995` vs `2001`) still scored **`0.999`**."*

### 3. Live Demo & Tests to Run
```bash
python scripts/demo_phase4.py --mock   # Instant offline check
python scripts/demo_phase4.py          # Live DeBERTa-v3 NLI on MPS
pytest tests/unit/test_nli_and_scorers.py tests/unit/test_evidence_evaluator.py tests/integration/test_evidence_api.py -v
```

### 4. Likely Evaluator Questions for Member 4
- **Q:** *Why check contradiction pairwise between passages instead of only against the query?*  
  **A:** In real RAG corpora, two retrieved documents can both match the query topic (`1995` vs `2001`) while directly contradicting each other — pairwise NLI catches those factual conflicts.
- **Q:** *Why did pre-generation NLI entailment score low (`~0.008`) on raw questions?*  
  **A:** Pre-generation NLI evaluates passages before an answer exists, so MNLI predicts `neutral` unless given a concrete declarative claim (which is why Phase 8 later runs DeBERTa NLI on extracted declarative claims from the generated answer).

---

## Suggested 5-Minute Presentation Flow for Tomorrow
1. **Member 1 (1 min):** Research problem, why standard RAG hallucinates, end-to-end architecture diagram, and Phase 0–5 progress.
2. **Member 2 (1 min):** PDF ingestion → cleaning → sentence-aware chunking (`demo_phase2.py`).
3. **Member 3 (1 min):** Hybrid Retrieval (`BM25` + `BGE-M3` + `Qdrant` + `RRF` + `BGE-Reranker`, `demo_phase3.py`).
4. **Member 4 (1 min):** 5-signal Evidence Evaluation + live `DeBERTa-v3` contradiction finding (`demo_phase4.py`).
5. **Member 1 (1 min):** ESM scoring, `weighted_sum` vs `gated` vs `min_bottleneck`, ablation demo (`demo_phase5.py`), `88/88` passing tests, and Phases 6–11 roadmap (`HotpotQA` & `RAGTruth`).
