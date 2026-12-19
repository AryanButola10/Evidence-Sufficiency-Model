# Phase 1 Evaluation & Team Preparation Guide
**Project Title:** A Reliability-Oriented RAG Framework Using Evidence Sufficiency Modeling  
**Program:** B.Tech CSE (AI & Data Science) — 7th Semester Major Project  
**Institution:** Graphic Era Deemed to be University, Dehradun  
**Current Progress:** Phases 0–5 Complete (Core Architecture, Document Processing, Hybrid Retrieval, 5-Signal Evidence Evaluation, and Evidence Sufficiency Model)

---

## 1. The 30-Second Pitch (How to Explain This Simply)

> *"Normal AI chatbots that use RAG (Retrieval-Augmented Generation) search for documents and immediately try to answer every question — even when the retrieved documents are incomplete, off-topic, unreliable, or contradict each other. As a result, the AI guesses and hallucinates.*
>
> *In our project, we insert a checkpoint **before** the LLM speaks. Our system scores the retrieved evidence across **five quality dimensions** (relevance, logical support/entailment, contradiction, source trust, and question coverage) using an **Evidence Sufficiency Model (ESM)**. Based on that score, the system chooses one of three actions: **ANSWER**, **RETRIEVE MORE**, or **ABSTAIN** (refuse to guess). After answering, it will verify every individual claim back to its exact source page."*

**One sentence that separates us from a basic chatbot:**  
*We do not ask the LLM "are you confident?" — our Evidence Sufficiency Model evaluates the retrieved evidence independently using dedicated retrieval, NLI, and coverage models.*

---

## 2. Core Concepts & Terminology (In Plain English)

| Term | Plain-English Meaning | How We Use It |
|---|---|---|
| **RAG (Retrieval-Augmented Generation)** | Giving an AI model relevant documents to read before it answers a question, instead of relying only on memory. | Foundation pipeline we are making reliable. |
| **Hallucination** | When an AI confidently states false or unsupported facts not present in its retrieved documents. | The main failure mode our framework reduces and measures. |
| **Chunking (Sentence-Aware)** | Splitting a large PDF into small readable pieces (~400 words) without ever cutting a sentence in half. | Built in Phase 2 (`SentenceAwareChunker`) because NLI models break on half-sentences. |
| **BM25 (Lexical Search)** | Smart keyword matching that rewards exact rare words, names, and numbers (like `"1995"` or `"BGE-M3"`). | First retrieval branch in Phase 3 (`rank-bm25`). |
| **Dense Embeddings (`BGE-M3`)** | Converting sentences into 1,024-number coordinates ("meaning vectors") so similar meanings sit close together even when exact words differ. | Second retrieval branch in Phase 3 (`BAAI/bge-m3`). |
| **Qdrant (Vector Database)** | A specialized database built to store and search meaning vectors very quickly using cosine similarity. | Stores chunk vectors + metadata in Phase 3. |
| **Reciprocal Rank Fusion (RRF)** | A math rule ($\sum \frac{1}{60 + \text{rank}}$) that merges BM25 and BGE-M3 ranked lists fairly using rank positions instead of incompatible raw scores. | Combines keyword + meaning search in Phase 3 (`fusion.py`). |
| **Cross-Encoder Reranker** | A heavier, smarter reader (`BAAI/bge-reranker-base`) that reads `(question + passage)` **together** to re-order the top candidates accurately. | Refines top fused candidates in Phase 3 (`reranker.py`). |
| **NLI (Natural Language Inference)** | Checking whether Passage A **supports (entails)**, **conflicts with (contradicts)**, or is **neutral** toward Statement B. | Powered by `DeBERTa-v3` in Phase 4 (`nli_backend.py`). |
| **Source Reliability** | Estimating how trustworthy a source is (e.g., `.gov`/`.edu`/peer-reviewed vs. anonymous blog/forum). | Heuristic scorer in Phase 4 (`source_reliability.py`). |
| **Collective Coverage** | Checking whether the *combined* set of retrieved passages covers all parts of a multi-part question (critical for 2-hop questions). | Tracks `covered_aspects` and `uncovered_aspects` in Phase 4 (`coverage_estimator.py`). |
| **Evidence Sufficiency Model (ESM)** | Our core module that combines all 5 signals into a sufficiency score `[0, 1]`, evidence confidence `[0, 1]`, and `ANSWER` / `RETRIEVE_MORE` / `ABSTAIN`. | Built in Phase 5 (`src/evidence_sufficiency/`). |
| **Gated Aggregation** | Scaling trust and non-contradiction by topical relevance + coverage so an irrelevant `.gov` document gets ~0 credit instead of looking "partially sufficient." | Implemented as `GatedSufficiencyAggregator` alongside `WeightedSumAggregator`. |
| **Ablation Study** | Turning off one module at a time (e.g., removing contradiction detection) to prove scientifically how much each piece improves reliability. | Built into `ESMConfig.disabled_signals` for Phase 10. |
| **Calibration (ECE & Brier Score)** | Measuring whether a model's 80% confidence score is actually right ~80% of the time. | Planned in Phase 10 for evaluating ESM confidence. |

---

## 3. Work Completed So Far (Phases 0 to 5)

### Phase 0 — Architecture & Research Planning ✅
- Designed the full end-to-end 10-stage pipeline in `implementation_plan.md`.
- Finalized a **two-track dataset plan**: **HotpotQA** (multi-hop evidence coverage) and **RAGTruth** (hallucination and claim verification), kept as separate tracks rather than merging them blindly.
- Planned memory and compute around our **MacBook Air M4 (16 GB RAM)** using Apple Silicon **MPS** acceleration for local retrieval/NLI models and an interchangeable local/cloud LLM layer.

### Phase 1 — Backend Foundation & LLM Abstraction ✅
- Built central configuration (`config/settings.py`) via Pydantic v2 + `.env` and structured logging (`config/logging_config.py`).
- Built an interchangeable LLM factory (`src/generation/llm_factory.py`) supporting **Ollama** (local Llama) and **Groq API** (cloud Llama) via one config flag — while keeping the LLM **strictly separate** from evidence evaluation.
- Built the FastAPI application (`api/main.py`) with `/health` and automated startup checks (`scripts/health_check.py`).

### Phase 2 — Document Processing Pipeline ✅
- **PyMuPDF Extractor (`pdf_extractor.py`):** Reads uploaded PDFs page-by-page while recording page numbers, filenames, and character offsets (`DocumentChunk` in `metadata_manager.py`).
- **Text Cleaner (`text_cleaner.py`):** Fixes PDF ligatures (`ﬁ` → `fi`), broken hyphenated words across lines, control characters, and splits text into intact sentences while protecting abbreviations like `Dr.` or `Fig.` and decimals like `3.14`.
- **Sentence-Aware Chunker (`chunker.py`):** Builds 400-word chunks with 80-word overlap without cutting sentences in half (and merges very short pages so title pages don't create noisy micro-chunks).
- **API Endpoints (`api/routers/documents.py`):** `POST /api/documents/upload`, `GET /api/documents`, `GET /api/documents/{id}/chunks`.

### Phase 3 — Hybrid Retrieval System ✅
- **Dual Retrieval:** Runs keyword search (`BM25Retriever`) and semantic vector search (`BGEM3Embedder` + `SemanticRetriever` backed by `Qdrant`) in parallel.
- **Fusion & Deduplication (`fusion.py`):** Merges both rankings using Reciprocal Rank Fusion (`k=60`) and removes duplicate chunks by ID and normalized text.
- **Cross-Encoder Reranking (`reranker.py`):** Re-scores top candidates using `BAAI/bge-reranker-base` on Apple Silicon MPS and maps logits smoothly into `(0, 1)`.
- **Flexible Modes (`hybrid_retriever.py`):** Supports `"hybrid"`, `"bm25"`, and `"semantic"` modes plus `exclude_chunk_ids` so future experiments can compare Baseline 1 (BM25 only) vs. Baseline 2 (Hybrid + Rerank) vs. Full ESM-RAG.
- **Live Verification:** Ran `demo_phase3.py` live on M4 MPS — the true matching passage scored **`0.7268`**, while off-topic passages stayed around **`0.500`**.

### Phase 4 — Five-Dimension Evidence Evaluation ✅
- Shared a single lazy-loaded **`cross-encoder/nli-deberta-v3-base`** backend (`nli_backend.py`) across scorers to save ~0.7–0.8 GB unified memory.
- Implemented all 5 independent scorers (`src/evidence_evaluation/`):
  1. `RelevanceScorer`: blends Phase 3 `rerank_score` (0.65) and `semantic_score` (0.35), with embedder/lexical fallbacks.
  2. `EntailmentScorer`: converts questions into declarative hypotheses and runs batched NLI scoring.
  3. `ContradictionDetector`: runs symmetric pairwise NLI across top passages (`p_i` vs `p_j`), flagging conflicts above `0.50`.
  4. `SourceReliabilityScorer`: assigns `high` / `medium` / `low` trust scores from domain/source markers and metadata completeness (default `0.55` neutral baseline for local PDFs).
  5. `CoverageEstimator`: extracts query aspects and computes both per-passage coverage and collective union coverage (`covered_aspects` + `uncovered_aspects`).
- **Real Research Bug Caught & Fixed During Live Testing:** When we first ran live DeBERTa-v3 on a raw `?` question, MNLI classified the interrogative syntax as `contradiction = 0.998` even when passages had zero conflict! We isolated `ContradictionDetector` to inter-passage comparisons and added declarative hypothesis framing — dropping false contradiction on Scenario A from **`0.998` → `0.000`** while still catching the real `1995` vs `2001` conflict in Scenario B at **`0.999`**.

### Phase 5 — Evidence Sufficiency Model (ESM) ✅ *(Core Contribution)*
- Built `EvidenceSufficiencyModel` (`src/evidence_sufficiency/`) producing:
  - `sufficiency_score` `[0, 1]`
  - LLM-independent `confidence` `[0, 1]`
  - `recommended_action` (`ANSWER` / `RETRIEVE_MORE` / `ABSTAIN`) based on configurable thresholds (`[0.35, 0.65]` baseline hypothesis)
  - Per-signal contribution breakdown and diagnostic `ESMAssessment`
- Built **three interpretable aggregation strategies** (`aggregation.py`):
  - `weighted_sum` (linear baseline hypothesis)
  - `gated` (scales source reliability and non-contradiction by topical grounding so irrelevant `.gov` passages drop from `0.347` down to **`0.035`** → `ABSTAIN`)
  - `min_bottleneck` (conservative weakest-link scoring)
- Built a **conflict override guard** (blocks `ANSWER` when contradiction ≥ `0.50`) and **signal ablation hooks** (`disabled_signals`).
- Verified **`88/88` automated unit & API integration tests passing** (`pytest -v`) and interactive Swagger endpoints (`/api/documents/*`, `/api/retrieval/*`, `/api/evidence/evaluate`, `/api/sufficiency/evaluate`).

---

## 4. Technology Stack & Why Each Choice Was Made

| Component | Tool / Model | Why We Chose It |
|---|---|---|
| **Backend API** | Python 3.11 + FastAPI | Clean async REST endpoints, Pydantic validation, built-in Swagger UI (`/docs`). |
| **PDF Parsing** | PyMuPDF (`fitz`) | Fast native Apple Silicon support and accurate page-level metadata extraction. |
| **Lexical Search** | `rank-bm25` | Zero-GPU exact keyword/entity matching to complement semantic embeddings. |
| **Semantic Search** | `BAAI/bge-m3` + Qdrant | Strong multilingual/long-context dense embeddings + fast vector storage (`:memory:` dev, Docker prod). |
| **Reranker** | `BAAI/bge-reranker-base` | Cross-attention scoring sharpens ranking while fitting comfortably in 16 GB RAM. |
| **NLI Engine** | `cross-encoder/nli-deberta-v3-base` | Lightweight (~0.7–0.8 GB) high-accuracy NLI model running locally on Apple Silicon MPS. |
| **LLM Providers** | Ollama (`llama3.2:3b`) & Groq (`llama-3.3-70b-versatile`) | Local offline dev on M4 + fast cloud API option for heavy Phase 10 evaluation without thermal/RAM strain. |
| **Frontend (Next)** | Next.js (App Router) + TypeScript | Clean research dashboard to display evidence scores, ESM gauge, decisions, and citations. |

---

## 5. Future Work (Phases 6 to 11)

1. **Phase 6 — Adaptive Decision Module & Targeted Retrieval (`src/decision/`, `src/orchestration/`):**
   - Implement the controlled `RETRIEVE_MORE` loop using `uncovered_aspects` and `exclude_chunk_ids`, capped by `esm_max_retrieval_iterations` (`3`) so the system never loops infinitely and falls back to `ABSTAIN` if evidence stays insufficient.
   - Orchestrate the workflow cleanly (with LangGraph state transitions and full decision trace logging).
2. **Phase 7 — Grounded Answer Generation (`src/generation/`):**
   - Connect `Ollama` / `Groq` via evidence-grounded prompt templates when the decision is `ANSWER`, forcing citations and strict adherence to selected passages.
3. **Phase 8 — Claim-Level Verification & Provenance (`src/verification/`):**
   - Split generated answers into individual factual claims, verify each claim against retrieved chunks with DeBERTa-v3 NLI (`Supported` / `Unsupported` / `Contradicted`), and map supported claims to exact document names and PDF page numbers.
4. **Phase 9 — Next.js Frontend Integration (`frontend/`):**
   - Build the interactive research UI showing uploaded PDFs, retrieved passages, 5-signal bar charts, ESM score, `ANSWER / RETRIEVE_MORE / ABSTAIN` badge, claim verification tags, and source citations.
5. **Phase 10 — Experimental Evaluation (`src/evaluation/`, MLflow):**
   - Run reproducible benchmarks on **HotpotQA** (including controlled evidence removal & distractor injection) and **RAGTruth** (hallucination & claim faithfulness).
   - Compare 4 systems (**B1: BM25 RAG**, **B2: Hybrid + Rerank**, **B3: Evidence Scores without Decision**, **Proposed: Full ESM-RAG**), run all 6 ablation experiments, and compute Accuracy, F1, Faithfulness, Hallucination Rate, Abstention Precision/Recall, ECE, Brier Score, and Risk–Coverage curves.
6. **Phase 11 — Finalization:**
   - Complete final academic thesis report, architecture docs, reproducible scripts, and live project defense demo.

---

## 6. Research Papers & References Studied

1. **Foundational RAG:**  
   Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* **NeurIPS 2020.**  
   → *What we learned:* Combining parametric LLMs with non-parametric document retrieval reduces hallucination on knowledge tasks, motivating our baseline RAG setup.

2. **Adaptive Retrieval & Self-Critique:**  
   Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection.* **ICLR 2024.**  
   → *What we learned & how we differ:* Proved that retrieving indiscriminately hurts quality and adaptive critique improves factuality. Unlike Self-RAG (which fine-tunes special reflection tokens inside the LLM), our framework computes evidence sufficiency **externally and interpretably** across 5 explicit signals without trusting LLM self-confidence.

3. **Corrective Evidence Evaluation:**  
   Yan, S.-Q., Gu, J.-C., Zhu, Y., & Ling, Z.-H. (2024). *Corrective Retrieval Augmented Generation (CRAG).* **arXiv:2401.15884.**  
   → *What we learned & how we differ:* Uses a lightweight evaluator to classify retrieved documents before generation and trigger corrective actions. We extend this idea into a unified 5-signal **Evidence Sufficiency Model** explicitly modeling inter-passage contradiction, source reliability, and multi-hop coverage alongside relevance/entailment.

4. **Rank Fusion (`fusion.py`):**  
   Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* **SIGIR 2009.**  
   → *What we used:* Directly inspired our `reciprocal_rank_fusion()` formula ($\sum \frac{w}{60 + \text{rank}}$) to combine BM25 and BGE-M3 rankings cleanly without score-scale mismatch.

5. **Dense Embedding Model (`BGE-M3`):**  
   Chen, J., Xiao, S., Zhang, P., Luo, K., Lian, D., & Liu, Z. (2024). *M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation.* **Findings of ACL 2024 (arXiv:2402.03216).**  
   → *What we used:* Powers our semantic retrieval stage (`BAAI/bge-m3`), supporting long chunks up to 8,192 tokens.

6. **NLI Architecture (`DeBERTa-v3`):**  
   He, P., Gao, J., & Chen, W. (2023). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* **ICLR 2023 (arXiv:2111.09543).**  
   → *What we used:* Backbone behind `cross-encoder/nli-deberta-v3-base` for entailment and inter-passage contradiction scoring.

7. **Primary Evaluation Benchmark (`HotpotQA`):**  
   Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W. W., Salakhutdinov, R., & Manning, C. D. (2018). *HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.* **EMNLP 2018.**  
   → *Why we chose it:* Tests whether retrieved evidence collectively covers all reasoning hops (and lets us simulate missing-evidence perturbations).

8. **Secondary Evaluation Benchmark (`RAGTruth`):**  
   Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.* **ACL 2024.**  
   → *Why we chose it:* Provides word/span-level hallucination annotations to evaluate claim verification and faithfulness in Phase 8 & 10.

9. **Claim-Level Verification Concept:**  
   Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W.-t., Koh, P. W., Iyyer, M., Zettlemoyer, L., & Hajishirzi, H. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation.* **EMNLP 2023.**  
   → *What we learned:* Decomposing generated answers into atomic factual claims allows fine-grained verification against retrieved evidence (Phase 8).

---

## 7. Quick Evaluator Q&A Cheat Sheet (For Tomorrow's Viva)

**Q1: How is your project different from a normal RAG chatbot?**  
*A:* A normal RAG chatbot retrieves top-k chunks and always forces the LLM to answer. Our framework runs an explicit 5-signal Evidence Sufficiency Model *before* generation so it can say **"I need more evidence"** (`RETRIEVE_MORE`) or **"I cannot reliably answer this"** (`ABSTAIN`), and later verifies each claim back to its source page.

**Q2: Why not just use cosine similarity threshold or ask the LLM how confident it is?**  
*A:* High cosine similarity only means two texts share a topic — two passages can both be relevant (`0.85`) while contradicting each other (`1995` vs `2001`), missing the second hop of a question, or coming from an untrusted source. Also, LLMs are often overconfident when hallucinating. Our ESM separates evidence quality from the LLM.

**Q3: How do you know your initial ESM weights (`0.25, 0.15, 0.20, 0.15, 0.25`) are optimal?**  
*A:* We **do not** claim they are optimal yet — in good research methodology, they are treated explicitly as a **baseline hypothesis**. That is why we built `disabled_signals` and three aggregation strategies (`weighted_sum`, `gated`, `min_bottleneck`) so Phase 10 ablations on HotpotQA and RAGTruth will empirically validate each signal's contribution.

**Q4: Why did you choose both HotpotQA and RAGTruth instead of one dataset?**  
*A:* Neither dataset tests everything alone. HotpotQA tests **multi-hop evidence coverage and insufficiency** (`ANSWER` vs `RETRIEVE_MORE` vs `ABSTAIN`), while RAGTruth specifically tests **hallucination detection and claim-level faithfulness**. Keeping them as two clean tracks prevents mixing incompatible labels.

**Q5: What real technical challenge did you face while implementing Phases 1–5?**  
*A:* During live `DeBERTa-v3` testing on our M4 Mac, feeding raw interrogative questions (ending in `?`) into an MNLI-trained model caused false contradiction spikes (`0.998`) even on non-conflicting passages. Isolating contradiction detection to symmetric inter-passage comparisons fixed that false positive (`0.998` → `0.000`) while still catching true factual conflicts (`0.999`).

**Q6: Can we demonstrate working code tomorrow?**  
*A:* Yes — we have 4 working CLI demos (`demo_phase2.py` through `demo_phase5.py`), a running FastAPI Swagger UI (`http://127.0.0.1:8000/docs`), and **88 passing unit & API tests** (`pytest -v`).
