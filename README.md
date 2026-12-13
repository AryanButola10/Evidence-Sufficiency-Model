# Reliability-Oriented RAG Framework Using Evidence Sufficiency Modeling

**A Reliability-Oriented RAG Framework Using Evidence Sufficiency Modeling**  
B.Tech Computer Science & Engineering (AI & Data Science) — Major Research Project  
Graphic Era Deemed to be University, Dehradun, India

---

## Research Overview

Conventional Retrieval-Augmented Generation (RAG) pipelines retrieve passages and immediately prompt an LLM without asking whether the retrieved evidence is actually **sufficient, consistent, and trustworthy**. When retrieved context is incomplete, conflicting, or off-topic, standard RAG systems frequently hallucinate confident-sounding answers.

This project investigates an explicit **Evidence Sufficiency Model (ESM)** that evaluates retrieved passages independently of the LLM across five dimensions before any generation occurs:

1. **Semantic Relevance** — cross-encoder rerank and dense cosine similarity
2. **NLI Entailment** — natural language inference support estimation
3. **Contradiction Detection** — symmetric pairwise NLI conflict detection across passages
4. **Source Reliability** — interpretable metadata and domain trust scoring
5. **Evidence Coverage** — per-passage and collective query-aspect coverage

Based on the ESM score, confidence, and conflict checks, the framework drives an adaptive decision between **`ANSWER`**, **`RETRIEVE_MORE`**, and **`ABSTAIN`**, followed by claim-level verification and provenance mapping.

---

## System Architecture

```text
USER QUERY
    │
    ▼
HYBRID EVIDENCE RETRIEVAL ───────── BM25 (rank-bm25) + BGE-M3 (Qdrant)
    │
    ▼
FUSION & RERANKING ──────────────── Reciprocal Rank Fusion (RRF) + Deduplication + BGE Reranker
    │
    ▼
EVIDENCE EVALUATION ─────────────── Relevance · Entailment (DeBERTa-v3) · Contradiction
    │                               Source Reliability · Coverage
    ▼
EVIDENCE SUFFICIENCY MODEL (ESM) ── Interpretable Aggregation → Score, Confidence, Assessment
    │
    ▼
ADAPTIVE DECISION (Phase 6) ─────── ANSWER / RETRIEVE MORE / ABSTAIN
    │
    ▼
ANSWER GENERATION (Phase 7) ─────── Provider-Agnostic LLM (Ollama Llama / Groq API)
    │
    ▼
CLAIM VERIFICATION & PROVENANCE ─── NLI Claim Checking + Source/Page Citations (Phase 8)
```

> **Architectural Principle:** Evidence evaluation and the Evidence Sufficiency Model are strictly decoupled from the LLM. Sufficiency decisions never rely on the LLM's self-reported confidence.

---

## Project Status

| Phase | Status | Scope |
|-------|--------|-------|
| **Phase 0** | ✅ Complete | Research design, dual-dataset strategy, repository plan ([implementation_plan.md](implementation_plan.md)) |
| **Phase 1** | ✅ Complete | Python 3.11 environment, Pydantic settings, Loguru logging, Ollama/Groq LLM factory, FastAPI base |
| **Phase 2** | ✅ Complete | PyMuPDF PDF extraction, text cleaning, sentence-aware sliding-window chunker, upload & chunk APIs |
| **Phase 3** | ✅ Complete | Hybrid retrieval: `BM25` + `BAAI/bge-m3` + `Qdrant` + `RRF` + deduplication + `BAAI/bge-reranker-base` |
| **Phase 4** | ✅ Complete | 5-dimension evidence evaluation (`DeBERTa-v3` NLI, pairwise contradiction, trust heuristic, aspect coverage) |
| **Phase 5** | ✅ Complete | Evidence Sufficiency Model (`weighted_sum`, `gated`, `min_bottleneck`, conflict guard, ablation support) |
| **Phase 6** | ⏳ Pending | Adaptive Decision module, targeted follow-up retrieval loop, stopping conditions, LangGraph |
| **Phase 7** | ⏳ Pending | Grounded answer generation & prompt construction |
| **Phase 8** | ⏳ Pending | Claim-level extraction, NLI verification, and citation provenance mapping |
| **Phase 9** | ⏳ Pending | Next.js (App Router + TypeScript) frontend integration |
| **Phase 10** | ⏳ Pending | HotpotQA & RAGTruth experimental evaluation, baselines, calibration (ECE/Brier), ablations, MLflow |
| **Phase 11** | ⏳ Pending | Final documentation, evaluation report, and demonstration |

---

## Implemented Components (Phases 1–5)

- **Provider-Agnostic LLM Layer (`src/generation/`):** Unified `LLMProvider` abstraction supporting local `OllamaProvider` (`llama3.2:3b` / `llama3.1:8b`) and cloud `GroqProvider` (`llama-3.3-70b-versatile`) switched via `.env`.
- **Sentence-Aware Document Processing (`src/document_processing/`):** Page-by-page PyMuPDF extraction, ligature/hyphenation cleaning, and sliding-window chunking (`400` words, `80`-word overlap) that preserves sentence boundaries for downstream NLI accuracy.
- **Hybrid Retrieval (`src/retrieval/`):** `BM25Okapi` lexical search + `BAAI/bge-m3` dense embeddings in `Qdrant` (`:memory:` or server mode) + Reciprocal Rank Fusion (`k=60`) + normalized-text deduplication + `BAAI/bge-reranker-base` cross-encoder reranking.
- **Evidence Evaluation (`src/evidence_evaluation/`):** Shared lazy-loaded `cross-encoder/nli-deberta-v3-base` backend scoring query–passage NLI and symmetric inter-passage conflicts, paired with relevance blending, domain/metadata source reliability scoring, and collective aspect coverage tracking.
- **Evidence Sufficiency Model (`src/evidence_sufficiency/`):** Configurable weights and thresholds (`[0.35, 0.65]` baseline hypothesis), three aggregation strategies (`weighted_sum`, `gated`, `min_bottleneck`), evidence-derived selective confidence, conflict override blocking unsafe `ANSWER` decisions, and per-signal ablation (`disabled_signals`).

---

## Technology Stack & Hardware Profile

Designed and verified for **macOS Apple Silicon (MacBook Air M4, 16 GB unified memory)** with MPS acceleration (`cpu` fallback supported) and lazy model loading:

| Layer | Technology | Notes |
|-------|------------|-------|
| **Language & Runtime** | Python 3.11+ | Managed via `uv` virtual environment |
| **Backend API** | FastAPI + Uvicorn + Pydantic v2 | Interactive Swagger UI at `/docs` |
| **Lexical Retrieval** | `rank-bm25` (`BM25Okapi`) | Deterministic alphanumeric tokenizer |
| **Semantic Embeddings** | `BAAI/bge-m3` via `sentence-transformers` | Runs locally on `mps` / `cpu` (~2.3 GB disk cache) |
| **Vector Database** | `qdrant-client` | In-memory dev mode or persistent Qdrant server |
| **Cross-Encoder Reranker** | `BAAI/bge-reranker-base` | Runs locally on `mps` / `cpu` (~1.1 GB disk cache) |
| **NLI Model** | `cross-encoder/nli-deberta-v3-base` | Shared across entailment & contradiction (~0.7–0.8 GB) |
| **PDF Extraction** | PyMuPDF (`fitz`) | Page-level text and offset metadata |
| **LLM Providers** | Ollama (local) / Groq API (cloud) | Switched via `LLM_PROVIDER` in `.env` |
| **Frontend (Phase 9)** | Next.js (App Router) + React + TypeScript | Communicates with FastAPI over REST |
| **Testing & Linting** | `pytest` + `pytest-asyncio` + `ruff` | 88 unit & API integration tests |

---

## Setup Instructions (macOS / Linux)

### 1. Prerequisites
- **Python 3.11** (e.g., `brew install python@3.11`)
- **`uv`** package manager:
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Ollama** (optional for local LLM testing): [ollama.com/download](https://ollama.com/download)

### 2. Clone & Create Virtual Environment
*(If Conda `base` is active in your shell, deactivate it first so `.venv` Python and `uv` are not shadowed.)*

```bash
git clone https://github.com/AryanButola10/Evidence-Sufficiency-Model.git
cd Evidence-Sufficiency-Model

conda deactivate 2>/dev/null || true
uv venv .venv --python 3.11
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
uv pip install -r requirements.txt
```

### 4. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` as needed:
- Choose `LLM_PROVIDER=ollama` (with `ollama pull llama3.2:3b`) or `LLM_PROVIDER=groq` (with `GROQ_API_KEY=...`).
- **Important:** `CORS_ORIGINS` must be a valid JSON array because `pydantic-settings` v2 decodes `list[str]` fields from JSON:
  ```env
  CORS_ORIGINS=["http://localhost:3000","http://127.0.0.1:3000"]
  ```

### 5. Verify Environment & Start the API Server
```bash
# Check Python, packages, configuration, and services
PYTHONPATH=. python scripts/health_check.py

# Start FastAPI backend
uvicorn api.main:app --reload
```
Once running:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## Running Demos & Tests

### Phase Demonstration Scripts
Each implemented phase includes a standalone script (`--mock` modes run offline with zero Hugging Face downloads; live modes run `BGE-M3`, `BGE-Reranker`, and `DeBERTa-v3` on MPS):

```bash
python scripts/demo_phase2.py         # Sentence-aware PDF/text chunking
python scripts/demo_phase3.py --mock  # Hybrid retrieval (offline mock)
python scripts/demo_phase3.py         # Hybrid retrieval (live BGE-M3 + Qdrant + BGE Reranker)
python scripts/demo_phase4.py --mock  # 5-dimension evidence evaluation (offline mock)
python scripts/demo_phase4.py         # 5-dimension evidence evaluation (live DeBERTa-v3)
python scripts/demo_phase5.py         # ESM strategies, conflict guard, and ablation demo
```

### Automated Test Suite & Linter
```bash
# Run all 88 unit and API integration tests
pytest -v

# Run linter
ruff check src api config scripts tests
```

---

## Current API Endpoints

| Method | Endpoint | Phase | Description |
|--------|----------|-------|-------------|
| `GET` | `/health` | 1+ | Server status, active LLM config, and enabled components |
| `POST` | `/api/documents/upload` | 2 | Upload a PDF, extract pages, clean text, and store chunks |
| `GET` | `/api/documents` | 2 | List uploaded documents and summary counts |
| `GET` | `/api/documents/{document_id}/chunks` | 2 | Inspect all extracted `DocumentChunk` records |
| `POST` | `/api/retrieval/index` | 3 | Index stored chunks into BM25 and Qdrant |
| `POST` | `/api/retrieval/search` | 3 | Retrieve & rerank passages (`hybrid`, `bm25`, or `semantic`) |
| `GET` | `/api/retrieval/stats` | 3 | Report document store, BM25, and Qdrant chunk counts |
| `POST` | `/api/evidence/evaluate` | 4 | Retrieve passages and compute all 5 evidence signals |
| `POST` | `/api/sufficiency/evaluate` | 5 | Run retrieval + evaluation + ESM (supports `strategy` & `disabled_signals`) |

---

## Experimental Evaluation Plan (Phase 10)

Two independent evaluation tracks sharing the same framework:

| Dataset | Role | Research Focus |
|---------|------|----------------|
| **HotpotQA** | Primary | Multi-hop QA, evidence coverage, controlled evidence insufficiency/distractor perturbations (`ANSWER` / `RETRIEVE_MORE` / `ABSTAIN`) |
| **RAGTruth** | Secondary | Hallucination detection, unsupported claim verification, faithfulness |

Planned comparisons include Conventional BM25 RAG, Hybrid RAG + Reranking, Evidence Scoring without Sufficiency Decision, and full ESM-RAG, alongside per-signal ablations and calibration metrics (ECE, Brier Score, Risk–Coverage).

---

## Repository Structure

```text
.
├── README.md
├── implementation_plan.md            # Detailed architecture & 11-phase roadmap
├── pyproject.toml                    # Package metadata, pytest & ruff configuration
├── requirements.txt                  # Phase 1–4 Python dependencies
├── .env.example                      # Environment variable template
├── .gitignore
├── api/
│   ├── main.py                       # FastAPI entrypoint & router registration
│   ├── dependencies.py               # Shared store, retriever, evaluator & ESM singletons
│   ├── routers/
│   │   ├── documents.py              # PDF upload & chunk inspection endpoints
│   │   ├── retrieval.py              # Hybrid retrieval & indexing endpoints
│   │   ├── evidence.py               # 5-dimension evidence evaluation endpoint
│   │   └── sufficiency.py            # ESM scoring & ablation endpoint
│   └── schemas/
│       ├── request_schemas.py
│       └── response_schemas.py
├── config/
│   ├── settings.py                   # Pydantic BaseSettings configuration
│   └── logging_config.py             # Structured Loguru logging
├── scripts/
│   ├── health_check.py               # Environment & service verification script
│   ├── demo_phase2.py                # Phase 2 chunking demo
│   ├── demo_phase3.py                # Phase 3 hybrid retrieval demo
│   ├── demo_phase4.py                # Phase 4 evidence evaluation demo
│   └── demo_phase5.py                # Phase 5 ESM & ablation demo
├── src/
│   ├── document_processing/          # Phase 2: PDF extraction, cleaning, chunking, metadata
│   ├── retrieval/                    # Phase 3: BM25, BGE-M3/Qdrant, RRF fusion, BGE reranker
│   ├── evidence_evaluation/          # Phase 4: DeBERTa NLI, relevance, conflict, trust, coverage
│   ├── evidence_sufficiency/         # Phase 5: ESM config, models, aggregators, ESMModel
│   ├── generation/                   # Phase 1/7: Provider-agnostic LLM (Ollama, Groq)
│   ├── decision/                     # Phase 6: Adaptive decision module (upcoming)
│   ├── orchestration/                # Phase 6: LangGraph workflow (upcoming)
│   ├── verification/                 # Phase 8: Claim verification & provenance (upcoming)
│   └── evaluation/                   # Phase 10: Baselines, metrics, calibration, ablations
├── tests/
│   ├── unit/                         # Unit tests across config, LLM, Phase 2–5 modules
│   └── integration/                  # FastAPI TestClient endpoint tests (Phases 2–5)
├── data/                             # Local raw/processed data & datasets (git-ignored)
├── experiments/                      # Experiment configs & saved results (Phase 10)
├── notebooks/                        # Exploratory & analysis notebooks
└── docs/                             # Additional project documentation
```
