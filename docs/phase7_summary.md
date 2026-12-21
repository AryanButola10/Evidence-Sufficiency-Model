# Phase 7 Revision Guide — Grounded Answer Generation & Source Provenance

**Purpose:** Quick self-contained revision notes for Phase 7 so you can review how grounded prompt construction, citation extraction, zero-hallucination abstention, LLM provider switching, and the `/api/query` endpoint work when building Phase 8 (Claim-Level Verification) or preparing for your project viva.

---

## 1. Why Phase 7 Exists (Research Goal)
In Phase 6, `AdaptiveDecisionEngine` decides *whether* retrieved evidence is sufficient (`ANSWER` vs `ABSTAIN`) and curates the cumulative evidence pool.  
Phase 7 connects that decision to the **LLM Generation layer** while preserving strict reliability guarantees:
1. **Grounded-only prompting:** The LLM receives only the numbered evidence passages selected by Phases 3–6 and is instructed to cite exact passage numbers (`[1]`, `[2]`) and never fabricate unsupported facts.
2. **True zero-hallucination abstention:** When Phase 6 decides `ABSTAIN` (or no passages are available), Phase 7 **never invokes the LLM** — it returns a deterministic refusal citing `stop_reason`, missing query aspects, and detected conflicts.
3. **Structured citation & error auditing:** Inline citations such as `[1]` or `[1, 2]` are parsed into `CitationRef` provenance objects, while any out-of-range hallucinated citation IDs are separated into `invalid_citation_ids` so Phase 8 can verify every claim and citation rigorously.

---

## 2. File Map (Where Everything Lives)

| File | Responsibility |
|---|---|
| `src/generation/models.py` | `DecisionLabel` (`"ANSWER"` \| `"ABSTAIN"`), `CitationRef`, and `GeneratedAnswer` dataclasses |
| `src/generation/prompt_builder.py` | `DEFAULT_SYSTEM_PROMPT` + `GroundedPromptBuilder.build()` returning `(system_prompt, user_prompt, source_refs)` |
| `src/generation/answer_generator.py` | `extract_citation_ids()` + `AnswerGenerator` (`generate`, `build_abstention_answer`, `generate_from_decision`) |
| `src/generation/llm_provider.py` | Provider-agnostic `LLMResponse` dataclass and `LLMProvider` abstract base class |
| `src/generation/llm_factory.py` | `LLMFactory.create()` and `LLMFactory.create_for_evaluation()` |
| `src/generation/ollama_provider.py` | Local Ollama provider (`llama3.2:3b` dev, `llama3.1:8b` eval via `http://localhost:11434`) |
| `src/orchestration/pipeline.py` | `EndToEndRAGResult` + `AdaptiveRAGPipeline.run_with_generation()` linking Phases 3–7 |
| `api/routers/_shared.py` | Shared `sync_retriever_with_store()` and `resolve_esm_override()` API helpers |
| `api/routers/query.py` | FastAPI endpoint `POST /api/query` (`query_rag`) with `503` / `422` error mapping |
| `api/dependencies.py` | Singleton providers `get_answer_generator()` and `get_adaptive_pipeline()` |
| `api/schemas/request_schemas.py` | Extended `QueryRequest` (adaptive budget, strategy, `llm_provider`, `use_eval_model`) |
| `api/schemas/response_schemas.py` | `CitationRefResponse`, `GeneratedAnswerResponse`, and `QueryResponse` |
| `api/main.py` | Mounts `/api/query` router and updates `/health` (`version="0.7.0"`, `answer_generation=True`) |
| `scripts/demo_phase7.py` | 2-case demo (`--mock` offline or live Ollama/Groq): multi-hop `ANSWER` vs conflict `ABSTAIN` |
| `tests/unit/test_prompt_builder.py` | Unit tests for prompt formatting, numbering `[1]..[K]`, uncovered aspects, and conflict notes |
| `tests/unit/test_answer_generator.py` | Unit & edge-case tests for citation parsing (`[1, 2]`), out-of-range IDs, empty reply guard, and abstention |
| `tests/integration/test_query_api.py` | API tests for `POST /api/query` (`ANSWER`, `ABSTAIN`, `503` provider errors, `use_eval_model` override) |

---

## 3. Step-by-Step Workflow Inside One Run

```text
AdaptiveDecisionResult (from Phase 6)
        │
        ▼
[AnswerGenerator.generate_from_decision()]
        ├── decision == "ABSTAIN" (or 0 passages)
        │       ──► [build_abstention_answer()] (NO LLM call)
        │               └── Returns refusal + stop_reason + available_sources
        │
        └── decision == "ANSWER"
                ──► [GroundedPromptBuilder.build()]
                │       Formats [1]..[K] passages + optional uncovered/conflict notes
                │       Returns (system_prompt, user_prompt, source_refs)
                ▼
                [LLMProvider.generate()] (Ollama / Groq / Mock)
                │       Guards against empty/whitespace-only LLM output
                ▼
                [extract_citation_ids(answer_text)]
                        ├── Valid 1..K IDs     ──► cited_sources (list[CitationRef])
                        └── Out-of-range IDs   ──► invalid_citation_ids (flagged)
```

### Key Design Details to Remember
1. **Citation regex supports grouped brackets:**  
   `_CITATION_GROUP_RE` (`r"\[(\d+(?:\s*,\s*\d+)*)\]"`) parses both `[1]` and `[1, 2]` in first-seen order without duplicates. Valid indices map to `CitationRef` entries; out-of-range numbers (e.g., `[99]`) are kept in `invalid_citation_ids` instead of crashing or being silently dropped.
2. **Concrete numeric examples prevent literal placeholders in small LLMs:**  
   When `user_prompt` used `"[N]"` as a placeholder, `llama3.2:3b` literally copied `[N]` into answers alongside `[1]`. Specifying `"exact passage number such as [1] or [2]"` resolved this in live runs.
3. **Interchangeable LLM setup (Local + API):**  
   `AnswerGenerator` depends only on `LLMProvider` (`generate()`, `health_check()`, `provider_name`, `active_model`). Local dev uses Ollama (`llama3.2:3b` via Homebrew + `ollama pull llama3.2:3b`), while evaluation can switch to `llama3.1:8b` (`use_eval_model=True`) or an API provider via `LLMFactory`.

---

## 4. Edge Cases Audited & Fixed Before Phase 8

1. **Literal `[N]` placeholder echoed by `llama3.2:3b`:**  
   Replaced `"[N]"` wording in `GroundedPromptBuilder.build()` with `"exact passage number such as [1] or [2]"`, eliminating bogus `[N]` tags in live output.
2. **`use_eval_model=True` ignored after a prior default request:**  
   In `api/routers/query.py`, checking `answer_generator._llm is None` stopped working after the first request lazily cached the default `dev` LLM on the singleton `AnswerGenerator`. Added `has_custom_llm` property (`self._has_custom_llm = llm_provider is not None`) on `AnswerGenerator` so injected test/custom mocks are preserved while `use_eval_model=True` still selects `LLMFactory.create_for_evaluation()` cleanly on later requests.
3. **Empty / whitespace-only LLM reply silently marked `ANSWER`:**  
   `AnswerGenerator.generate()` now raises `RuntimeError` if `llm_response.content.strip()` is empty (mapped to HTTP `503` by `POST /api/query`) instead of returning an empty ungrounded `"ANSWER"`.

---

## 5. Quick Commands to Revise / Test Phase 7 Anytime

```bash
cd "/Users/aryanbutola/Desktop/major project code"
conda deactivate 2>/dev/null || true
source .venv/bin/activate

# Run Phase 7 unit & API tests
pytest tests/unit/test_prompt_builder.py tests/unit/test_answer_generator.py tests/integration/test_query_api.py -v

# Run full Phase 1-7 test suite
pytest -v

# Run Phase 7 demo offline (no Ollama needed)
python scripts/demo_phase7.py --mock

# Run Phase 7 demo live (requires Ollama app running + llama3.2:3b pulled)
python scripts/demo_phase7.py
```

### How Phase 8 Connects Next
In **Phase 8 (`src/verification/`)**, `GeneratedAnswer.answer_text` and `GeneratedAnswer.available_sources` (plus `cited_sources` / `invalid_citation_ids`) feed directly into **Claim-Level Verification & Provenance**: decomposing generated answers into atomic factual claims, verifying each claim against evidence passages via NLI, flagging unsupported claims, and linking every supported claim to verified source citations.
