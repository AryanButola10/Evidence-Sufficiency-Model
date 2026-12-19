# Phase 6 Revision Guide — Adaptive Decision & Targeted Retrieval

**Purpose:** Quick self-contained revision notes for Phase 6 so you can review how the adaptive loop, stopping conditions, query reformulation, and LangGraph-ready orchestration work whenever integrating Phases 7–11 or preparing for viva.

---

## 1. Why Phase 6 Exists (Research Goal)
In Phase 5, the **Evidence Sufficiency Model (ESM)** outputs a *single-step* recommendation: `ANSWER`, `RETRIEVE_MORE`, or `ABSTAIN`.  
Phase 6 turns `RETRIEVE_MORE` into an **evidence-driven feedback loop** that:
1. Targets **what is actually missing** (e.g., an uncovered hop in HotpotQA or an unresolved passage conflict),
2. **Accumulates** complementary passages across iterations instead of discarding Iteration 1's evidence, and
3. Guarantees **termination** via strict stopping conditions so the system never spins infinitely.

---

## 2. File Map (Where Everything Lives)

| File | Responsibility |
|---|---|
| `src/decision/models.py` | `AdaptiveDecisionConfig`, `DecisionStepRecord` (per-step audit trail), `AdaptiveDecisionResult` |
| `src/decision/query_reformulator.py` | `TargetedQueryReformulator` — deterministic query rewriting using `uncovered_aspects`, `covered_aspects`, and `has_conflict` |
| `src/decision/adaptive_decision.py` | `merge_evidence_pool()` + `AdaptiveDecisionEngine` (`retrieve_step`, `evaluate_step`, `decide_action`, `run`) |
| `src/orchestration/pipeline.py` | `PipelineState` + `AdaptiveRAGPipeline` (LangGraph-compatible state machine linking Phases 3 → 4 → 5 → 6) |
| `api/routers/decision.py` | FastAPI endpoint `POST /api/decision/run` |
| `scripts/demo_phase6.py` | Offline 3-case demo (`ANSWER`, `RETRIEVE_MORE → ANSWER`, `RETRIEVE_MORE → ABSTAIN`) |
| `tests/unit/test_adaptive_decision.py` | Unit & edge-case tests for reformulator, pool merging, stopping guards, and multi-hop loops |
| `tests/integration/test_decision_api.py` | API tests for `/health` (`v0.6.0`) and `POST /api/decision/run` |

---

## 3. Step-by-Step Workflow Inside One Run

```text
query ─► [1. Retrieve] (exclude seen_chunk_ids on iter >= 2)
             │
             ▼
         [2. Merge Evidence Pool] (merge_evidence_pool — keeps unseen chunks)
             │
             ▼
         [3. Evaluate + ESM] (skip if iter >= 2 and 0 unseen chunks added)
             │
             ▼
         [4. Decide Action] (AdaptiveDecisionEngine.decide_action)
             ├── "ANSWER"        ──► Stop & return selected_passages + trace
             ├── "ABSTAIN"       ──► Stop & return stop_reason + trace
             └── "RETRIEVE_MORE" ──► [5. TargetedQueryReformulator] ──► back to [1]
```

### Key Design Details to Remember
1. **Always evaluate the *cumulative* pool against the *original* query:**  
   Iteration 2 searches with a targeted query (e.g., `"nationality director inception"`), **not** to replace Iteration 1's passage, but to merge both passages (`pool = [P1, P2]`) and re-evaluate `{P1, P2}` against the original user question. That is how multi-hop `collective_coverage` jumps from `0.667` to `1.000`.
2. **Every decision step is logged (`DecisionStepRecord`):**  
   Records `iteration`, `query_used`, `new_passages_count`, `total_pool_count`, `esm_score`, `confidence`, `esm_recommended_action`, `decision_taken`, `reason`, `uncovered_aspects`, and `has_conflict`.

---

## 4. Stopping Conditions & Anti-Infinite-Loop Guards

`AdaptiveDecisionEngine.decide_action()` checks guards in strict order:
1. **`ESM == ANSWER`** → Stop immediately and return `ANSWER`.
2. **`ESM == ABSTAIN`** → Stop immediately and return `ABSTAIN`.
3. **`iteration >= 2` and `new_passages_count == 0`** (`stop_on_no_new_evidence=True`) → Stop with `ABSTAIN` (and `evaluate_step` skips redundant DeBERTa-v3 re-inference on the unchanged pool).
4. **`iteration >= max_iterations`** (default `settings.esm_max_retrieval_iterations = 3`) → Force `ABSTAIN`.
5. **`iteration >= 2` and `(score - prev_score) < min_score_delta`** (when `min_score_delta > 0`) → Stop with `ABSTAIN`.
6. **Otherwise** → `RETRIEVE_MORE`, reformulating a non-duplicate query via `used_queries` tracking and passing `seen_chunk_ids` as `exclude_chunk_ids` to `HybridRetriever`.

---

## 5. Edge Cases Audited & Fixed Before Phase 7

1. **Blank query validation:** Empty/whitespace queries now raise `ValueError` (mapped to HTTP `422` in `POST /api/decision/run`).
2. **Evidence pool capacity protection:** `merge_evidence_pool()` guarantees space for newly discovered follow-up passages even when `existing` already fills `max_pool_size`, instead of silently evicting new lower-scored follow-up hits.
3. **Reformulator multi-iteration depth:** Added per-aspect queries (`aspect + anchor`, `aspect`) so runs with higher `max_iterations` don't exhaust unique reformulations prematurely.
4. **Skip redundant DeBERTa-v3 pass:** When a follow-up retrieval yields `0` unseen passages, `evaluate_step()` reuses the prior evaluation/ESM result instead of running an identical NLI pass before stopping.
5. **Single source of truth:** `AdaptiveRAGPipeline` delegates step methods directly to `AdaptiveDecisionEngine` so the built-in runner and optional `build_langgraph()` graph stay identical.

---

## 6. Quick Commands to Revise / Test Phase 6 Anytime

```bash
cd "/Users/aryanbutola/Desktop/major project code"
conda deactivate 2>/dev/null || true
source .venv/bin/activate

# Run Phase 6 unit & API tests
pytest tests/unit/test_adaptive_decision.py tests/integration/test_decision_api.py -v

# Run full Phase 1-6 test suite
pytest -v

# Run the 3-scenario Phase 6 demonstration
python scripts/demo_phase6.py
```

### How Phase 7 Connects Next
In Phase 7 (`src/generation/`), whenever `AdaptiveDecisionResult.final_decision == "ANSWER"`, `result.selected_passages` and `result.original_query` will pass straight into an evidence-grounded prompt builder and `LLMFactory.create()`, while `"ABSTAIN"` returns a transparent refusal backed by `result.stop_reason` and `result.decision_trace`.
