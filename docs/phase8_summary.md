# Phase 8 Revision Guide — Claim-Level Verification & Provenance

**Purpose:** Quick self-contained revision notes for Phase 8 so you can review how atomic claim extraction, batched NLI verification, inline citation auditing, source provenance mapping, and the multi-hop/conflict fixes work when integrating Phase 9–10 evaluations (HotpotQA & RAGTruth) or preparing for your viva.

---

## 1. Why Phase 8 Exists (Research Goal)
In Phases 5–6, the Evidence Sufficiency Model (`ANSWER` / `RETRIEVE_MORE` / `ABSTAIN`) checks the **retrieved passages before generation**.  
In Phase 7, the LLM writes a grounded answer with `[1]`, `[2]` citations — yet small or uncalibrated LLMs can still **hallucinate extra facts** or attach **inaccurate citations**.  

Phase 8 runs **after generation** as an independent fact-checker and provenance auditor (Objective 5):
1. **Atomic Claim Decomposition:** Splits the generated answer into individual factual claims while preserving and stripping inline `[1]`, `[2]` markers so NLI scores clean natural language.
2. **Batched NLI Verification:** Checks every `(passage, claim)` pair in a single forward pass using the **same shared `DeBERTa-v3` NLI backend** as Phase 4 (saving ~0.7–0.8 GB unified memory) and classifies each claim as `SUPPORTED`, `CONTRADICTED`, or `INSUFFICIENT`.
3. **Citation & Provenance Auditing:** Maps every supported claim back to its exact `DocumentChunk` (`document_name`, `page_number`, `snippet`), flags bogus inline citations (`missing_citations`), suggests valid sources for uncited claims (`suggested_citations`), and computes **`faithfulness_score`**, **`hallucination_rate`**, and **`citation_precision`**.

---

## 2. File Map (Where Everything Lives)

| File | Responsibility |
|---|---|
| `src/verification/models.py` | `ClaimSupportLabel`, `ExtractedClaim`, `ClaimEvidenceMatch`, `VerifiedClaim`, `ProvenanceEntry`, `VerificationResult` |
| `src/verification/claim_extractor.py` | `ClaimExtractor` — deterministic abbreviation-safe sentence/clause splitter (+ optional LLM-assisted decomposition with automatic rule fallback) |
| `src/verification/claim_verifier.py` | `ClaimVerifier` — batched NLI verification classifying `SUPPORTED` / `CONTRADICTED` / `INSUFFICIENT` and checking citation bounds/entailment |
| `src/verification/provenance_mapper.py` | `ProvenanceMapper` — `build_provenance()`, `verify_text()` (RAGTruth-ready), `verify_answer()`, and faithfulness/hallucination/citation metrics |
| `src/evidence_evaluation/entailment_scorer.py` | Upgraded WH-to-declarative `default_query_hypothesis()` + `score_collective()` for multi-hop joint entailment |
| `src/evidence_evaluation/contradiction_detector.py` | Added `min_shared_tokens=1` and `min_passage_relevance=0.25` guards to prevent false cross-topic NLI conflicts |
| `src/evidence_evaluation/evidence_evaluator.py` | Exposes `self.nli_backend`, incorporates `score_collective()`, and passes `relevance_scores` to contradiction detection |
| `src/generation/prompt_builder.py` | Refined `DEFAULT_SYSTEM_PROMPT` & `user_prompt` so multi-hop facts are synthesized directly instead of emitting non-committal disclaimers |
| `src/orchestration/pipeline.py` | `EndToEndRAGResult.verification` + `AdaptiveRAGPipeline.run_with_generation(..., verify=True)` sharing `evaluator.nli_backend` |
| `api/routers/verification.py` | FastAPI endpoint `POST /api/verification/verify` (explicit `passages` or auto-retrieved from indexed store) |
| `api/routers/query.py` | `POST /api/query` now includes `verification` (controlled by `verify_claims=True`) |
| `api/dependencies.py` & `api/main.py` | `get_provenance_mapper()` sharing `EvidenceEvaluator.nli_backend`; mounted `/api/verification`; `/health` updated to `v0.8.0` (`claim_verification=True`) |
| `scripts/demo_phase8.py` | 3-case demo (`--mock` offline or live DeBERTa-v3 + Ollama) printing full `Reference Passages`, per-claim provenance, and metrics |
| `tests/unit/test_claim_extractor.py` | Tests for citation stripping, abbreviations, decimals, noun phrases, compound clauses, bullets, and LLM fallback |
| `tests/unit/test_claim_verifier.py` | Tests for single-batch NLI matrix scoring, `SUPPORTED`/`CONTRADICTED`/`INSUFFICIENT`, empty passages, and out-of-range IDs |
| `tests/unit/test_provenance_mapper.py` | Tests for `faithfulness_score`, `hallucination_rate`, `citation_precision`, missing/suggested citations, and clean abstention |
| `tests/integration/test_verification_api.py` | API tests for `/health` (`v0.8.0`) and `POST /api/verification/verify` (explicit passages + uploaded store + error handling) |
| `tests/integration/test_query_api.py` | Extended API tests asserting `verification` payload in `POST /api/query` for both `ANSWER` and `ABSTAIN` |

---

## 3. Step-by-Step Workflow Inside Phase 8

```text
GeneratedAnswer (from Phase 7) + RetrievedPassages (from Phase 6)
        │
        ├── abstained == True ──► Return clean VerificationResult
        │                         (claims=0, faithfulness=1.0, hallucination=0.0, overall_verified=True)
        │
        └── abstained == False
                ▼
        [1. ClaimExtractor.extract(answer_text)]
                Produces atomic claims [C1..Cm] with cited_ids extracted & brackets stripped
                ▼
        [2. ClaimVerifier.verify_claims(claims, passages)]
                One batched DeBERTa-v3 call over all (passage_j, claim_i) pairs
                Classifies each claim: SUPPORTED / CONTRADICTED / INSUFFICIENT
                Checks citation_valid (cited_ids non-empty, in range 1..K, all cited passages support claim)
                ▼
        [3. ProvenanceMapper.build_provenance() + Metrics]
                Outputs verified_citation_ids, missing_citations, suggested_citations
                Computes faithfulness_score, hallucination_rate, citation_precision, overall_verified
```

---

## 4. Key Insights & Bugs Resolved During Live Verification

1. **Multi-hop pre-generation entailment (`0.001` → `0.989`):**  
   Meta-wrapping `"What nationality was the director of Inception?"` as `"This passage provides information to answer: ..."` caused real `DeBERTa-v3` to output `0.002` even after retrieving both hops. Converting WH queries into natural declarative statements (`"The nationality of the director of Inception was stated."`) and adding `score_collective()` over the combined top passages enabled Step 2 of Case 1 to jump cleanly from `RETRIEVE_MORE` (`0.527`) to `ANSWER` (`esm=0.795`, `max_ent=0.989`).
2. **False cross-topic NLI conflicts (`conflicts=5` → `conflicts=1`):**  
   DeBERTa-v3 predicts `contradiction ≈ 0.999` on completely unrelated sentences with different years (e.g., *Inception (2010)* vs *Alpha Research Lab (1995)*). Adding `min_shared_tokens=1` and `min_passage_relevance=0.25` in `ContradictionDetector` prevents HotpotQA-style unrelated distractors from triggering spurious abstentions.
3. **LLM disclaimer phrasing in `llama3.2:3b`:**  
   Removing the vague *"state what is missing"* rule in `DEFAULT_SYSTEM_PROMPT` and instructing the model to connect shared-entity facts directly eliminated Case 1's *"cannot be determined"* disclaimer — producing two clean grounded sentences verified at `Faithfulness=1.000` (`ent=0.99` and `ent=0.98`) and `Citation Precision=1.000`.
4. **Live `demo_phase8.py` readability for viva/demos:**  
   Added `Reference Passages (checked by NLI):` and per-claim `matched_ref` / `conflict_ref` / `evidence_note` lines so every claim's verdict is immediately traceable to exact passage text on screen.

---

## 5. Quick Commands to Revise / Test Phase 8 Anytime

```bash
cd "/Users/aryanbutola/Desktop/major project code"
conda deactivate 2>/dev/null || true
source .venv/bin/activate

# Run Phase 8 unit & API tests
pytest tests/unit/test_claim_extractor.py tests/unit/test_claim_verifier.py tests/unit/test_provenance_mapper.py tests/integration/test_verification_api.py -v

# Run full Phase 1-8 test suite
pytest -v

# Run Phase 8 demo offline (instant, zero downloads)
python scripts/demo_phase8.py --mock

# Run Phase 8 demo live (requires Ollama running + DeBERTa-v3 cached)
python scripts/demo_phase8.py
```

### How Phase 9 & Phase 10 Connect Next
- **Dataset Evaluation Track 1 (HotpotQA):** Tests multi-hop retrieval + Phase 4–6 ESM `ANSWER` / `RETRIEVE_MORE` / `ABSTAIN` under controlled evidence removal and distractor injection.
- **Dataset Evaluation Track 2 (RAGTruth):** Feeds RAGTruth responses and source contexts directly into `ProvenanceMapper.verify_text()` / `POST /api/verification/verify` to measure claim-level hallucination detection, faithfulness, and citation accuracy.
