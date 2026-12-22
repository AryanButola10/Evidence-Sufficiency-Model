"use client";

import { Loader2, Play, SlidersHorizontal } from "lucide-react";
import type {
  AggregationStrategy,
  QueryRequest,
  RetrievalMode,
  SignalName,
} from "@/types/rag";

const ALL_SIGNALS: { id: SignalName; label: string }[] = [
  { id: "relevance", label: "Relevance" },
  { id: "entailment", label: "Entailment" },
  { id: "contradiction", label: "Contradiction" },
  { id: "source_reliability", label: "Source Reliability" },
  { id: "coverage", label: "Coverage" },
];

const SAMPLE_PROMPTS = [
  "What nationality was the director of Inception?",
  "How does Evidence Sufficiency Modeling decide between ANSWER and ABSTAIN?",
  "When was Alpha Research Lab founded?",
];

interface QueryWorkspaceProps {
  query: string;
  onQueryChange: (q: string) => void;
  config: Omit<QueryRequest, "query">;
  onConfigChange: (next: Omit<QueryRequest, "query">) => void;
  onSubmit: () => void;
  loading: boolean;
  hasDocuments: boolean;
}

export function QueryWorkspace({
  query,
  onQueryChange,
  config,
  onConfigChange,
  onSubmit,
  loading,
  hasDocuments,
}: QueryWorkspaceProps) {
  const disabled = config.disabled_signals ?? [];

  function toggleSignal(sig: SignalName) {
    const exists = disabled.includes(sig);
    const next = exists ? disabled.filter((s) => s !== sig) : [...disabled, sig];
    onConfigChange({ ...config, disabled_signals: next });
  }

  return (
    <section className="card stack-md">
      <div className="card-header" style={{ marginBottom: 0 }}>
        <h2 className="card-title">
          <SlidersHorizontal size={17} />
          Reliability-Oriented Query &amp; ESM Controls
        </h2>
        <span className="badge cyan">Phases 3 &rarr; 8 Live Pipeline</span>
      </div>

      <form
        className="stack-md"
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit();
        }}
      >
        <div>
          <label htmlFor="rag-query-input" className="field-label">
            Research Question
          </label>
          <textarea
            id="rag-query-input"
            className="textarea"
            placeholder="Ask a single-hop or multi-hop question grounded in your uploaded PDFs..."
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
          />
          <div className="row-wrap" style={{ marginTop: "0.45rem" }}>
            <span className="small muted">Quick prompts:</span>
            {SAMPLE_PROMPTS.map((sample) => (
              <button
                key={sample}
                type="button"
                className="btn btn-sm"
                onClick={() => onQueryChange(sample)}
              >
                {sample}
              </button>
            ))}
          </div>
        </div>

        <div className="controls-grid">
          <div>
            <label htmlFor="retrieval-mode" className="field-label">
              Retrieval Mode
            </label>
            <select
              id="retrieval-mode"
              className="select"
              value={config.mode}
              onChange={(e) =>
                onConfigChange({ ...config, mode: e.target.value as RetrievalMode })
              }
            >
              <option value="hybrid">Hybrid (BM25 + BGE-M3 + RRF)</option>
              <option value="bm25">BM25 Only (Lexical Baseline)</option>
              <option value="semantic">BGE-M3 Only (Dense Semantic)</option>
            </select>
          </div>

          <div>
            <label htmlFor="esm-strategy" className="field-label">
              ESM Strategy
            </label>
            <select
              id="esm-strategy"
              className="select"
              value={config.strategy ?? "gated"}
              onChange={(e) =>
                onConfigChange({ ...config, strategy: e.target.value as AggregationStrategy })
              }
            >
              <option value="gated">Gated (Recommended)</option>
              <option value="weighted_sum">Weighted Sum</option>
              <option value="min_bottleneck">Min Bottleneck</option>
            </select>
          </div>

          <div>
            <label htmlFor="max-iterations" className="field-label">
              Max Adaptive Iterations
            </label>
            <select
              id="max-iterations"
              className="select"
              value={config.max_iterations ?? 3}
              onChange={(e) =>
                onConfigChange({ ...config, max_iterations: Number(e.target.value) })
              }
            >
              {[1, 2, 3, 4, 5].map((n) => (
                <option key={n} value={n}>
                  {n} {n === 1 ? "Pass (No Retry)" : "Iterations"}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="top-k" className="field-label">
              Passages / Pass (Top-K)
            </label>
            <select
              id="top-k"
              className="select"
              value={config.top_k}
              onChange={(e) => onConfigChange({ ...config, top_k: Number(e.target.value) })}
            >
              {[2, 3, 5, 8, 10].map((k) => (
                <option key={k} value={k}>
                  Top-{k}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="row-wrap" style={{ justifyContent: "space-between", gap: "0.8rem" }}>
          <div className="stack-sm">
            <span className="field-label" style={{ marginBottom: 0 }}>
              Ablation Toggles (Disable Signals to Test Objective 7)
            </span>
            <div className="row-wrap">
              {ALL_SIGNALS.map((sig) => {
                const isDisabled = disabled.includes(sig.id);
                return (
                  <button
                    key={sig.id}
                    type="button"
                    className={`badge ${isDisabled ? "red" : "green"}`}
                    style={{ cursor: "pointer", padding: "0.28rem 0.6rem" }}
                    onClick={() => toggleSignal(sig.id)}
                    title={isDisabled ? "Click to re-enable signal" : "Click to ablate signal"}
                  >
                    {isDisabled ? `✕ ${sig.label} (Ablated)` : `✓ ${sig.label}`}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="row-wrap">
            <label className="row-wrap small" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={config.use_reranker}
                onChange={(e) =>
                  onConfigChange({ ...config, use_reranker: e.target.checked })
                }
              />
              Cross-Encoder Rerank
            </label>
            <label className="row-wrap small" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={config.verify_claims}
                onChange={(e) =>
                  onConfigChange({ ...config, verify_claims: e.target.checked })
                }
              />
              Verify Claims (Phase 8)
            </label>
            <label className="row-wrap small" style={{ cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={config.use_eval_model}
                onChange={(e) =>
                  onConfigChange({ ...config, use_eval_model: e.target.checked })
                }
              />
              Eval LLM (8B)
            </label>
          </div>
        </div>

        <div className="row-wrap" style={{ justifyContent: "space-between" }}>
          <span className="small muted">
            {hasDocuments
              ? "Ready: uploaded PDFs will be evaluated by ESM before generation."
              : "Upload at least one PDF on the left before submitting a query."}
          </span>
          <button
            type="submit"
            className="btn btn-primary"
            disabled={loading || !hasDocuments || query.trim().length < 3}
          >
            {loading ? (
              <>
                <Loader2 size={15} className="spinner" />
                Running Pipeline...
              </>
            ) : (
              <>
                <Play size={15} />
                Run Reliability RAG
              </>
            )}
          </button>
        </div>
      </form>
    </section>
  );
}
