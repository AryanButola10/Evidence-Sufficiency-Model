"use client";

import { FlaskConical } from "lucide-react";

const BASELINES = [
  {
    id: "B1",
    name: "Conventional BM25 RAG",
    description: "Lexical retrieval + direct LLM generation (no ESM, no verification).",
    status: "Phase 10",
  },
  {
    id: "B2",
    name: "Hybrid + Rerank RAG",
    description: "BM25 + BGE-M3 + RRF + BGE Reranker + LLM generation (no ESM).",
    status: "Phase 10",
  },
  {
    id: "B3",
    name: "Hybrid + Evidence Evaluation",
    description: "Adds 5-signal EvidenceEvaluator scores without ESM-driven abstention/retries.",
    status: "Phase 10",
  },
  {
    id: "Proposed",
    name: "Full ESM-RAG (Phases 3–8)",
    description:
      "Hybrid retrieval + 5-signal evaluation + ESM + Adaptive RETRIEVE_MORE/ABSTAIN + Claim Verification.",
    status: "Active in Workbench",
  },
];

export function ExperimentsPreviewTab() {
  return (
    <div className="stack-lg">
      <div className="card stack-md">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">
            <FlaskConical size={17} />
            Dual-Track Experimental Evaluation Plan (Phase 10)
          </h2>
          <span className="badge cyan">HotpotQA &bull; RAGTruth</span>
        </div>

        <p className="small muted">
          All backend components (Hybrid Retrieval, 5-Signal Evaluation, Evidence Sufficiency Model,
          Adaptive Decision Loop, Grounded Generation, and Claim Verification) are live and ready
          for Phase 10 benchmark runs and MLflow tracking.
        </p>

        <div className="results-split">
          <div className="doc-item">
            <div className="row-wrap" style={{ justifyContent: "space-between" }}>
              <strong>Track 1 — Primary Dataset: HotpotQA</strong>
              <span className="badge indigo">Multi-Hop &amp; Sufficiency</span>
            </div>
            <p className="small muted" style={{ marginTop: "0.35rem" }}>
              Evaluates supporting-fact retrieval, collective multi-hop coverage, accuracy/F1, and
              controlled evidence-removal / distractor-injection experiments testing{" "}
              <code>ANSWER</code>, <code>RETRIEVE_MORE</code>, and <code>ABSTAIN</code>.
            </p>
          </div>

          <div className="doc-item">
            <div className="row-wrap" style={{ justifyContent: "space-between" }}>
              <strong>Track 2 — Secondary Dataset: RAGTruth</strong>
              <span className="badge green">Hallucination &amp; Provenance</span>
            </div>
            <p className="small muted" style={{ marginTop: "0.35rem" }}>
              Uses original human-annotated hallucinations and source contexts via{" "}
              <code>POST /api/verification/verify</code> to benchmark faithfulness, unsupported claim
              recall, and citation precision.
            </p>
          </div>
        </div>
      </div>

      <div className="card stack-md">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h3 className="card-title">Baseline Comparison &amp; Ablation Matrix</h3>
        </div>
        <div className="table-wrap">
          <table className="research-table">
            <thead>
              <tr>
                <th>Configuration</th>
                <th>Description</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {BASELINES.map((b) => (
                <tr key={b.id}>
                  <td>
                    <strong>{b.id}:</strong> {b.name}
                  </td>
                  <td className="muted">{b.description}</td>
                  <td>
                    <span className={`badge ${b.id === "Proposed" ? "green" : "neutral"}`}>
                      {b.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
