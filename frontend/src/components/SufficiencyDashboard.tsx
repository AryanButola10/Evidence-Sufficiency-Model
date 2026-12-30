"use client";

import { AlertTriangle, CheckCircle2, Compass, GitBranch, ShieldAlert } from "lucide-react";
import type { DecisionStep, ESMResult, EvidenceEvaluation } from "@/types/rag";

interface SufficiencyDashboardProps {
  finalDecision: string;
  stopReason: string;
  iterationsExecuted: number;
  esm: ESMResult;
  evaluation: EvidenceEvaluation;
  trace: DecisionStep[];
}

function decisionBadge(decision: string) {
  if (decision === "ANSWER") return "green";
  if (decision === "RETRIEVE_MORE") return "amber";
  return "red";
}

function meterColor(signal: string, value: number): string {
  if (signal === "contradiction") {
    return value >= 0.5 ? "#ef4444" : "#10b981";
  }
  if (value >= 0.65) return "#10b981";
  if (value >= 0.35) return "#f59e0b";
  return "#ef4444";
}

export function SufficiencyDashboard({
  finalDecision,
  stopReason,
  iterationsExecuted,
  esm,
  evaluation,
  trace,
}: SufficiencyDashboardProps) {
  const scorePct = Math.round(esm.sufficiency_score * 100);
  const confPct = Math.round(esm.confidence * 100);

  return (
    <section className="card stack-md">
      <div className="card-header" style={{ marginBottom: 0 }}>
        <h3 className="card-title">
          <Compass size={17} />
          Evidence Sufficiency Dashboard &amp; Adaptive Decision
        </h3>
        <span className={`badge ${decisionBadge(finalDecision)}`}>
          {finalDecision === "ANSWER" ? <CheckCircle2 size={13} /> : <ShieldAlert size={13} />}
          {finalDecision} ({iterationsExecuted} iter{iterationsExecuted > 1 ? "s" : ""})
        </span>
      </div>

      {/* Decision Summary */}
      <div
        className={`alert ${finalDecision === "ANSWER" ? "success" : "warn"}`}
        style={{ justifyContent: "space-between", alignItems: "center" }}
      >
        <div>
          <div style={{ fontWeight: 650 }}>{esm.assessment.summary}</div>
          <div className="small" style={{ opacity: 0.9, marginTop: "0.2rem" }}>
            <strong>Stop Reason:</strong> {stopReason}
          </div>
          {finalDecision !== "ANSWER" && esm.assessment.weaknesses.length > 0 && (
            <div className="small" style={{ opacity: 0.92, marginTop: "0.35rem" }}>
              <strong>Signal Bottlenecks:</strong> {esm.assessment.weaknesses.join(" • ")}
            </div>
          )}
        </div>
        {esm.assessment.conflict_override_applied && (
          <span className="badge red">
            <AlertTriangle size={12} /> Conflict Override
          </span>
        )}
      </div>

      {/* ESM Score & Confidence Gauge */}
      <div className="controls-grid">
        <div className="doc-item">
          <div className="row-wrap" style={{ justifyContent: "space-between" }}>
            <span className="field-label" style={{ marginBottom: 0 }}>
              Sufficiency Score ({esm.strategy})
            </span>
            <strong style={{ fontSize: "1.05rem" }}>{esm.sufficiency_score.toFixed(3)}</strong>
          </div>
          <div className="meter-track" title="Markers at 0.35 (Abstain) and 0.65 (Answer)">
            <div
              className="meter-fill"
              style={{
                width: `${scorePct}%`,
                background: meterColor("esm", esm.sufficiency_score),
              }}
            />
            <div className="threshold-marker" style={{ left: "35%" }} />
            <div className="threshold-marker" style={{ left: "65%" }} />
          </div>
          <div className="row-wrap small muted" style={{ justifyContent: "space-between" }}>
            <span>0.0 Abstain</span>
            <span>0.35 | 0.65</span>
            <span>Answer 1.0</span>
          </div>
        </div>

        <div className="doc-item">
          <div className="row-wrap" style={{ justifyContent: "space-between" }}>
            <span className="field-label" style={{ marginBottom: 0 }}>
              Evidence-Derived Confidence
            </span>
            <strong style={{ fontSize: "1.05rem" }}>{esm.confidence.toFixed(3)}</strong>
          </div>
          <div className="meter-track">
            <div
              className="meter-fill"
              style={{
                width: `${confPct}%`,
                background: "linear-gradient(90deg, #6366f1, #06b6d4)",
              }}
            />
          </div>
          <div className="small muted">
            Recommended by ESM: <strong>{esm.recommended_action}</strong>
          </div>
        </div>
      </div>

      {/* 5 Evidence Characteristics */}
      <div className="stack-sm">
        <div className="field-label">Five Evidence Characteristics</div>
        {esm.signal_contributions.map((sig) => {
          const pct = Math.round(sig.raw_value * 100);
          return (
            <div key={sig.signal} className="doc-item" style={{ opacity: sig.enabled ? 1 : 0.55 }}>
              <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                <div className="row-wrap">
                  <span style={{ fontSize: "0.84rem", fontWeight: 600, textTransform: "capitalize" }}>
                    {sig.signal.replace("_", " ")}
                  </span>
                  {!sig.enabled && <span className="badge red">ABLATED</span>}
                </div>
                <span className="small muted">
                  raw=<strong>{sig.raw_value.toFixed(3)}</strong> &bull; weight=
                  {sig.weight.toFixed(2)} &bull; contrib=<strong>{sig.contribution.toFixed(3)}</strong>
                </span>
              </div>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{
                    width: `${pct}%`,
                    background: sig.enabled ? meterColor(sig.signal, sig.raw_value) : "#64748b",
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>

      {/* Coverage Aspects */}
      {evaluation.coverage_details.query_aspects.length > 0 && (
        <div className="stack-sm">
          <div className="field-label">
            Query Aspect Coverage ({Math.round(evaluation.summary.collective_coverage * 100)}%)
          </div>
          <div className="row-wrap">
            {evaluation.coverage_details.covered_aspects.map((aspect) => (
              <span key={`cov-${aspect}`} className="badge green">
                ✓ {aspect}
              </span>
            ))}
            {evaluation.coverage_details.uncovered_aspects.map((aspect) => (
              <span key={`unc-${aspect}`} className="badge amber">
                ? {aspect} (uncovered)
              </span>
            ))}
          </div>
        </div>
      )}

      {/* Adaptive Iteration Timeline */}
      {trace.length > 0 && (
        <div className="stack-sm">
          <div className="field-label">
            <GitBranch size={12} style={{ verticalAlign: "middle", marginRight: 4 }} />
            Adaptive Decision Trace ({trace.length} step{trace.length > 1 ? "s" : ""})
          </div>
          <div>
            {trace.map((step) => (
              <div key={step.iteration} className="trace-item">
                <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                  <span style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                    Iteration {step.iteration}: &ldquo;{step.query_used}&rdquo;
                  </span>
                  <span className={`badge ${decisionBadge(step.decision_taken)}`}>
                    {step.decision_taken}
                  </span>
                </div>
                <div className="small muted">
                  +{step.new_passages_count} new (pool={step.total_pool_count}) &bull; esm=
                  <strong>{step.esm_score.toFixed(3)}</strong> &bull; {step.reason}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
