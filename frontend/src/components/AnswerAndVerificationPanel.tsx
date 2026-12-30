"use client";

import { AlertCircle, BookOpenCheck, CheckCircle2, FileWarning, Sparkles, XCircle } from "lucide-react";
import type { GeneratedAnswer, ProvenanceEntry, VerificationResult, VerifiedClaim } from "@/types/rag";

interface AnswerAndVerificationPanelProps {
  answer: GeneratedAnswer;
  verification: VerificationResult | null;
  onSelectCitation?: (citationId: number) => void;
}

function renderTextWithCitations(
  text: string,
  onSelectCitation?: (citationId: number) => void
) {
  const parts = text.split(/(\[\d+(?:\s*,\s*\d+)*\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+(?:\s*,\s*\d+)*)\]$/);
    if (match) {
      const firstId = Number(match[1].split(",")[0].trim());
      return (
        <button
          key={idx}
          type="button"
          className="cit-chip"
          style={{ cursor: onSelectCitation ? "pointer" : "default" }}
          onClick={() => onSelectCitation?.(firstId)}
          title={`Jump to reference passage [${firstId}]`}
        >
          {part}
        </button>
      );
    }
    return <span key={idx}>{part}</span>;
  });
}

function claimBadge(label: string) {
  if (label === "SUPPORTED") return "green";
  if (label === "CONTRADICTED") return "red";
  return "amber";
}

export function AnswerAndVerificationPanel({
  answer,
  verification,
  onSelectCitation,
}: AnswerAndVerificationPanelProps) {
  const provenanceByClaim = new Map<number, ProvenanceEntry>();
  for (const entry of verification?.provenance ?? []) {
    provenanceByClaim.set(entry.claim_id, entry);
  }

  return (
    <section className="stack-md">
      {/* Grounded Answer Card */}
      <div className="card stack-md">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h3 className="card-title">
            <Sparkles size={17} />
            Generated Response &amp; Citations
          </h3>
          <div className="row-wrap">
            {answer.abstained ? (
              <span className="badge red">SAFE ABSTENTION (No LLM Hallucination)</span>
            ) : (
              <span className="badge green">
                {answer.llm_provider}/{answer.model} &bull; {answer.total_tokens} tokens
              </span>
            )}
          </div>
        </div>

        <div
          className={answer.abstained ? "alert warn" : "doc-item"}
          style={{
            padding: "0.95rem 1rem",
            fontSize: "0.94rem",
            lineHeight: 1.65,
          }}
        >
          <div>{renderTextWithCitations(answer.answer_text, onSelectCitation)}</div>
        </div>

        {answer.invalid_citation_ids.length > 0 && (
          <div className="alert error">
            <FileWarning size={16} />
            <span>
              Detected out-of-range citation tag(s): [{answer.invalid_citation_ids.join(", ")}]
            </span>
          </div>
        )}

        {answer.cited_sources.length > 0 && (
          <div className="stack-sm">
            <div className="field-label">Cited Source Provenance ({answer.cited_sources.length})</div>
            {answer.cited_sources.map((cit) => (
              <div key={`${cit.citation_id}-${cit.chunk_id}`} className="doc-item">
                <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                  <span style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                    <span className="cit-chip">[{cit.citation_id}]</span> {cit.document_name}
                  </span>
                  <span className="small muted">Page {cit.page_number ?? "N/A"}</span>
                </div>
                <p className="small muted" style={{ marginTop: "0.2rem" }}>
                  &ldquo;{cit.snippet}&rdquo;
                </p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Phase 8 Claim Verification Card */}
      {verification && (
        <div className="card stack-md">
          <div className="card-header" style={{ marginBottom: 0 }}>
            <h3 className="card-title">
              <BookOpenCheck size={17} />
              Claim-Level Verification &amp; Source Audit (Phase 8)
            </h3>
            <span className={`badge ${verification.overall_verified ? "green" : "amber"}`}>
              {verification.overall_verified ? (
                <>
                  <CheckCircle2 size={13} /> Verified
                </>
              ) : (
                <>
                  <AlertCircle size={13} /> Flagged Claims
                </>
              )}
            </span>
          </div>

          <div className="controls-grid">
            <div className="doc-item">
              <span className="field-label" style={{ marginBottom: 0 }}>
                Faithfulness
              </span>
              <strong style={{ fontSize: "1.15rem", color: "#34d399" }}>
                {(verification.faithfulness_score * 100).toFixed(1)}%
              </strong>
              <span className="small muted">
                {verification.supported_claims}/{verification.total_claims} claims supported
              </span>
            </div>

            <div className="doc-item">
              <span className="field-label" style={{ marginBottom: 0 }}>
                Hallucination Rate
              </span>
              <strong
                style={{
                  fontSize: "1.15rem",
                  color: verification.hallucination_rate > 0 ? "#f87171" : "#34d399",
                }}
              >
                {(verification.hallucination_rate * 100).toFixed(1)}%
              </strong>
              <span className="small muted">
                {verification.contradicted_claims} contradicted &bull;{" "}
                {verification.insufficient_claims} insufficient
              </span>
            </div>

            <div className="doc-item">
              <span className="field-label" style={{ marginBottom: 0 }}>
                Citation Precision
              </span>
              <strong style={{ fontSize: "1.15rem", color: "#a5b4fc" }}>
                {(verification.citation_precision * 100).toFixed(1)}%
              </strong>
              <span className="small muted">Inline citations entailed by sources</span>
            </div>
          </div>

          {verification.notes.length > 0 && (
            <div className="alert warn" style={{ flexDirection: "column", gap: "0.25rem" }}>
              {verification.notes.map((note, idx) => (
                <div key={idx} className="small">
                  &bull; {note}
                </div>
              ))}
            </div>
          )}

          {verification.claims.length > 0 && (
            <div className="stack-sm">
              <div className="field-label">
                Atomic Claim Verdicts ({verification.claims.length})
              </div>
              {verification.claims.map((claim: VerifiedClaim) => {
                const prov = provenanceByClaim.get(claim.claim_id);
                return (
                  <div key={claim.claim_id} className="doc-item">
                    <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                      <div className="row-wrap">
                        <span className="badge neutral">Claim #{claim.claim_id}</span>
                        <span className={`badge ${claimBadge(claim.label)}`}>{claim.label}</span>
                        {claim.citation_valid ? (
                          <span className="badge green">
                            <CheckCircle2 size={11} /> Citations Valid
                          </span>
                        ) : (
                          <span className="badge red">
                            <XCircle size={11} /> Citation Issue
                          </span>
                        )}
                      </div>
                      <span className="small muted">
                        ent={claim.entailment_score.toFixed(2)} &bull; con=
                        {claim.contradiction_score.toFixed(2)}
                      </span>
                    </div>

                    <p style={{ fontSize: "0.88rem", marginTop: "0.35rem", fontWeight: 500 }}>
                      {claim.claim_text}
                    </p>

                    {prov && (
                      <div className="row-wrap small muted" style={{ marginTop: "0.25rem" }}>
                        <span>
                          Cited:{" "}
                          {prov.cited_ids.length
                            ? prov.cited_ids.map((id) => `[${id}]`).join(", ")
                            : "none"}
                        </span>
                        {prov.verified_citation_ids.length > 0 && (
                          <span style={{ color: "#34d399" }}>
                            Verified: {prov.verified_citation_ids.map((id) => `[${id}]`).join(", ")}
                          </span>
                        )}
                        {prov.missing_citations.length > 0 && (
                          <span style={{ color: "#f87171" }}>
                            Bad citations:{" "}
                            {prov.missing_citations.map((id) => `[${id}]`).join(", ")}
                          </span>
                        )}
                        {prov.suggested_citations.length > 0 && (
                          <span style={{ color: "#67e8f9" }}>
                            Suggested:{" "}
                            {prov.suggested_citations.map((id) => `[${id}]`).join(", ")}
                          </span>
                        )}
                      </div>
                    )}

                    {claim.supporting_sources.length > 0 && (
                      <div
                        className="small"
                        style={{
                          marginTop: "0.35rem",
                          padding: "0.45rem 0.6rem",
                          background: "rgba(16, 185, 129, 0.08)",
                          borderRadius: 7,
                          border: "1px solid rgba(16, 185, 129, 0.25)",
                        }}
                      >
                        <strong>
                          Supporting Source [{claim.supporting_sources[0].citation_id}]{" "}
                          {claim.supporting_sources[0].document_name}:
                        </strong>{" "}
                        &ldquo;{claim.supporting_sources[0].snippet}&rdquo;
                      </div>
                    )}

                    {claim.contradicting_sources.length > 0 && (
                      <div
                        className="small"
                        style={{
                          marginTop: "0.35rem",
                          padding: "0.45rem 0.6rem",
                          background: "rgba(239, 68, 68, 0.08)",
                          borderRadius: 7,
                          border: "1px solid rgba(239, 68, 68, 0.25)",
                        }}
                      >
                        <strong>
                          Contradicting Source [{claim.contradicting_sources[0].citation_id}]{" "}
                          {claim.contradicting_sources[0].document_name}:
                        </strong>{" "}
                        &ldquo;{claim.contradicting_sources[0].snippet}&rdquo;
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
