"use client";

import { useState } from "react";
import { CheckCircle2, Loader2, Plus, SearchCheck, Trash2 } from "lucide-react";
import { verifyClaims } from "@/lib/api";
import type { VerificationPassageInput, VerificationResult } from "@/types/rag";

export function ClaimAuditTab({ hasDocuments }: { hasDocuments: boolean }) {
  const [query, setQuery] = useState("Who directed Inception and what awards did he win?");
  const [answerText, setAnswerText] = useState(
    "Inception was directed by Christopher Nolan [1]. Christopher Nolan won seven Academy Awards for Inception [2]."
  );
  const [useUploadedStore, setUseUploadedStore] = useState(false);
  const [passages, setPassages] = useState<VerificationPassageInput[]>([
    {
      document_name: "wikipedia_inception.pdf",
      page_number: 1,
      text: "Inception is a 2010 science fiction film; Christopher Nolan served as its director.",
    },
    {
      document_name: "wikipedia_nolan.pdf",
      page_number: 2,
      text: "Christopher Nolan holds British and American dual nationality.",
    },
  ]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<VerificationResult | null>(null);

  async function handleVerify() {
    setLoading(true);
    setError(null);
    try {
      const res = await verifyClaims({
        query,
        answer_text: answerText,
        passages: useUploadedStore ? null : passages,
        top_k: 5,
      });
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="results-split">
      <div className="card stack-md">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">
            <SearchCheck size={17} />
            Standalone Post-Generation Claim &amp; Citation Audit (Phase 8)
          </h2>
          <span className="badge indigo">POST /api/verification/verify</span>
        </div>

        <p className="small muted">
          Inspect any candidate answer against explicit passages (or your uploaded PDFs) using
          DeBERTa-v3 NLI — ideal for auditing RAGTruth examples and catching bogus citations.
        </p>

        <div>
          <label htmlFor="audit-query" className="field-label">
            Question
          </label>
          <input
            id="audit-query"
            className="input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        <div>
          <label htmlFor="audit-answer" className="field-label">
            Candidate Answer Text (with [1], [2] citations)
          </label>
          <textarea
            id="audit-answer"
            className="textarea"
            value={answerText}
            onChange={(e) => setAnswerText(e.target.value)}
          />
        </div>

        <label className="row-wrap small" style={{ cursor: "pointer" }}>
          <input
            type="checkbox"
            checked={useUploadedStore}
            onChange={(e) => setUseUploadedStore(e.target.checked)}
            disabled={!hasDocuments}
          />
          Use uploaded PDFs from sidebar instead of manual passages below
        </label>

        {!useUploadedStore && (
          <div className="stack-sm">
            <div className="row-wrap" style={{ justifyContent: "space-between" }}>
              <span className="field-label" style={{ marginBottom: 0 }}>
                Reference Passages ([1]..[{passages.length}])
              </span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  setPassages([
                    ...passages,
                    { document_name: `source_${passages.length + 1}.pdf`, page_number: 1, text: "" },
                  ])
                }
              >
                <Plus size={12} /> Add Passage
              </button>
            </div>
            {passages.map((p, idx) => (
              <div key={idx} className="doc-item">
                <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                  <span className="cit-chip">[{idx + 1}]</span>
                  <input
                    className="input"
                    style={{ flex: 1, padding: "0.3rem 0.55rem", fontSize: "0.8rem" }}
                    value={p.document_name}
                    onChange={(e) => {
                      const next = [...passages];
                      next[idx] = { ...p, document_name: e.target.value };
                      setPassages(next);
                    }}
                    placeholder="Document name"
                  />
                  {passages.length > 1 && (
                    <button
                      type="button"
                      className="btn btn-danger-ghost"
                      onClick={() => setPassages(passages.filter((_, i) => i !== idx))}
                    >
                      <Trash2 size={13} />
                    </button>
                  )}
                </div>
                <textarea
                  className="textarea"
                  style={{ minHeight: 54, fontSize: "0.82rem" }}
                  value={p.text}
                  onChange={(e) => {
                    const next = [...passages];
                    next[idx] = { ...p, text: e.target.value };
                    setPassages(next);
                  }}
                  placeholder="Enter reference passage text..."
                />
              </div>
            ))}
          </div>
        )}

        {error && <div className="alert error">{error}</div>}

        <button
          type="button"
          className="btn btn-primary"
          onClick={() => void handleVerify()}
          disabled={loading || query.trim().length < 2 || answerText.trim().length < 1}
        >
          {loading ? (
            <>
              <Loader2 size={15} className="spinner" /> Verifying Claims...
            </>
          ) : (
            <>
              <CheckCircle2 size={15} /> Verify Claims &amp; Citations
            </>
          )}
        </button>
      </div>

      <div className="card stack-md">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h3 className="card-title">Verification Output</h3>
        </div>
        {!result ? (
          <div className="small muted">
            Click &ldquo;Verify Claims &amp; Citations&rdquo; to inspect claim extraction, NLI
            support verdicts, citation accuracy, and faithfulness metrics.
          </div>
        ) : (
          <div className="stack-md">
            <div className="row-wrap">
              <span className={`badge ${result.overall_verified ? "green" : "amber"}`}>
                Overall Verified: {String(result.overall_verified)}
              </span>
              <span className="badge green">
                Faithfulness: {(result.faithfulness_score * 100).toFixed(1)}%
              </span>
              <span className="badge red">
                Hallucination: {(result.hallucination_rate * 100).toFixed(1)}%
              </span>
              <span className="badge indigo">
                Citation Precision: {(result.citation_precision * 100).toFixed(1)}%
              </span>
            </div>

            {result.claims.map((claim, i) => {
              const prov = result.provenance[i];
              return (
                <div key={claim.claim_id} className="doc-item">
                  <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                    <span
                      className={`badge ${
                        claim.label === "SUPPORTED"
                          ? "green"
                          : claim.label === "CONTRADICTED"
                          ? "red"
                          : "amber"
                      }`}
                    >
                      Claim #{claim.claim_id}: {claim.label}
                    </span>
                    <span className="small muted">
                      ent={claim.entailment_score.toFixed(2)} &bull; con=
                      {claim.contradiction_score.toFixed(2)}
                    </span>
                  </div>
                  <p style={{ fontSize: "0.86rem", marginTop: "0.3rem" }}>{claim.claim_text}</p>
                  {prov && (
                    <div className="small muted" style={{ marginTop: "0.2rem" }}>
                      cited={JSON.stringify(prov.cited_ids)} &bull; verified=
                      {JSON.stringify(prov.verified_citation_ids)} &bull; bad=
                      {JSON.stringify(prov.missing_citations)} &bull; suggested=
                      {JSON.stringify(prov.suggested_citations)}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
