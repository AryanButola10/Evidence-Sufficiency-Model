"use client";

import { AlertOctagon, Database, Layers } from "lucide-react";
import type { EvidenceEvaluation, PassageEvidenceScore, RetrievedPassage } from "@/types/rag";

interface RetrievedEvidencePanelProps {
  passages: RetrievedPassage[];
  evaluation: EvidenceEvaluation;
  highlightedCitationId?: number | null;
}

function tierBadge(tier: string) {
  if (tier === "high") return "green";
  if (tier === "medium") return "amber";
  return "red";
}

export function RetrievedEvidencePanel({
  passages,
  evaluation,
  highlightedCitationId,
}: RetrievedEvidencePanelProps) {
  const scoreMap = new Map<string, PassageEvidenceScore>();
  for (const ps of evaluation.passage_scores) {
    scoreMap.set(ps.chunk_id, ps);
  }

  return (
    <section className="card stack-md">
      <div className="card-header" style={{ marginBottom: 0 }}>
        <h3 className="card-title">
          <Database size={17} />
          Retrieved Evidence Pool ({passages.length})
        </h3>
        <span className="badge indigo">
          <Layers size={12} /> Cumulative Multi-Hop Pool
        </span>
      </div>

      {evaluation.conflicts.length > 0 && (
        <div className="alert error" style={{ flexDirection: "column", gap: "0.4rem" }}>
          <div className="row-wrap" style={{ fontWeight: 650 }}>
            <AlertOctagon size={15} />
            Detected Contradictions Across Passages ({evaluation.conflicts.length})
          </div>
          {evaluation.conflicts.map((conflict, idx) => (
            <div key={idx} className="small">
              <strong>
                {conflict.document_a} vs {conflict.document_b}
              </strong>{" "}
              (contradiction={conflict.contradiction_score.toFixed(3)}): &ldquo;
              {conflict.snippet_a}&rdquo; vs &ldquo;{conflict.snippet_b}&rdquo;
            </div>
          ))}
        </div>
      )}

      {passages.length === 0 ? (
        <div className="small muted">No passages retrieved for this query.</div>
      ) : (
        <div className="stack-sm">
          {passages.map((p, idx) => {
            const citId = idx + 1;
            const ev = scoreMap.get(p.chunk.chunk_id);
            const isHighlighted = highlightedCitationId === citId;
            return (
              <div
                key={p.chunk.chunk_id}
                id={`passage-ref-${citId}`}
                className="doc-item"
                style={
                  isHighlighted
                    ? {
                        borderColor: "#6366f1",
                        boxShadow: "0 0 0 2px rgba(99, 102, 241, 0.35)",
                      }
                    : undefined
                }
              >
                <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                  <div className="row-wrap">
                    <span className="cit-chip">[{citId}]</span>
                    <strong style={{ fontSize: "0.85rem" }}>{p.chunk.document_name}</strong>
                    <span className="small muted">
                      p.{p.chunk.page_number ?? "N/A"}
                    </span>
                  </div>
                  <div className="row-wrap">
                    {ev && (
                      <span className={`badge ${tierBadge(ev.reliability_tier)}`}>
                        trust: {ev.reliability_tier} ({ev.scores.source_reliability.toFixed(2)})
                      </span>
                    )}
                    <span className="badge neutral">score: {p.score.toFixed(3)}</span>
                  </div>
                </div>

                <p style={{ fontSize: "0.84rem", marginTop: "0.35rem", lineHeight: 1.55 }}>
                  {p.chunk.text}
                </p>

                {ev && (
                  <div className="row-wrap small muted" style={{ marginTop: "0.3rem" }}>
                    <span>rel={ev.scores.relevance.toFixed(2)}</span>
                    <span>&bull; ent={ev.scores.entailment.toFixed(2)}</span>
                    <span>&bull; con={ev.scores.contradiction.toFixed(2)}</span>
                    <span>&bull; cov={ev.scores.coverage.toFixed(2)}</span>
                    {ev.matched_aspects.length > 0 && (
                      <span>&bull; aspects=[{ev.matched_aspects.join(", ")}]</span>
                    )}
                  </div>
                )}

                <div className="row-wrap small muted" style={{ marginTop: "0.15rem" }}>
                  <span>Stage: {p.method}</span>
                  {p.stage_scores.bm25 !== null && (
                    <span>&bull; BM25={p.stage_scores.bm25.toFixed(2)}</span>
                  )}
                  {p.stage_scores.semantic !== null && (
                    <span>&bull; Sem={p.stage_scores.semantic.toFixed(2)}</span>
                  )}
                  {p.stage_scores.rerank !== null && (
                    <span>&bull; Rerank={p.stage_scores.rerank.toFixed(2)}</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
