"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, BookOpen } from "lucide-react";
import { AnswerAndVerificationPanel } from "@/components/AnswerAndVerificationPanel";
import { ClaimAuditTab } from "@/components/ClaimAuditTab";
import { DocumentSidebar } from "@/components/DocumentSidebar";
import { ExperimentsPreviewTab } from "@/components/ExperimentsPreviewTab";
import { QueryWorkspace } from "@/components/QueryWorkspace";
import { RetrievedEvidencePanel } from "@/components/RetrievedEvidencePanel";
import { SufficiencyDashboard } from "@/components/SufficiencyDashboard";
import { SystemHeader, type ActiveTab } from "@/components/SystemHeader";
import { ApiError, checkHealth, listDocuments, runQuery } from "@/lib/api";
import type { DocumentListItem, HealthResponse, QueryRequest, QueryResponse } from "@/types/rag";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("workbench");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);

  const [documents, setDocuments] = useState<DocumentListItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);

  const [query, setQuery] = useState(
    "What nationality was the director of Inception?"
  );
  const [config, setConfig] = useState<Omit<QueryRequest, "query">>({
    top_k: 5,
    candidate_k: 15,
    max_iterations: 3,
    mode: "hybrid",
    use_reranker: true,
    strategy: "gated",
    disabled_signals: [],
    use_eval_model: false,
    verify_claims: true,
  });

  const [queryLoading, setQueryLoading] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [result, setResult] = useState<QueryResponse | null>(null);
  const [highlightedCitationId, setHighlightedCitationId] = useState<number | null>(null);

  function handleSelectCitation(citId: number) {
    setHighlightedCitationId(citId);
    const el = document.getElementById(`passage-ref-${citId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    try {
      const data = await checkHealth();
      setHealth(data);
    } catch {
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  }, []);

  const refreshDocuments = useCallback(async () => {
    setDocsLoading(true);
    try {
      const data = await listDocuments();
      setDocuments(data.documents);
    } catch {
      setDocuments([]);
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshDocuments();
  }, [refreshHealth, refreshDocuments]);

  async function handleRunQuery() {
    setQueryLoading(true);
    setQueryError(null);
    try {
      const payload: QueryRequest = {
        query,
        ...config,
        disabled_signals:
          config.disabled_signals && config.disabled_signals.length > 0
            ? config.disabled_signals
            : null,
      };
      const res = await runQuery(payload);
      setResult(res);
      setHighlightedCitationId(null);
    } catch (err) {
      if (err instanceof ApiError && err.status === 400) {
        void refreshDocuments();
      }
      setQueryError(err instanceof Error ? err.message : "Query execution failed.");
    } finally {
      setQueryLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <SystemHeader
        health={health}
        healthLoading={healthLoading}
        onRefreshHealth={() => void refreshHealth()}
        activeTab={activeTab}
        onTabChange={setActiveTab}
      />

      <main className="main-container">
        <div className="workbench-grid">
          <DocumentSidebar
            documents={documents}
            loading={docsLoading}
            onRefreshDocuments={refreshDocuments}
          />

          <div className="stack-lg">
            {activeTab === "workbench" && (
              <>
                <QueryWorkspace
                  query={query}
                  onQueryChange={setQuery}
                  config={config}
                  onConfigChange={setConfig}
                  onSubmit={() => void handleRunQuery()}
                  loading={queryLoading}
                  hasDocuments={documents.length > 0}
                />

                {queryError && (
                  <div className="alert error">
                    <AlertTriangle size={16} />
                    <span>{queryError}</span>
                  </div>
                )}

                {!result && !queryLoading && !queryError && (
                  <div className="card stack-sm" style={{ textAlign: "center", padding: "2.25rem 1.5rem" }}>
                    <div style={{ display: "flex", justifyContent: "center", color: "#a5b4fc" }}>
                      <BookOpen size={28} />
                    </div>
                    <h3 style={{ fontSize: "1rem", fontWeight: 650 }}>
                      Upload PDFs &amp; Run an Evidence-Checked Query
                    </h3>
                    <p className="small muted" style={{ maxWidth: 620, margin: "0 auto" }}>
                      The backend runs Hybrid Retrieval (BM25 + BGE-M3 + Reranker), evaluates
                      Relevance, Entailment, Contradiction, Reliability, and Coverage, decides
                      between <strong>ANSWER</strong>, <strong>RETRIEVE_MORE</strong>, and{" "}
                      <strong>ABSTAIN</strong>, and verifies every generated claim via NLI.
                    </p>
                  </div>
                )}

                {result && (
                  <div className="stack-lg">
                    <SufficiencyDashboard
                      finalDecision={result.final_decision}
                      stopReason={result.stop_reason}
                      iterationsExecuted={result.iterations_executed}
                      esm={result.final_esm}
                      evaluation={result.final_evaluation}
                      trace={result.decision_trace}
                    />

                    <div className="results-split">
                      <AnswerAndVerificationPanel
                        answer={result.answer}
                        verification={result.verification}
                        onSelectCitation={handleSelectCitation}
                      />
                      <RetrievedEvidencePanel
                        passages={result.selected_passages}
                        evaluation={result.final_evaluation}
                        highlightedCitationId={highlightedCitationId}
                      />
                    </div>
                  </div>
                )}
              </>
            )}

            {activeTab === "audit" && <ClaimAuditTab hasDocuments={documents.length > 0} />}

            {activeTab === "experiments" && <ExperimentsPreviewTab />}
          </div>
        </div>
      </main>
    </div>
  );
}
