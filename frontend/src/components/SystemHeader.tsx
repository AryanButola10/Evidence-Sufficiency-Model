"use client";

import { Activity, FlaskConical, ShieldCheck, SearchCheck, RefreshCw } from "lucide-react";
import type { HealthResponse } from "@/types/rag";

export type ActiveTab = "workbench" | "audit" | "experiments";

interface SystemHeaderProps {
  health: HealthResponse | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
}

export function SystemHeader({
  health,
  healthLoading,
  onRefreshHealth,
  activeTab,
  onTabChange,
}: SystemHeaderProps) {
  const isOnline = health?.status === "ok";

  return (
    <header className="top-header">
      <div className="brand-group">
        <div className="brand-logo" aria-hidden="true">
          <ShieldCheck size={20} />
        </div>
        <div>
          <div className="brand-title">Reliability-Oriented RAG Workbench</div>
          <div className="brand-subtitle">
            Evidence Sufficiency Modeling &bull; Adaptive Retrieval &bull; Claim-Level Verification
          </div>
        </div>
      </div>

      <nav className="nav-tabs" aria-label="Workspace sections">
        <button
          type="button"
          className={`nav-tab ${activeTab === "workbench" ? "active" : ""}`}
          onClick={() => onTabChange("workbench")}
        >
          <Activity size={15} />
          RAG Workbench
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "audit" ? "active" : ""}`}
          onClick={() => onTabChange("audit")}
        >
          <SearchCheck size={15} />
          Claim Audit
        </button>
        <button
          type="button"
          className={`nav-tab ${activeTab === "experiments" ? "active" : ""}`}
          onClick={() => onTabChange("experiments")}
        >
          <FlaskConical size={15} />
          Evaluation Roadmap
        </button>
      </nav>

      <div className="row-wrap">
        <div className="health-pill" title="FastAPI backend connectivity status">
          <span className={`status-dot ${isOnline ? "online" : "offline"}`} />
          {isOnline ? (
            <span>
              API <strong>v{health.version}</strong> &bull; {health.llm_provider}/{health.active_model}
            </span>
          ) : (
            <span className="muted">Backend Offline</span>
          )}
        </div>
        <button
          type="button"
          className="btn btn-sm"
          onClick={onRefreshHealth}
          disabled={healthLoading}
          title="Refresh backend status"
        >
          <RefreshCw size={13} className={healthLoading ? "spinner" : ""} />
          Sync
        </button>
      </div>
    </header>
  );
}
