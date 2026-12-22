"use client";

import { useRef, useState } from "react";
import { Eye, FileText, Loader2, Trash2, UploadCloud, X } from "lucide-react";
import { deleteDocument, getDocumentChunks, uploadDocument } from "@/lib/api";
import type { ChunkListResponse, DocumentListItem } from "@/types/rag";

interface DocumentSidebarProps {
  documents: DocumentListItem[];
  loading: boolean;
  onRefreshDocuments: () => Promise<void>;
}

export function DocumentSidebar({
  documents,
  loading,
  onRefreshDocuments,
}: DocumentSidebarProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "success" | "error"; text: string } | null>(null);
  const [inspectedChunks, setInspectedChunks] = useState<ChunkListResponse | null>(null);
  const [loadingChunks, setLoadingChunks] = useState(false);

  async function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    setFeedback(null);

    try {
      let lastMessage = "";
      for (const file of Array.from(files)) {
        const res = await uploadDocument(file);
        lastMessage = res.message;
      }
      await onRefreshDocuments();
      setFeedback({
        kind: "success",
        text: files.length > 1 ? `Uploaded ${files.length} PDF files successfully.` : lastMessage,
      });
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to upload PDF.",
      });
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  }

  async function handleInspect(documentId: string) {
    setLoadingChunks(true);
    setFeedback(null);
    try {
      const data = await getDocumentChunks(documentId);
      setInspectedChunks(data);
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Could not load document chunks.",
      });
    } finally {
      setLoadingChunks(false);
    }
  }

  async function handleDelete(documentId: string, name: string) {
    setDeletingId(documentId);
    setFeedback(null);
    try {
      await deleteDocument(documentId);
      await onRefreshDocuments();
      setFeedback({ kind: "success", text: `Removed '${name}' and rebuilt retrieval index.` });
    } catch (err) {
      setFeedback({
        kind: "error",
        text: err instanceof Error ? err.message : "Failed to delete document.",
      });
    } finally {
      setDeletingId(null);
    }
  }

  const totalChunks = documents.reduce((acc, d) => acc + d.total_chunks, 0);

  return (
    <aside className="stack-md">
      <div className="card stack-md">
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h2 className="card-title">
            <UploadCloud size={17} />
            Document Corpus
          </h2>
          <span className="badge indigo">
            {documents.length} docs &bull; {totalChunks} chunks
          </span>
        </div>

        <div
          role="button"
          tabIndex={0}
          className={`upload-zone ${dragging ? "dragover" : ""}`}
          onClick={() => inputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") inputRef.current?.click();
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void handleFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".pdf,application/pdf"
            multiple
            style={{ display: "none" }}
            onChange={(e) => void handleFiles(e.target.files)}
          />
          {uploading ? (
            <div className="stack-sm" style={{ alignItems: "center" }}>
              <Loader2 size={22} className="spinner" />
              <span className="small">Extracting text &amp; chunking via PyMuPDF...</span>
            </div>
          ) : (
            <div className="stack-sm" style={{ alignItems: "center" }}>
              <UploadCloud size={22} />
              <div style={{ fontWeight: 600, fontSize: "0.86rem" }}>Upload Research PDFs</div>
              <div className="small muted">Drop PDF files here or click to browse</div>
            </div>
          )}
        </div>

        {feedback && (
          <div className={`alert ${feedback.kind === "success" ? "success" : "error"}`}>
            <span>{feedback.text}</span>
          </div>
        )}

        <div className="stack-sm">
          <div className="field-label">Indexed Documents</div>
          {loading ? (
            <div className="small muted">Loading corpus...</div>
          ) : documents.length === 0 ? (
            <div className="small muted" style={{ padding: "0.5rem 0" }}>
              No documents uploaded yet. Upload at least one PDF to run retrieval and RAG queries.
            </div>
          ) : (
            documents.map((doc) => (
              <div key={doc.document_id} className="doc-item">
                <div className="doc-item-top">
                  <div className="row-wrap" style={{ minWidth: 0, flex: 1 }}>
                    <FileText size={14} style={{ flexShrink: 0, color: "#a5b4fc" }} />
                    <span
                      style={{
                        fontSize: "0.83rem",
                        fontWeight: 600,
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                      title={doc.document_name}
                    >
                      {doc.document_name}
                    </span>
                  </div>
                  <div className="row-wrap" style={{ gap: "0.25rem" }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => void handleInspect(doc.document_id)}
                      disabled={loadingChunks}
                      title="Inspect extracted chunks"
                    >
                      <Eye size={12} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-danger-ghost"
                      onClick={() => void handleDelete(doc.document_id, doc.document_name)}
                      disabled={deletingId === doc.document_id}
                      title="Delete document"
                    >
                      {deletingId === doc.document_id ? (
                        <Loader2 size={13} className="spinner" />
                      ) : (
                        <Trash2 size={13} />
                      )}
                    </button>
                  </div>
                </div>
                <div className="small muted">
                  {doc.total_pages} pages &bull; {doc.total_chunks} chunks &bull; {doc.total_words} words
                </div>
              </div>
            ))
          )}
        </div>
      </div>

      {inspectedChunks && (
        <div className="modal-backdrop" onClick={() => setInspectedChunks(null)}>
          <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
            <div className="card-header" style={{ padding: "1rem 1.15rem", marginBottom: 0, borderBottom: "1px solid var(--border)" }}>
              <div>
                <div className="card-title">{inspectedChunks.document_name}</div>
                <div className="small muted">{inspectedChunks.total_chunks} extracted evidence chunks</div>
              </div>
              <button type="button" className="btn btn-sm" onClick={() => setInspectedChunks(null)}>
                <X size={14} /> Close
              </button>
            </div>
            <div className="modal-body">
              {inspectedChunks.chunks.map((chunk) => (
                <div key={chunk.chunk_id} className="doc-item">
                  <div className="row-wrap" style={{ justifyContent: "space-between" }}>
                    <span className="badge indigo">
                      Chunk #{chunk.chunk_index + 1}
                    </span>
                    <span className="small muted">
                      Page {chunk.page_number ?? "N/A"} &bull; {chunk.word_count} words
                    </span>
                  </div>
                  <p style={{ fontSize: "0.84rem", marginTop: "0.3rem", whiteSpace: "pre-wrap" }}>
                    {chunk.text}
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </aside>
  );
}
