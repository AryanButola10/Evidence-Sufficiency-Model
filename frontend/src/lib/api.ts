import type {
  ChunkListResponse,
  DeleteDocumentResponse,
  DocumentListResponse,
  DocumentUploadResponse,
  HealthResponse,
  QueryRequest,
  QueryResponse,
  VerificationResult,
  VerifyClaimsRequest,
} from "@/types/rag";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      cache: "no-store",
    });
  } catch {
    throw new ApiError(
      0,
      `Cannot reach FastAPI backend at ${API_BASE_URL}. Start it with: uvicorn api.main:app --reload`
    );
  }

  if (!response.ok) {
    let detail = `HTTP ${response.status} ${response.statusText}`;
    try {
      const errBody = await response.json();
      if (typeof errBody?.detail === "string") {
        detail = errBody.detail;
      } else if (Array.isArray(errBody?.detail)) {
        detail = errBody.detail.map((e: { msg?: string }) => e.msg || JSON.stringify(e)).join("; ");
      }
    } catch {
      // Keep status text fallback
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export function checkHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function listDocuments(): Promise<DocumentListResponse> {
  return requestJson<DocumentListResponse>("/api/documents");
}

export async function uploadDocument(file: File): Promise<DocumentUploadResponse> {
  const formData = new FormData();
  formData.append("file", file);
  return requestJson<DocumentUploadResponse>("/api/documents/upload", {
    method: "POST",
    body: formData,
  });
}

export function getDocumentChunks(documentId: string): Promise<ChunkListResponse> {
  return requestJson<ChunkListResponse>(`/api/documents/${encodeURIComponent(documentId)}/chunks`);
}

export function deleteDocument(documentId: string): Promise<DeleteDocumentResponse> {
  return requestJson<DeleteDocumentResponse>(`/api/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
}

export function runQuery(payload: QueryRequest): Promise<QueryResponse> {
  return requestJson<QueryResponse>("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function verifyClaims(payload: VerifyClaimsRequest): Promise<VerificationResult> {
  return requestJson<VerificationResult>("/api/verification/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}
