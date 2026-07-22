import type {
  BatchAccepted,
  BatchJob,
  ExplainResponse,
  HeartInput,
  ModelsResponse,
  PredictResponse,
} from "./types";

// Same-origin by default: the reverse proxy serves the SPA and proxies /api, injecting the
// API key server-side so it never reaches the browser. VITE_API_KEY is an optional dev-only
// convenience for calling the API directly during local development.
const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "/api/v1";
const DEV_KEY = import.meta.env.VITE_API_KEY as string | undefined;

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

function withKey(headers: Record<string, string> = {}): Record<string, string> {
  return DEV_KEY ? { ...headers, "X-API-Key": DEV_KEY } : headers;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: withKey({
      ...(init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
      ...((init?.headers as Record<string, string>) ?? {}),
    }),
  });
  if (!response.ok) {
    throw new ApiError(response.status, await response.text());
  }
  return (await response.json()) as T;
}

export const api = {
  getModels: () => request<ModelsResponse>("/models"),

  predict: (input: HeartInput) =>
    request<PredictResponse>("/predict", { method: "POST", body: JSON.stringify(input) }),

  explain: (features: HeartInput, prediction: number, question?: string) =>
    request<ExplainResponse>("/explain", {
      method: "POST",
      body: JSON.stringify({ features, prediction, question: question || null }),
    }),

  submitBatch: (file: File, model?: string) => {
    const form = new FormData();
    form.append("file", file);
    const query = model ? `?model=${encodeURIComponent(model)}` : "";
    return request<BatchAccepted>(`/batch${query}`, { method: "POST", body: form });
  },

  getBatch: (jobId: string) => request<BatchJob>(`/batch/${jobId}`),
};
