export interface ModelInfo {
  id: string;
  metrics: Record<string, number>;
  production: boolean;
}

export interface ModelsResponse {
  default: string;
  models: ModelInfo[];
}

export interface HeartInput {
  age: number;
  sex: number;
  cp: number;
  trestbps: number;
  chol: number;
  fbs: number;
  restecg: number;
  thalach: number;
  exang: number;
  oldpeak: number;
  slope: number;
  ca: number;
  thal: number;
  model?: string;
}

export interface PredictResponse {
  prediction: number;
  probability: number;
  model: string;
  disclaimer: string;
}

export interface Citation {
  source: string;
  snippet: string;
}

export interface ExplainResponse {
  status: "ok" | "refused" | "unavailable" | string;
  explanation: string;
  citations: Citation[];
  disclaimer: string;
}

export interface BatchAccepted {
  id: string;
  status: string;
  disclaimer: string;
}

export interface BatchRowResult {
  row: number;
  prediction: number;
  probability: number;
}

export interface BatchJob {
  id: string;
  status: string;
  n_rows: number;
  created_at: string;
  results?: BatchRowResult[] | null;
  error?: string | null;
  disclaimer: string;
}
