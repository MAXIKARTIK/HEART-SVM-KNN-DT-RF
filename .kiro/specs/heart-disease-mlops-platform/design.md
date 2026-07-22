# Design Document

## Overview

The Heart Disease MLOps Platform turns the completed, already-verified classification notebook (`heart-disease-prediction.ipynb` operating on `heart.csv`) into a deployed, full-stack, educational MLOps platform. The design goal is to preserve the notebook's verified machine-learning behaviour exactly (Constraints C1–C9) while wrapping it in a production-shaped system: reproducible training with experiment tracking, a FastAPI inference service that reproduces the notebook's preprocessing with **no train/serve skew**, asynchronous batch scoring, scheduled retraining with hot-swap, a guardrailed RAG explanation feature, a React frontend, automated tests, and CI/CD.

**Local-and-online dual deployment (12-factor).** The single most important architectural principle is that *the same source code* runs two ways with **only environment-variable changes** (Requirement 1.6, 1.7; C7). Locally, everything runs as a Docker Compose stack with self-hosted Postgres, Redis, MLflow, and an embedded ChromaDB. Online, the identical images run on a single AWS free-window `t3.small` VM behind Caddy, wired to perpetual-free managed services (Neon Postgres+pgvector, Upstash Redis, DagsHub MLflow, NVIDIA NIM), with the SPA served by Cloudflare Pages. No source code changes are required to move between the two — configuration flows entirely through environment variables read at startup (twelve-factor config).

**Educational framing — not a medical device.** This is a portfolio/interview-grade project and explicitly **not a certified medical device** (Requirement 17, 25.3). Every prediction, batch result, and explanation response carries a fixed **Disclaimer** ("educational, not medical advice"), the Web UI shows it on every surface that renders a prediction or explanation, and the Explain feature is strictly educational: it must refuse to provide diagnosis, treatment, or personalized medical advice and always attaches the Disclaimer — including on refusal and "unavailable" responses (Requirement 16).

**Models.** The platform trains four classifiers (Decision Tree, Random Forest, KNN, SVM) with the verified grids and best-params from C5. Random Forest is the **default served model** for balanced performance; all four are selectable per request. SVM is exposed for the recall-first story (recall-1 ≈ 0.97, trading precision for more false positives), and the UI/README state that tradeoff explicitly (C6, Requirement 19.7).

Target remote repository: `https://github.com/MAXIKARTIK/HEART-SVM-KNN-DT-RF` (Requirement 23.3).

---

## Architecture

The system is a set of stateless application containers (API, Celery worker, Celery Beat) sharing backing services (Postgres, Redis, MLflow, a vector store, and an LLM/embeddings provider), fronted by a reverse proxy that serves the SPA and proxies `/api`. The application code is identical across environments; only the wiring (env vars) differs.

### (A) Local full stack — Docker Compose

```mermaid
flowchart TB
    User["User (browser)"] -->|HTTP| Proxy["Caddy / Nginx<br/>serves SPA static<br/>proxies /api → API<br/>injects X-API-Key<br/>rate-limits SPA path"]
    Proxy -->|static| SPA["React 19 SPA<br/>(Vite build)"]
    Proxy -->|/api/v1/*| API["FastAPI (Prediction_API)<br/>uvicorn"]

    subgraph Backend["Backend containers (shared image)"]
        API
        Worker["Celery Worker<br/>(Batch_Service)"]
        Beat["Celery Beat<br/>(Retraining_Scheduler)"]
    end

    API -->|predict| INF["Inference_Service<br/>4 sklearn Serving_Pipelines<br/>TTL cache 60s"]
    API -->|persist / read logs| PG[("PostgreSQL<br/>predictions, batch_jobs, api_keys")]
    API -->|rate limit + cache + broker| REDIS[("Redis")]
    API -->|/explain| LG["LangGraph Explain_Service<br/>retrieve → generate → guardrail"]
    LG -->|vector similarity| CHROMA[("ChromaDB<br/>(embedded/local)")]
    LG -->|LLM + embeddings| NIM["NVIDIA NIM"]

    Worker -->|consume jobs| REDIS
    Beat -->|schedule tick| REDIS
    Worker -->|score rows| INF
    Worker -->|write results| PG

    Train["train.py / retrain task"] -->|log params, metrics, plots, register versions| MLF["MLflow_Registry<br/>(local server)"]
    Beat -->|trigger retrain| Train
    INF -->|load Production model| MLF
    CSV["heart.csv"] -->|load + validate| Train
```

Prose: The browser talks only to the reverse proxy. Caddy serves the compiled SPA and proxies `/api/v1/*` to FastAPI, injecting the `X-API-Key` header server-side so the key never reaches the browser (Requirement 11.4). FastAPI performs single predictions synchronously via the `Inference_Service`, which holds the four serialized scikit-learn `Serving_Pipeline` objects loaded from MLflow and cached with a 60s TTL. Redis is a triple-duty service: Celery broker/result backend, rate-limit counters, and the explanation/model-metadata cache. Postgres stores prediction logs, batch-job metadata, and hashed API keys. Celery Worker consumes batch jobs and Celery Beat fires the scheduled retraining task; both pull work from Redis. Training (`train.py` and the retrain task) logs to a local MLflow server and registers/promotes model versions, which the `Inference_Service` picks up on its next TTL refresh.

### (B) Online free topology — VM + managed services

```mermaid
flowchart TB
    User["User (browser)"] -->|HTTPS| CFP["Cloudflare Pages<br/>React SPA (static)"]
    CFP -->|HTTPS /api/v1/*| Caddy["Caddy on AWS t3.small VM<br/>auto-HTTPS (Let's Encrypt)<br/>injects X-API-Key + rate-limits"]

    subgraph VM["AWS t3.small free-window VM (Docker Compose: online profile)"]
        Caddy --> API["FastAPI (Prediction_API)"]
        Worker["Celery Worker"]
        Beat["Celery Beat"]
        Chroma[("ChromaDB<br/>(embedded on VM)")]
        API --> Chroma
    end

    API -->|DATABASE_URL| NEON[("Neon<br/>Postgres + pgvector")]
    API -->|REDIS_URL| UPSTASH[("Upstash Redis")]
    Worker --> UPSTASH
    Beat --> UPSTASH
    API -->|MLFLOW_TRACKING_URI| DAGS["DagsHub MLflow"]
    Beat --> DAGS
    API -->|NIM_API_KEY| NIM["NVIDIA NIM<br/>(LLM + embeddings)"]

    Cost["Cost_Controls:<br/>AWS $0 budget alert<br/>+ end-of-window shutdown reminder"] -.-> VM
```

Prose: The public SPA is hosted on Cloudflare Pages and calls the AWS-hosted API over HTTPS. Caddy on the VM provisions and renews TLS certificates automatically (Requirement 20.4), injects the API key for the SPA path, and enforces per-IP rate limiting. The same backend images from the local stack run on the VM via `docker-compose.online.yml`, but Postgres, Redis, and MLflow are replaced by managed services purely through env vars (`DATABASE_URL` → Neon, `REDIS_URL` → Upstash, `MLFLOW_TRACKING_URI` + DagsHub credentials). **The vector store differs by environment:** ChromaDB runs embedded on the VM for online runs just as it does locally, while **Neon pgvector is the managed online knowledge-base option** available per Requirement 15.1 (`KB_BACKEND` selects between them). NVIDIA NIM provides both the LLM and embeddings in both environments. `Cost_Controls` (a $0 AWS budget alert plus an end-of-free-window shutdown reminder) guard against charges (Requirement 24.5).

### (C) Explain-My-Result sequence (guardrailed RAG)

```mermaid
sequenceDiagram
    participant C as Client (SPA/API)
    participant API as FastAPI /explain
    participant Cache as Redis cache
    participant G as LangGraph workflow
    participant KB as ChromaDB / pgvector
    participant LLM as NVIDIA NIM

    C->>API: POST /api/v1/explain {features, prediction, question?}
    API->>API: Auth (X-API-Key) + validate body
    alt NIM_API_KEY unset
        API-->>C: {status:"unavailable", explanation:"...", citations:[], disclaimer}
    else key present
        API->>Cache: get(cache_key(features,prediction,question))
        alt cache hit
            Cache-->>API: cached ExplainResponse
            API-->>C: cached response (+ disclaimer)
        else cache miss
            API->>G: run(features, prediction, question)
            G->>G: guardrail screen (question)
            alt asks for diagnosis/treatment/advice
                G-->>API: refusal (educational + disclaimer)
            else allowed
                G->>KB: retrieve top-k passages (vector similarity)
                KB-->>G: passages + source metadata
                G->>LLM: prompt(features + prediction + retrieved context + guardrail rules)
                LLM-->>G: grounded educational text
                G->>G: guardrail node (strip advice, attach disclaimer)
                G-->>API: {explanation, citations, disclaimer}
            end
            API->>Cache: set(cache_key, response, TTL)
            API-->>C: ExplainResponse (+ disclaimer)
        end
    end
```

Prose: `/explain` first authenticates and validates. If `NIM_API_KEY` is unset it degrades gracefully, returning an `"unavailable"` response (still carrying the Disclaimer) so the rest of the platform keeps working (Requirement 16.5). Otherwise it checks the Redis cache. On a miss, the LangGraph workflow runs three nodes: (1) a **guardrail screen** of any free-text `question` that refuses diagnosis/treatment/personalized-advice requests, (2) **retrieve** relevant passages from the vector store by similarity with source metadata for citation, and (3) **generate** an explanation grounded in the retrieved passages, followed by a final guardrail node that enforces educational-only output and attaches the Disclaimer. The result is cached in Redis (Requirement 12.4–12.5).

---

## Repository Structure

```text
HEART-SVM-KNN-DT-RF/
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI app factory, router mounting, lifespan (seed API key, warm cache)
│   │   ├── core/
│   │   │   ├── config.py               # Pydantic Settings (12-factor env loading)
│   │   │   ├── security.py             # X-API-Key dependency, key hashing, CORS
│   │   │   ├── limiter.py              # Redis fixed-window rate limiter
│   │   │   ├── logging.py              # structured JSON logging setup
│   │   │   └── metrics.py              # prometheus-client registry + middleware
│   │   ├── db/
│   │   │   ├── session.py              # SQLAlchemy engine/session (Postgres or SQLite)
│   │   │   └── models.py               # ORM: Prediction, BatchJob, ApiKey + portable JSON type
│   │   ├── schemas/
│   │   │   ├── heart.py                # HeartInput (Pydantic v2, C2 ranges) + example
│   │   │   └── responses.py            # PredictResponse, ModelsResponse, BatchJob, ExplainResponse
│   │   ├── ml/
│   │   │   ├── config.py               # feature lists, grids, best params, 18-col order (C1–C6)
│   │   │   ├── preprocessing.py        # BoxCoxTransformer, OldpeakOffset, Feature_Encoder, build_pipeline
│   │   │   ├── inference.py            # Inference_Service (MLflow load + TTL cache)
│   │   │   └── train.py                # Training_Pipeline (load/validate/split/tune/eval/log/register)
│   │   ├── rag/
│   │   │   ├── ingest.py               # kb/*.md → chunk → NIM embeddings → Chroma/pgvector
│   │   │   ├── retriever.py            # RAG_Service (vector similarity + citations)
│   │   │   └── explain.py              # LangGraph Explain_Service (retrieve→generate→guardrail)
│   │   ├── api/
│   │   │   ├── deps.py                 # shared dependencies (auth, rate limit, db, inference)
│   │   │   └── v1/
│   │   │       ├── router.py           # aggregates routers under /api/v1
│   │   │       ├── health.py           # GET /health
│   │   │       ├── models.py           # GET /models
│   │   │       ├── predict.py          # POST /predict
│   │   │       ├── batch.py            # POST /batch, GET /batch/{id}
│   │   │       ├── explain.py          # POST /explain
│   │   │       ├── predictions.py      # GET /predictions
│   │   │       └── metrics.py          # GET /metrics
│   │   └── tasks/
│   │       ├── celery_app.py           # Celery app (Redis broker/backend) + Beat schedule
│   │       ├── batch.py                # batch scoring task
│   │       └── retrain.py              # scheduled retraining task
│   ├── artifacts/
│   │   └── schema.json                 # serving schema (18-col order + Box-Cox lambdas + model metadata)
│   ├── alembic/
│   │   ├── env.py
│   │   └── versions/                   # migrations for predictions, batch_jobs, api_keys
│   ├── tests/
│   │   ├── conftest.py                 # SQLite fixtures, Celery eager mode, mocked NIM
│   │   ├── test_preprocessing_props.py # Hypothesis property tests (P1–P8, P10)
│   │   ├── test_inference.py
│   │   ├── test_api_endpoints.py
│   │   ├── test_tasks.py
│   │   └── test_explain.py             # guardrail refusal + disclaimer (P9)
│   ├── Dockerfile                      # shared by api / worker / beat
│   └── pyproject.toml                  # uv-managed deps, ruff config, pinned scikit-learn
├── frontend/
│   ├── src/
│   │   ├── api/                        # typed API client (TanStack Query hooks)
│   │   ├── components/                 # PredictionForm, ResultCard, ExplainPanel, DisclaimerBanner, ModelSelector
│   │   ├── routes/                     # Predict, Batch, ModelComparison (TanStack Router)
│   │   ├── App.tsx
│   │   └── main.tsx
│   ├── Dockerfile                      # multi-stage: vite build → Caddy static server
│   ├── Caddyfile                       # static + /api proxy + key injection (frontend container)
│   ├── nginx.conf                      # optional Nginx alternative
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── tailwind.config.ts
│   └── package.json
├── deploy/
│   ├── docker-compose.yml              # LOCAL: postgres, redis, mlflow, chromadb, api, worker, beat, proxy, frontend
│   ├── docker-compose.online.yml       # ONLINE profile: api, worker, beat, chromadb + Caddy → managed services
│   ├── Caddyfile                       # VM reverse proxy (auto-HTTPS)
│   └── aws-notes.md                    # VM setup, budget alerts, shutdown reminder, cost controls
├── kb/
│   ├── clinical-feature-glossary.md    # authored educational feature glossary
│   └── cardiovascular-risk-factors.md  # general, non-personalized risk-factor education
├── .github/workflows/ci.yml            # Ruff + Pytest on push/PR
├── data/heart.csv
├── notebooks/heart-disease-prediction.ipynb
├── .env.example                        # every required env var by name
├── README.md
├── LICENSE
└── .gitignore
```

---

## Components and Interfaces

### ML preprocessing (`app/ml/preprocessing.py`) — Requirements 2, 5

The whole point is train/serve parity: **the serialized artifact is the full `Pipeline` (preprocessing + classifier), not the notebook's `best_svm.pkl`** (which lacks one-hot encoding and Box-Cox and is therefore insufficient — Requirement 5.5).

- **`BoxCoxTransformer(BaseEstimator, TransformerMixin)`** — custom transformer replicating the notebook's `scipy.stats.boxcox` usage. In `fit(X, y=None)` it learns one lambda per continuous feature (`age, trestbps, chol, thalach, oldpeak`) **from training data only** and stores them in `self.lambdas_` (a dict). In `transform(X)` it applies `scipy.special.boxcox(col, lmbda=self.lambdas_[col])` using the frozen lambdas. Because it is a fitted estimator inside the `Pipeline`, the lambdas are persisted on serialization (Requirement 2.6–2.8). Mirrors the notebook lines `X_train[col], lambdas[col] = boxcox(X_train[col])` / `X_test[col] = boxcox(X_test[col], lmbda=lambdas[col])`.
- **`OldpeakOffset(BaseEstimator, TransformerMixin)`** — stateless step adding `+0.001` to `oldpeak` before Box-Cox so the strictly-positive requirement of Box-Cox holds (Requirement 2.5; C3.4). Ordered before `BoxCoxTransformer`.
- **`Feature_Encoder`** — a `ColumnTransformer` wrapping `OneHotEncoder(categories=[[0,1,2,3]], ...)` with **explicit categories** for `cp{0,1,2,3}`, `restecg{0,1,2}`, `thal{0,1,2,3}` and `drop='first'`, applied **only** to `cp, restecg, thal`; all other columns pass through unchanged (`remainder='passthrough'`). Explicit categories are what make single-row inference match training (a `pd.get_dummies` call on one row would not — C3.1, Requirement 2.1–2.3). A final reordering step emits the **exact 18-column order** (Requirement 2.4; C3.2): `age, sex, trestbps, chol, fbs, thalach, exang, oldpeak, slope, ca, cp_1, cp_2, cp_3, restecg_1, restecg_2, thal_1, thal_2, thal_3`.
- **`build_pipeline(model_name)`** — composes `OldpeakOffset → BoxCoxTransformer → Feature_Encoder → [StandardScaler only for knn/svm] → classifier` into a single sklearn `Pipeline`. `StandardScaler` is present **only** for `knn` and `svm` (Requirement 2.9, 5.2; C3.6). This composed pipeline is what gets serialized and registered, guaranteeing no train/serve skew (Requirement 5.1, 5.3, 5.4).

### Training (`app/ml/train.py`) — Requirements 3, 4

`Training_Pipeline` steps: (1) **load + validate** `heart.csv` — assert 303 rows, 14 columns, 0 nulls (Requirement 3.1; C1); (2) **split** with `train_test_split(test_size=0.2, random_state=0, stratify=y)` → 242 train / 61 test (Requirement 3.2; C3.3); (3) **tune** each model via a shared helper `tune(estimator, grid)` using `StratifiedKFold(n_splits=3, shuffle=True, random_state=0)` inside `GridSearchCV(scoring='recall', n_jobs=-1)` returning `best_estimator_` + `best_params_` (Requirement 3.3, 3.8; C4); (4) run the **four grids** (C5) for Decision Tree, Random Forest, KNN, SVM; (5) **evaluate** test accuracy + per-class precision/recall/F1 (Requirement 3.9); (6) **generate plots** — confusion matrix, ROC curve, recall comparison across the four models (Requirement 4.2); (7) **log** params/metrics/plots to MLflow, **register** each model as a version, and **mark Random Forest as Production** (Requirement 4.1, 4.3–4.5); (8) **sanity-check** each reproduced accuracy and class-1 recall against C5 within ±0.03, surfacing a failure signal on deviation (Requirement 3.10); scikit-learn is pinned in `pyproject.toml` to keep results within tolerance (Requirement 3.11). Also writes `artifacts/schema.json` (18-col order + fitted Box-Cox lambdas + model metadata) for documentation/validation.

### Inference_Service (`app/ml/inference.py`) — Requirements 4.6, 6, 14.6

Loads the **Production** pipeline (and each named model's pipeline) from the MLflow registry, caching them with a TTL of `MODEL_CACHE_TTL_SECONDS` (default 60s). `predict(features: dict, model: str) -> (label:int, prob_class1:float)` runs the selected `Serving_Pipeline` on the raw single row and returns the class label and `predict_proba(...)[:,1]` value (the probability of class 1 — disease present). When the registry's Production version changes, the next access after TTL expiry reloads the new version without a restart (Requirement 14.3, 14.6). Supported identifiers: `decision_tree, random_forest, knn, svm`; omitted model → `random_forest` (Requirement 6.1–6.4).

### Prediction_API (`app/api/v1/*`) — Requirements 7, 8, 9, 18

FastAPI app with all routers under the `/api/v1` prefix (Requirement 7.1). Routers: `health`, `models`, `predict`, `batch`, `explain`, `predictions`, `metrics`. `health` and `models` are public; write/predict endpoints require the API key (Requirement 7.4, 11.1). Pydantic v2 `HeartInput` validates the 13 raw fields against C2 ranges, exposes an optional `model` enum, and ships an example payload (Requirement 8). Auth and rate limiting are dependency-injected. Per-prediction latency is measured in milliseconds (Requirement 9.4), and each prediction/batch/explain response carries the Disclaimer.

### Persistence_Layer (`app/db/*`) — Requirements 10, 11.5–11.7, 13.3

SQLAlchemy models for `predictions`, `batch_jobs`, and `api_keys` (C9). Portability is achieved with a **`PortableJSON`** type decorator that maps to `JSONB` on PostgreSQL and to `TEXT`/`JSON` on SQLite, so tests run on SQLite while runtime uses Postgres (Requirement 10.3, 22.3). Schema changes are managed by Alembic migrations (Requirement 10.4). `GET /predictions` returns entries newest-first by `created_at`, with an optional `limit` (default 50, clamped to a maximum of 200) and requires a valid key (Requirement 10.5–10.9).

### Security_Layer (`app/core/security.py`) — Requirement 11

An `X-API-Key` FastAPI dependency validates the presented key against **hashed** keys in `api_keys` (never stores plaintext). On startup the app seeds one key by hashing the `API_KEY` env var into the table if absent; the schema supports multiple keys for future rotation (Requirement 11.5–11.7). Missing/invalid key → 401. CORS is restricted to `CORS_ORIGIN` (the frontend origin) (Requirement 11.3). For the SPA path, the reverse proxy injects the key server-side so it is never exposed to the browser (Requirement 11.4).

### Rate_Limiter (`app/core/limiter.py`) — Requirement 12.1–12.3, 12.6–12.8

Redis fixed-window counters keyed per API key and per client IP. Defaults: **60 requests/min per key** (`RATE_LIMIT_PER_KEY_PER_MIN`) and **30 requests/min per IP** on the SPA proxy path (`RATE_LIMIT_PER_IP_PER_MIN`). Exceeding either limit returns **HTTP 429** until the one-minute window resets.

### Cache (`app/core/` + Redis) — Requirement 12.4–12.5

Redis stores model-metadata and explanation results; a valid cached entry is returned instead of recomputing.

### Batch_Service (Celery — `app/tasks/batch.py`, `app/api/v1/batch.py`) — Requirement 13

`POST /batch` accepts a CSV upload. The API validates **size** (`> BATCH_MAX_UPLOAD_BYTES`, default 5 MB / 5,242,880 → **413**, no job enqueued) and **row count** (`> BATCH_MAX_ROWS`, default 10,000 → **422**, no job enqueued) (Requirement 13.7, 13.8). Valid uploads are stored, a `batch_jobs` row is created, and a Celery task is enqueued via Redis broker/result backend (Requirement 13.1, 13.2). The worker scores rows via `Inference_Service`, writes results (referenced by `result_ref`), and updates status. Malformed CSV or rows failing validation mark the job `failed` with an error description (Requirement 13.6). `GET /batch/{id}` reports `pending`/`running` while processing and returns status + results when complete (Requirement 13.4, 13.5).

### Retraining_Scheduler (Celery Beat — `app/tasks/retrain.py`) — Requirement 14

Celery Beat fires the retraining task on `RETRAIN_CRON` (default weekly **Sun 03:00 UTC**). The task runs the `Training_Pipeline`, registers the new versions, and promotes Production; the `Inference_Service` picks up the new Production version within one TTL window without a restart (Requirement 14.1–14.3, 14.5). If a run fails, the currently served Production model is left unchanged (Requirement 14.4).

### RAG + Explain (`app/rag/*`) — Requirements 15, 16

- **Ingestion (`ingest.py`)** reads the authored educational Markdown in `kb/` (a clinical-feature glossary + general non-personalized cardiovascular risk-factor education), chunks it, embeds via NVIDIA NIM, and stores vectors with **source metadata for citation** into ChromaDB (local/VM) or Neon pgvector (online option), selected by `KB_BACKEND`. Ingestion is **repo-only** — it never scrapes external websites (Requirement 15.5, 15.6).
- **`RAG_Service` (`retriever.py`)** retrieves the top-k most similar passages and returns them with citations (Requirement 15.2–15.4).
- **`Explain_Service` (`explain.py`)** orchestrates a LangGraph workflow with LangChain + NVIDIA NIM: nodes **retrieve → generate → guardrail**. `/explain` accepts `features`, a `prediction`, and an optional `question`. When a `question` is present it is screened through the guardrail *before* generation; requests for diagnosis/treatment/personalized advice are refused with an educational response + Disclaimer (Requirement 16.3, 16.7). When omitted, it explains the prediction's contributing factors (Requirement 16.8). Generation is grounded in retrieved passages rather than free generation (Requirement 16.4). The Disclaimer is attached to **every** response including refusals and the unavailable case; when `NIM_API_KEY` is unset the service degrades gracefully to an `"unavailable"` response (Requirement 16.1, 16.5, 16.6). Results are cached in Redis.

### Observability_Layer (`app/core/metrics.py`, `app/core/logging.py`) — Requirement 18

`prometheus-client` exposes request counts, request-latency histograms, and prediction counts at `GET /api/v1/metrics` in Prometheus exposition format (Requirement 18.1, 18.2). Structured JSON logs are emitted for prediction, batch, and explanation requests (Requirement 18.3).

### Web_UI (`frontend/`) — Requirements 17.2, 19

React 19 + TypeScript + Vite + TanStack Query + TanStack Router + Tailwind v4 + shadcn/ui (Requirement 19.1). Components:
- **PredictionForm** — 13 raw fields with client-side validation matching C2 ranges (Requirement 19.2).
- **ModelSelector** — lists the four models with their metrics from `/models`, defaulting to Random Forest (Requirement 19.3).
- **ResultCard** — shows label + a P(disease) gauge for class-1 probability + the Disclaimer (Requirement 19.4).
- **ExplainPanel** — requests an explanation and renders grounded text, citations, and the Disclaimer (Requirement 19.6).
- **Batch page** — CSV upload control, polls job status, renders a results table (Requirement 19.5).
- **Model comparison page** — side-by-side metrics for the four models.
- **DisclaimerBanner** — persistent, shown on every surface with a prediction/explanation (Requirement 17.2), plus an **SVM tradeoff note** stating SVM trades precision (more false positives) for higher recall on the disease class (Requirement 19.7).

### Deployment (`backend/Dockerfile`, `frontend/Dockerfile`, `deploy/*`) — Requirements 20, 21, 24

One backend Dockerfile is shared by the `api`, `worker`, and `beat` services (differing only by command). The frontend Dockerfile is multi-stage: Vite build → Caddy serving static assets, proxying `/api`, and injecting the API key. `deploy/docker-compose.yml` runs the **local** stack (postgres, redis, mlflow, chromadb, api, worker, beat, proxy, frontend) so `docker compose up` starts everything (Requirement 21.1). `deploy/docker-compose.online.yml` runs the **online** profile (api, worker, beat, embedded chromadb) wired to managed services via env vars, with Caddy providing auto-HTTPS (Requirement 20, 24.1–24.2). `deploy/aws-notes.md` documents the VM bring-up, the $0 budget alert, and the end-of-free-window shutdown reminder (Requirement 24.5).

---

## Data Models

### SQLAlchemy tables (C9; Requirements 10.1, 13.3, 11.5)

**`predictions`**

| Column | Type | Notes |
|---|---|---|
| `id` | Integer / UUID PK | primary key |
| `created_at` | DateTime (UTC, indexed) | for newest-first ordering |
| `model_name` | String | one of the four identifiers |
| `input` | `PortableJSON` | raw 13-field payload; JSONB on PG, TEXT/JSON on SQLite |
| `prediction` | Integer | 0 or 1 |
| `probability` | Float | P(class 1) ∈ [0,1] |
| `latency_ms` | Float/Integer | inference latency |
| `source` | String | e.g. `api`, `batch`, `spa` |

**`batch_jobs`**

| Column | Type | Notes |
|---|---|---|
| `id` | String/UUID PK | job id returned to client |
| `status` | String | `pending` / `running` / `completed` / `failed` |
| `created_at` | DateTime (UTC) | |
| `n_rows` | Integer | validated row count |
| `result_ref` | String (nullable) | pointer to stored results |

**`api_keys`** (Requirement 11.5–11.7)

| Column | Type | Notes |
|---|---|---|
| `id` | Integer PK | |
| `key_hash` | String (unique) | hashed API key (never plaintext) |
| `label` | String | human label |
| `created_at` | DateTime (UTC) | |
| `active` | Boolean | supports multiple/rotatable keys |

### API schemas (Pydantic v2)

**`HeartInput`** (Requirement 8; C2) — 13 raw fields with validation:

| Field | Type | Constraint |
|---|---|---|
| `age` | int | 1–120 inclusive |
| `sex` | int | ∈ {0,1} |
| `cp` | int | ∈ {0,1,2,3} |
| `trestbps` | int | > 0 |
| `chol` | int | > 0 |
| `fbs` | int | ∈ {0,1} |
| `restecg` | int | ∈ {0,1,2} |
| `thalach` | int | > 0 |
| `exang` | int | ∈ {0,1} |
| `oldpeak` | float | ≥ 0 |
| `slope` | int | ∈ {0,1,2} |
| `ca` | int | ∈ {0,1,2,3,4} |
| `thal` | int | ∈ {0,1,2,3} |
| `model` | enum? | optional ∈ {decision_tree, random_forest, knn, svm} |

Includes a `model_config` example payload (Requirement 8.3).

**`PredictResponse`** — `{ prediction: int, probability: float, model: str, disclaimer: str }` (Requirement 9.1, 9.5).

**`ModelsResponse`** — `{ default: "random_forest", models: [{ id, metrics: { accuracy, precision_1, recall_1, f1_1, ... } }] }` (Requirement 7.3).

**`BatchJob`** — `{ id: str, status: str, n_rows: int, created_at: datetime, results?: [...], error?: str, disclaimer: str }` (Requirement 13.5).

**`ExplainResponse`** — `{ status: "ok"|"refused"|"unavailable", explanation: str, citations: [{ source, snippet }], disclaimer: str }` (Requirement 16.1, 16.5, 16.6).

### Serving schema (`artifacts/schema.json`)

```json
{
  "feature_order_18": ["age","sex","trestbps","chol","fbs","thalach","exang","oldpeak","slope","ca","cp_1","cp_2","cp_3","restecg_1","restecg_2","thal_1","thal_2","thal_3"],
  "raw_features_13": ["age","sex","cp","trestbps","chol","fbs","restecg","thalach","exang","oldpeak","slope","ca","thal"],
  "oldpeak_offset": 0.001,
  "boxcox_lambdas": {"age": 0.0, "trestbps": 0.0, "chol": 0.0, "thalach": 0.0, "oldpeak": 0.0},
  "onehot_categories": {"cp": [0,1,2,3], "restecg": [0,1,2], "thal": [0,1,2,3]},
  "onehot_drop": "first",
  "scaler_models": ["knn","svm"],
  "models": {
    "random_forest": {"production": true, "best_params": {"bootstrap": true, "criterion": "gini", "max_depth": 2, "min_samples_leaf": 3, "min_samples_split": 2, "n_estimators": 30}, "test": {"accuracy": 0.84, "precision_1": 0.83, "recall_1": 0.88, "f1_1": 0.85}}
  }
}
```
(`boxcox_lambdas` shown as placeholders; the real values are the fitted lambdas persisted from training. This file documents the exact serving contract and backs the parity tests.)

---

## Configuration

All configuration is read from environment variables at startup (twelve-factor; Requirement 1.6, 1.7). `.env.example` enumerates every variable by name (Requirement 1.9). No source changes are needed to switch local↔online — only these values change.

| Variable | Default | Local value | Online value |
|---|---|---|---|
| `DATABASE_URL` | — | `postgresql+psycopg://user:pass@postgres:5432/heart` | Neon connection string |
| `REDIS_URL` | — | `redis://redis:6379/0` | Upstash `rediss://...` URL |
| `MLFLOW_TRACKING_URI` | — | `http://mlflow:5000` | DagsHub MLflow URL |
| `MLFLOW_TRACKING_USERNAME` | — | (unset) | DagsHub username |
| `MLFLOW_TRACKING_PASSWORD` | — | (unset) | DagsHub token |
| `API_KEY` | — | dev key (seeded, hashed) | strong secret |
| `NIM_API_KEY` | (unset) | optional | NVIDIA NIM key |
| `NIM_BASE_URL` | NIM default | NIM endpoint | NIM endpoint |
| `NIM_LLM_MODEL` | e.g. `meta/llama-3.1-8b-instruct` | same | same |
| `NIM_EMBED_MODEL` | e.g. `nvidia/nv-embedqa-e5-v5` | same | same |
| `CORS_ORIGIN` | — | `http://localhost:8080` | `https://<app>.pages.dev` |
| `KB_BACKEND` | `chroma` | `chroma` | `chroma` or `pgvector` |
| `CHROMA_PATH` | `/data/chroma` | `/data/chroma` | `/data/chroma` (on VM) |
| `KB_DOCS_PATH` | `kb/` | `kb/` | `kb/` |
| `RATE_LIMIT_PER_KEY_PER_MIN` | `60` | `60` | `60` |
| `RATE_LIMIT_PER_IP_PER_MIN` | `30` | `30` | `30` |
| `RETRAIN_CRON` | `0 3 * * 0` (Sun 03:00 UTC) | same | same |
| `BATCH_MAX_UPLOAD_BYTES` | `5242880` | same | same |
| `BATCH_MAX_ROWS` | `10000` | same | same |
| `MODEL_CACHE_TTL_SECONDS` | `60` | same | same |
| `MODEL_PROD_STAGE` | `Production` | same | same |
| `DISCLAIMER_TEXT` | fixed educational disclaimer | same | same |

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

These properties are the machine-checkable core of the ML contract. They will be implemented with the **Hypothesis** property-based testing library (Python), each running a minimum of 100 generated examples. A shared Hypothesis strategy generates *valid raw `HeartInput` rows* (respecting every C2 range, and deliberately including boundary values such as `oldpeak == 0`, `age ∈ {1,120}`, and each categorical extreme). After prework reflection, overlapping candidates were consolidated: the serving-pipeline shape/order guarantee (5.3) is folded into P1; the `oldpeak += 0.001` step (2.5) is folded into P5; and generic input-validation (8.4) is expressed through P8 plus example/edge tests in the Testing Strategy.

### Property 1: Encoding shape and order

*For any* valid raw `HeartInput` row, the preprocessing output SHALL consist of exactly the 18 columns in the C3.2 order (`age, sex, trestbps, chol, fbs, thalach, exang, oldpeak, slope, ca, cp_1, cp_2, cp_3, restecg_1, restecg_2, thal_1, thal_2, thal_3`), with `cp/restecg/thal` one-hot encoded drop-first and `sex/fbs/exang/slope/ca` left unchanged.

**Validates: Requirements 2.1, 2.3, 2.4, 5.3**

### Property 2: Single-row vs batch encoding parity

*For any* batch of valid raw rows, encoding each row individually SHALL produce the identical 18-column vector as the corresponding row of encoding the whole batch.

**Validates: Requirements 2.2**

### Property 3: Train/serve parity

*For any* valid raw row, the fitted `Serving_Pipeline`'s processed features SHALL equal (within floating-point tolerance) the processed features produced by the equivalent training-time transformation on the same row.

**Validates: Requirements 5.4, 22.4**

### Property 4: Determinism

*For any* valid raw input, running preprocessing twice SHALL yield identical processed features, and running prediction twice with the same model SHALL yield the identical `(label, probability)` pair.

**Validates: Requirements 3.2, 5.4, 6.3**

### Property 5: No NaN or infinity after preprocessing

*For any* valid raw input (including boundary values such as `oldpeak == 0`), every value in the 18-column processed feature vector SHALL be finite (no NaN and no infinity).

**Validates: Requirements 2.5**

### Property 6: Probability bounds and semantics

*For any* valid raw input and any supported model identifier, the prediction SHALL be a label in `{0, 1}` and the returned probability SHALL be a float in the inclusive range `[0, 1]` that corresponds to class 1 (disease present).

**Validates: Requirements 6.4, 9.5**

### Property 7: Box-Cox lambdas fit on train only and frozen at transform

*For any* transform input, the `BoxCoxTransformer` SHALL apply exactly the lambda parameters learned during `fit` (computed from training data only), leaving `lambdas_` unchanged across arbitrary transforms and preserving them (and the transform output) across serialization and deserialization.

**Validates: Requirements 2.6, 2.7, 2.8**

### Property 8: Model selection policy

*For any* prediction request, an unsupported `model` identifier SHALL be rejected with a validation error (no inference performed), and a request that omits `model` SHALL be served by `random_forest`.

**Validates: Requirements 6.2, 6.5, 8.2**

### Property 9: Explain guardrail and disclaimer invariants

*For any* free-text `question` requesting a diagnosis, treatment, or personalized medical advice, the `Explain_Service` SHALL refuse and return an educational response; the Disclaimer SHALL be present on every explanation response (ok, refusal, and unavailable); and when `NIM_API_KEY` is unset the service SHALL return an `"unavailable"` response rather than failing.

**Validates: Requirements 16.3, 16.5, 16.6, 22.5**

### Property 10: Ordering of prediction logs

*For any* set of stored prediction rows, `GET /api/v1/predictions` SHALL return entries ordered newest-first by `created_at` (strictly non-increasing timestamps).

**Validates: Requirements 10.7**

### Property 11: Retraining reproducibility (deterministic, bounded runs)

*For any* execution of the `Training_Pipeline` with the pinned scikit-learn version and fixed seeds, each reproduced model's test accuracy and class-1 recall SHALL be within ±0.03 (absolute) of the corresponding locked value in Constraint C5.

**Validates: Requirements 3.10, 3.11**

> Note: Property 11 verifies a deterministic reproducibility bound rather than a broad input space; it is implemented as a single (slower, opt-in) execution asserting the tolerance for each model, not as a 100-iteration Hypothesis sweep.

---

## Error Handling

- **Validation errors (422).** `HeartInput` (Pydantic v2) rejects missing fields, out-of-range values (C2), wrong types, and unsupported `model` enum values before any inference runs; FastAPI returns 422 with a descriptive body (Requirement 8.4, 6.5). Batch uploads exceeding `BATCH_MAX_ROWS` also return **422** with no job enqueued (Requirement 13.8).
- **Authentication errors (401).** Missing/invalid `X-API-Key` on protected endpoints (`/predict`, `/batch`, `/explain`, `/predictions`) returns 401 with no side effects (Requirement 11.2, 10.6).
- **Rate limiting (429).** Exceeding the per-key (60/min) or per-IP (30/min) window returns **429** until the window resets (Requirement 12.2, 12.8).
- **Payload too large (413).** Batch uploads exceeding `BATCH_MAX_UPLOAD_BYTES` (5 MB) return **413** with no job enqueued (Requirement 13.7).
- **Batch failures.** Malformed CSV or rows failing validation mark the `batch_jobs` row `failed` with an error description; `GET /batch/{id}` surfaces the failure (Requirement 13.6).
- **Inference model-not-found.** A request for a model whose pipeline cannot be loaded from the registry is treated as a server-side error (500) distinct from the 422 returned for an unknown enum value; the API logs the registry/model context.
- **Graceful degradation.**
  - *NIM unavailable / `NIM_API_KEY` unset* → `/explain` returns `status:"unavailable"` (still with the Disclaimer) so the rest of the platform keeps serving (Requirement 16.5).
  - *MLflow unreachable* → the `Inference_Service` continues serving the last successfully cached Production pipeline within its TTL; a failed scheduled retrain leaves the current Production model unchanged (Requirement 14.4).
  - *Vector store unavailable* → `/explain` degrades to the unavailable path rather than crashing.
- **Startup robustness.** On boot the Security_Layer seeds the `API_KEY` (hashed) only if absent; missing critical env vars (e.g. `DATABASE_URL`, `REDIS_URL`) fail fast with a clear configuration error.

---

## Testing Strategy

**Dual approach.** Property-based tests (Hypothesis) verify the universal correctness properties above across ≥100 generated inputs; example-based unit/integration tests cover concrete scenarios, boundaries, error paths, and external-service wiring. Together they give comprehensive coverage — property tests catch general logic skew (train/serve parity, encoding, determinism) while example tests pin exact behaviors and integration points.

**Why PBT applies here.** The ML core (`BoxCoxTransformer`, `OldpeakOffset`, `Feature_Encoder`, `build_pipeline`, `Inference_Service.predict`) is pure input→output logic over a large structured input space (the 13 raw fields with wide ranges), where round-trip/invariant/determinism properties are meaningful and cheap to run in-memory. The guardrail logic likewise has a well-defined "for all diagnosis/treatment/advice questions" property. Infrastructure and external services (MLflow, NIM, AWS, Cloudflare, Prometheus scraping, Compose bring-up) are **not** property-tested — their behavior does not vary with input and repeated runs are costly; they use smoke/integration tests instead.

### Property-based tests (Hypothesis, ≥100 iterations each)

- Pick **Hypothesis** as the property library (do not hand-roll randomized testing).
- A shared strategy generates valid `HeartInput` rows honoring C2, including boundary values (`oldpeak==0`, `age∈{1,120}`, categorical extremes) so edge cases are covered by the generators (Requirement 22.2).
- Each property test is configured for a **minimum of 100 examples** and tagged with a comment referencing its design property in the form:
  `# Feature: heart-disease-mlops-platform, Property {number}: {property_text}`
- Implement **one property-based test per correctness property** (P1–P10). P11 (reproducibility) is a single deterministic, opt-in test asserting the ±0.03 tolerance for each model rather than a 100-iteration sweep.
- Property tests run against **SQLite** using the portable JSON column so no PostgreSQL server is needed (Requirement 22.3); RAG/NIM is **mocked** for P9.

### Example-based unit and integration tests

- **API endpoints** (`test_api_endpoints.py`): `GET /health` and `GET /models` succeed without a key and `/models` returns metrics + default (7.2–7.4); `POST /predict` returns `{prediction, probability, model, disclaimer}` and logs a row (9.1, 10.2); auth 401 on protected endpoints with missing/wrong key (11.2, 10.6); rate-limit 429 past a low configured threshold (12.8); `limit` clamping at 201/1000 → 200 and 10 → 10 (10.9); `/metrics` returns Prometheus format (18.1).
- **Batch (Celery)** (`test_tasks.py`): run Celery in **eager mode**; a valid CSV enqueues, scores rows, and completes with results (13.1–13.5); oversized upload → 413 and too-many-rows → 422 with no job created (13.7, 13.8); malformed CSV → job `failed` with error (13.6).
- **Persistence on SQLite** (`test_inference.py` / db tests): portable JSON round-trips input; newest-first ordering (10.7) also covered as P10; Alembic migrations apply cleanly (10.4).
- **RAG/Explain (mocked)** (`test_explain.py`): with a mocked NIM embeddings/LLM, assert the LangGraph nodes run **retrieve → generate → guardrail** in order, citations are attached, and grounded output references retrieved passages (16.2, 16.4, 15.2); the guardrail refusal + disclaimer + unavailable behaviors are covered by P9; the "unavailable when key unset" and "disclaimer on ok response" cases are pinned as explicit examples (16.5, 16.6).
- **Dataset facts** (smoke): assert `heart.csv` has 303 rows, 14 columns, 0 nulls (3.1).
- **Artifact structure** (smoke): assert the serialized/registered model is a full `Pipeline` containing the encoder and Box-Cox steps (i.e., not the notebook's `best_svm.pkl`) (5.5).

### CI/CD (Requirement 23)

GitHub Actions (`.github/workflows/ci.yml`) runs **Ruff** lint/format checks and the full **Pytest** suite (unit + property + mocked integration) on every push and pull request; any Ruff or test failure fails the workflow (23.1, 23.2). Slow tests (P11 reproducibility, live-service integration) are marked and excluded from the default fast CI lane. The repository is pushed to `HEART-SVM-KNN-DT-RF` (23.3).

### Milestone acceptance (Requirement 21, 26)

- **Local milestone:** `docker compose up` starts API, Web UI, Postgres, Redis, worker, Beat, MLflow, and proxy; a manual/integration pass completes a Random-Forest and a model-selected prediction, a batch CSV job, and (with a NIM key) a guardrailed explanation, with predictions logged to Postgres and runs visible in MLflow.
- **Online milestone:** the public Cloudflare Pages URL reaches the AWS VM API end-to-end (prediction, and explanation when the NIM key is set), managed services connected, and AWS cost controls (($0 budget alert + shutdown reminder)) in place.
