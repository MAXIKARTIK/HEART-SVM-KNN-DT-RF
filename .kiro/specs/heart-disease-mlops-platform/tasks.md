# Implementation Plan

This plan turns the locked design into incremental, test-driven coding steps. Build order follows the dependency graph at the end: foundations → ML core → persistence/inference → API → async/RAG → frontend → packaging → CI/docs.

Conventions:
- Work test-first where practical: write the failing test, then the implementation, then make it pass.
- Every property-based test uses the Hypothesis library, runs a minimum of 100 generated examples (except Property 11, a single deterministic tolerance check), and is tagged with a comment of the form:
  `# Feature: heart-disease-mlops-platform, Property {number}: {property_text}`
- Property tests run against SQLite with NIM/RAG mocked; no external services are required for the test suite.
- Preserve the locked ML behavior exactly (Constraints C1–C9). No train/serve skew.

---

- [ ] 1. Initialize backend project scaffold and tooling
  - Create the `backend/` package layout (`app/`, `app/core`, `app/db`, `app/schemas`, `app/ml`, `app/rag`, `app/api/v1`, `app/tasks`, `artifacts/`, `alembic/`, `tests/`) with `__init__.py` files.
  - Author `backend/pyproject.toml` for `uv` with Python 3.11, pinning the scikit-learn version (and scipy) so reproduced metrics stay within tolerance; declare FastAPI, Pydantic v2, SQLAlchemy, Alembic, Celery, redis, mlflow, prometheus-client, langchain/langgraph, hypothesis, pytest; configure Ruff (lint + format) in the same file.
  - Add a `requirements.txt` (or `uv export`) as the documented `pip` fallback.
  - Create root `.env.example` enumerating every environment variable by name from the design's configuration table; add `.gitignore` and `LICENSE`; move a copy of `heart.csv` to `data/heart.csv` and the notebook to `notebooks/`.
  - _Requirements: 1.1, 1.3, 1.4, 1.5, 1.8, 1.9, 3.11_

- [ ] 2. Implement the core settings module
  - Create `app/core/config.py` using Pydantic Settings to read all env vars (DATABASE_URL, REDIS_URL, MLFLOW_* , API_KEY, NIM_*, CORS_ORIGIN, KB_BACKEND, CHROMA_PATH, KB_DOCS_PATH, RATE_LIMIT_*, RETRAIN_CRON, BATCH_MAX_*, MODEL_CACHE_TTL_SECONDS, MODEL_PROD_STAGE, DISCLAIMER_TEXT) with the documented defaults.
  - Provide a single cached `get_settings()` accessor; write a unit test asserting defaults resolve and env overrides win, so identical code switches local↔online via config only.
  - _Requirements: 1.6, 1.7_

- [ ] 3. Encode the locked ML specification as constants
  - Create `app/ml/config.py` holding the raw 13-feature list, continuous/categorical feature lists, the exact 18-column output order (C3.2), the one-hot categories and `drop='first'`, the `oldpeak` offset (0.001), the four model identifiers, per-model GridSearch grids, verified best-params, locked test metrics (C5), the default model (`random_forest`), and the scaler-only models (`knn`, `svm`).
  - Write a unit test asserting the 18-column order and grids match the constraints exactly.
  - _Requirements: 2.4, 3.4, 3.5, 3.6, 3.7, 6.1, 6.2_

- [ ] 4. Implement preprocessing transformers with train/serve parity
- [ ] 4.1 Build the custom transformers and pipeline composer
  - In `app/ml/preprocessing.py` implement `OldpeakOffset` (adds 0.001 to `oldpeak`), `BoxCoxTransformer` (learns one lambda per continuous feature in `fit` from training data only, stores them in `lambdas_`, applies frozen lambdas in `transform`), and `Feature_Encoder` as a `ColumnTransformer` wrapping `OneHotEncoder` with explicit categories + `drop='first'` on `cp/restecg/thal` with `remainder='passthrough'`, plus a reordering step emitting the exact 18-column order.
  - Implement `build_pipeline(model_name)` composing `OldpeakOffset → BoxCoxTransformer → Feature_Encoder → [StandardScaler only for knn/svm] → classifier` into one sklearn `Pipeline`.
  - _Requirements: 2.1, 2.3, 2.4, 2.5, 2.6, 2.7, 2.9, 5.1, 5.2, 5.3_
- [ ] 4.2 Property tests for encoding shape, parity, finiteness, and lambda freezing
  - Add a shared Hypothesis strategy in `tests/conftest.py` generating valid raw `HeartInput` rows honoring C2, including boundaries (`oldpeak==0`, `age∈{1,120}`, categorical extremes).
  - In `tests/test_preprocessing_props.py` implement: Property 1 (output is exactly the 18 C3.2 columns, correct one-hot/passthrough), Property 2 (single-row encoding equals the matching row of a batch encoding), Property 5 (no NaN/inf after preprocessing, including `oldpeak==0`), and Property 7 (BoxCox applies only fitted lambdas, `lambdas_` unchanged across transforms, preserved across serialize/deserialize). Tag each with the property comment.
  - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8, 5.3_

- [ ] 5. Implement the training pipeline with experiment tracking
- [ ] 5.1 Data load, validation, split, tuning, evaluation
  - In `app/ml/train.py` implement loading `heart.csv` and asserting 303 rows / 14 columns / 0 nulls (C1); `train_test_split(test_size=0.2, random_state=0, stratify=y)` → 242/61; a shared `tune(estimator, grid)` helper using `StratifiedKFold(n_splits=3, shuffle=True, random_state=0)` inside `GridSearchCV(scoring='recall', n_jobs=-1)`; run all four grids capturing `best_estimator_`/`best_params_`; compute test accuracy and per-class precision/recall/F1.
  - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9_
- [ ] 5.2 MLflow logging, plots, registration, and Production promotion
  - Generate confusion matrix, ROC curve, and a four-model recall-comparison plot; log params/metrics/plots per model as MLflow runs; register each model as a version; mark Random Forest as the Production model.
  - Write `artifacts/schema.json` (18-col order + fitted Box-Cox lambdas + per-model metadata) for documentation and parity checks.
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_
- [ ] 5.3 Reproducibility sanity check (Property 11)
  - Implement the deviation guard: fail if any reproduced model's test accuracy or class-1 recall deviates > 0.03 (absolute) from C5.
  - Add an opt-in (slow-marked) test in `tests/test_train_repro.py` asserting the ±0.03 tolerance per model. Tag it: `# Feature: heart-disease-mlops-platform, Property 11: Retraining reproducibility`.
  - _Requirements: 3.10, 3.11_

- [ ] 6. Serialize serving pipelines and verify train/serve parity (Property 3)
  - Ensure `train.py` serializes the full `Pipeline` (preprocessing + classifier) per model and registers it (never the notebook's `best_svm.pkl`).
  - In `tests/test_preprocessing_props.py` add Property 3: for any valid raw row, the fitted serving pipeline's processed features equal (within float tolerance) the training-time transformation on the same row. Tag it with the property comment.
  - Add an example smoke test asserting the registered artifact is a `Pipeline` containing the encoder and Box-Cox steps.
  - _Requirements: 5.1, 5.4, 5.5, 22.4_

- [ ] 7. Implement the persistence layer
  - In `app/db/models.py` define a `PortableJSON` type decorator (JSONB on PostgreSQL, TEXT/JSON on SQLite) and the ORM models `Prediction`, `BatchJob`, and `ApiKey` matching the C9 columns.
  - In `app/db/session.py` create the SQLAlchemy engine/session factory driven by `DATABASE_URL` (Postgres at runtime, SQLite in tests).
  - Write a unit test round-tripping a JSON `input` payload through `PortableJSON` on SQLite.
  - _Requirements: 10.1, 10.3, 11.5, 11.7, 13.3_

- [ ] 8. Add Alembic migrations
  - Configure `alembic/env.py` against the ORM metadata and generate the initial migration creating `predictions`, `batch_jobs`, and `api_keys`.
  - Add a test that applies migrations to a fresh SQLite database cleanly.
  - _Requirements: 10.4_

- [ ] 9. Implement the Inference Service with TTL cache and hot-swap
- [ ] 9.1 Registry-backed loading and caching
  - In `app/ml/inference.py` implement `Inference_Service` that loads the Production pipeline (and each named model) from MLflow, caches with a TTL of `MODEL_CACHE_TTL_SECONDS` (default 60s), and reloads the new Production version within one TTL window when the registry version changes (no restart). Implement `predict(features, model) -> (label, prob_class1)` returning `predict_proba(...)[:,1]`; default to `random_forest` when model omitted.
  - _Requirements: 4.6, 6.1, 6.2, 6.3, 6.4, 14.6_
- [ ] 9.2 Property tests for determinism, probability semantics, and model selection
  - In `tests/test_inference.py` implement Property 4 (preprocessing twice and predicting twice yield identical results), Property 6 (label ∈ {0,1} and probability ∈ [0,1] as P(class 1) for every supported model), and Property 8 (unsupported model rejected with a validation error, omitted model served by `random_forest`). Tag each with the property comment. Use small locally-fit pipelines or a fixture registry so tests avoid live MLflow.
  - _Requirements: 6.2, 6.4, 6.5, 8.2, 9.5_

- [ ] 10. Build the FastAPI foundation (health + models)
  - In `app/main.py` create the app factory with a lifespan hook (seed API key, warm caches); mount `app/api/v1/router.py` under `/api/v1`.
  - Implement `GET /health` (liveness/readiness) and `GET /models` (four models with C5 metrics + default), both public (no key).
  - Add endpoint tests asserting both succeed without a key and `/models` returns metrics + default.
  - _Requirements: 7.1, 7.2, 7.3, 7.4_

- [ ] 11. Implement request/response schemas
  - In `app/schemas/heart.py` define the Pydantic v2 `HeartInput` (13 raw fields with C2 ranges: `age` 1–120, `oldpeak` ≥ 0, enums for categoricals, positive ints) plus an optional `model` enum and an example payload.
  - In `app/schemas/responses.py` define `PredictResponse` (`prediction`, `probability`, `model`, `disclaimer`), `ModelsResponse`, `BatchJob`, and `ExplainResponse` (`status`, `explanation`, `citations`, `disclaimer`).
  - Add unit tests for boundary acceptance/rejection (missing field, out-of-range, wrong type, bad `model` enum) returning 422 with no inference.
  - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 9.1, 9.5_

- [ ] 12. Implement the security layer
  - In `app/core/security.py` implement an `X-API-Key` FastAPI dependency validating against hashed keys in `api_keys` (never plaintext); seed one key by hashing `API_KEY` on startup if absent; configure CORS restricted to `CORS_ORIGIN`.
  - Add tests: valid key passes; missing/invalid key returns 401; startup seeding is idempotent; the table supports multiple keys.
  - _Requirements: 11.1, 11.2, 11.3, 11.5, 11.6, 11.7_

- [ ] 13. Implement rate limiting and caching
  - In `app/core/limiter.py` implement Redis fixed-window counters keyed per API key (default 60/min) and per client IP (default 30/min on the SPA path); return HTTP 429 until the one-minute window resets. Add a small Redis-backed cache helper for model metadata and explanation results.
  - Add tests (fakeredis or a test Redis) asserting 429 past a low configured threshold and that a valid cached entry is returned instead of recomputing.
  - _Requirements: 12.1, 12.2, 12.3, 12.4, 12.5, 12.6, 12.7, 12.8_

- [ ] 14. Implement the single-prediction endpoint with logging
  - In `app/api/v1/predict.py` implement `POST /predict` (auth + rate limit + validation), calling `Inference_Service`, measuring latency in ms, attaching the Disclaimer, and inserting a `predictions` row (input, model_name, prediction, probability, latency_ms, source). Emit a structured log line.
  - Add tests asserting the response shape, that `model` reflects the used model, that a row is persisted, and that the disclaimer is present.
  - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5, 10.2, 17.1, 18.3_

- [ ] 15. Implement the predictions listing endpoint (Property 10)
  - In `app/api/v1/predictions.py` implement `GET /predictions` (auth required) returning entries newest-first by `created_at`, with `limit` default 50 clamped to a maximum of 200.
  - In `tests/test_api_endpoints.py` add Property 10 (returned entries have strictly non-increasing `created_at`) tagged with the property comment, plus example tests for 401 without a key and limit clamping (201→200, 10→10).
  - _Requirements: 10.5, 10.6, 10.7, 10.8, 10.9_

- [ ] 16. Implement asynchronous batch prediction
- [ ] 16.1 Celery application
  - In `app/tasks/celery_app.py` configure Celery with Redis broker/result backend and register the task modules.
  - _Requirements: 13.2_
- [ ] 16.2 Batch endpoints with size/row guards
  - In `app/api/v1/batch.py` implement `POST /batch` (auth) validating upload size (> `BATCH_MAX_UPLOAD_BYTES`, default 5 MB → 413, no job) and row count (> `BATCH_MAX_ROWS`, default 10,000 → 422, no job); on valid input create a `batch_jobs` row and enqueue the task, returning a job id. Implement `GET /batch/{id}` returning `pending`/`running` while processing and status + results when complete.
  - _Requirements: 13.1, 13.4, 13.5, 13.7, 13.8_
- [ ] 16.3 Batch scoring task
  - In `app/tasks/batch.py` implement the worker task that parses/validates the CSV, scores rows via `Inference_Service`, stores results (`result_ref`), and updates status; on malformed CSV or row validation failure marks the job `failed` with an error description.
  - _Requirements: 13.6_
- [ ] 16.4 Batch tests (Celery eager)
  - In `tests/test_tasks.py` run Celery eagerly: valid CSV enqueues → scores → completes with results; oversized upload → 413 (no job); too many rows → 422 (no job); malformed CSV → job `failed` with error.
  - _Requirements: 13.1, 13.4, 13.5, 13.6, 13.7, 13.8_

- [ ] 17. Implement scheduled retraining and hot-swap
  - In `app/tasks/retrain.py` implement the retraining task that runs the training pipeline, registers new versions, and promotes Production; on failure leaves the current Production model unchanged. Configure a Celery Beat schedule from `RETRAIN_CRON` (default Sun 03:00 UTC).
  - Add a test (eager, mocked training) asserting a successful run promotes a new version and a failed run leaves Production unchanged; confirm the Inference_Service picks up the new version after TTL (extends task 9).
  - _Requirements: 14.1, 14.2, 14.3, 14.4, 14.5_

- [ ] 18. Build the RAG knowledge base and retriever
  - Author the educational Markdown in `kb/` (`clinical-feature-glossary.md`, `cardiovascular-risk-factors.md`) — non-personalized, educational only.
  - In `app/rag/ingest.py` implement repo-only ingestion: read `kb/*.md`, chunk, embed via NVIDIA NIM, and store vectors with source metadata into ChromaDB (local/VM) or Neon pgvector selected by `KB_BACKEND`; never scrape external sites.
  - In `app/rag/retriever.py` implement `RAG_Service` returning top-k passages by vector similarity with citations.
  - Add tests with mocked embeddings asserting ingestion is repo-sourced and retrieval returns passages + citations.
  - _Requirements: 15.1, 15.2, 15.3, 15.4, 15.5, 15.6_

- [ ] 19. Implement the guardrailed Explain service (Property 9)
  - In `app/rag/explain.py` implement a LangGraph workflow with nodes retrieve → generate → guardrail using LangChain + NVIDIA NIM. `POST /explain` (in `app/api/v1/explain.py`, auth) accepts `features`, `prediction`, and optional `question`; screen any `question` through the guardrail before generation (refuse diagnosis/treatment/personalized-advice with an educational response); ground generation in retrieved passages; when `question` omitted, explain contributing factors; attach the Disclaimer to every response; when `NIM_API_KEY` is unset return `status:"unavailable"`. Cache results in Redis.
  - In `tests/test_explain.py` add Property 9 (for any diagnosis/treatment/advice question the service refuses; the Disclaimer is present on ok/refusal/unavailable; unset `NIM_API_KEY` yields "unavailable") tagged with the property comment, with NIM mocked; add example tests that nodes run retrieve→generate→guardrail in order and citations reference retrieved passages.
  - _Requirements: 16.1, 16.2, 16.3, 16.4, 16.5, 16.6, 16.7, 16.8, 22.5_

- [ ] 20. Implement observability
  - In `app/core/metrics.py` add a prometheus-client registry and middleware exposing request counts, request-latency histograms, and prediction counts; serve `GET /metrics` in Prometheus exposition format. In `app/core/logging.py` configure structured JSON logging for prediction, batch, and explanation requests.
  - Add a test asserting `/metrics` returns Prometheus format and counters increment.
  - _Requirements: 18.1, 18.2, 18.3_

- [ ] 21. Build the frontend web application
- [ ] 21.1 Scaffold
  - Create `frontend/` with React 19 + TypeScript + Vite + TanStack Query + TanStack Router + Tailwind v4 + shadcn/ui and a typed API client layer.
  - _Requirements: 19.1_
- [ ] 21.2 Prediction flow UI
  - Implement `PredictionForm` (13 fields with client-side validation matching C2), `ModelSelector` (four models from `/models`, default Random Forest), `ResultCard` (label + P(disease) gauge + disclaimer), and a persistent `DisclaimerBanner`.
  - _Requirements: 19.2, 19.3, 19.4, 17.2_
- [ ] 21.3 Batch, explanation, comparison, and SVM tradeoff
  - Implement the Batch page (CSV upload, status polling, results table), the `ExplainPanel` (renders grounded text, citations, disclaimer), a model-comparison page, and an explicit note that SVM trades precision (more false positives) for higher recall on the disease class.
  - _Requirements: 19.5, 19.6, 19.7_

- [ ] 22. Containerize services and configure the reverse proxy
  - Author `backend/Dockerfile` (shared by api/worker/beat, differing by command) and `frontend/Dockerfile` (multi-stage: Vite build → Caddy static server proxying `/api` and injecting `X-API-Key`). Add the frontend `Caddyfile` (static + `/api` proxy + key injection + SPA-path rate limiting).
  - _Requirements: 20.1, 20.2, 20.3, 11.4_

- [ ] 23. Author Docker Compose stacks and online deployment artifacts
  - Author `deploy/docker-compose.yml` (local: postgres, redis, mlflow, chromadb, api, worker, beat, proxy, frontend) so `docker compose up` starts everything and serves the SPA.
  - Author `deploy/docker-compose.online.yml` (online profile: api, worker, beat, embedded chromadb) wired to managed services via env vars, the VM `deploy/Caddyfile` with auto-HTTPS, and `deploy/aws-notes.md` documenting VM bring-up, the $0 AWS budget alert, and the end-of-free-window shutdown reminder. (Actual cloud provisioning is a manual operator step, not a coding task.)
  - _Requirements: 20.4, 21.1, 21.2, 24.1, 24.2, 24.5, 24.6_

- [ ] 24. Add CI and documentation
- [ ] 24.1 GitHub Actions CI
  - Author `.github/workflows/ci.yml` running Ruff lint/format and the full Pytest suite on push/PR, failing the workflow on any Ruff or test failure; mark slow tests (Property 11 reproducibility, live-service integration) excluded from the default fast lane.
  - _Requirements: 23.1, 23.2, 23.3_
- [ ] 24.2 README and docs
  - Author `README.md` covering architecture, the four models, the recall-first SVM tradeoff, local and online run instructions, the prominent not-medical-advice disclaimer, embedded evaluation plots, and every environment variable with its component mapping.
  - _Requirements: 25.1, 25.2, 25.3, 25.4, 17.3_

- [ ] 25. Wire end-to-end milestone verification
  - Add an integration test / harness (using the running app via TestClient and eager Celery) that exercises the Local Milestone path in-process: a Random-Forest and a model-selected prediction (both logged), a batch CSV job to completion, and a guardrailed explanation (NIM mocked), asserting the disclaimer on every prediction/batch/explain response.
  - Document the manual Online Milestone check in `deploy/aws-notes.md` (public Cloudflare Pages URL reaching the AWS VM API, explanation when the NIM key is set). Confirm the full suite + Ruff pass locally so CI is green.
  - _Requirements: 21.3, 21.4, 21.5, 21.6, 26.1, 26.2, 26.3, 26.4_

---

## Task Dependency Graph

```mermaid
flowchart TD
    T1["1. Scaffold + tooling"] --> T2["2. Settings"]
    T1 --> T3["3. ML constants"]
    T3 --> T4["4. Preprocessing + P1,P2,P5,P7"]
    T4 --> T5["5. Training + MLflow + P11"]
    T5 --> T6["6. Serving pipelines + P3"]
    T2 --> T7["7. Persistence + PortableJSON"]
    T7 --> T8["8. Alembic migrations"]
    T6 --> T9["9. Inference_Service + P4,P6,P8"]
    T2 --> T10["10. FastAPI health/models"]
    T3 --> T10
    T10 --> T11["11. Schemas"]
    T7 --> T12["12. Security"]
    T2 --> T13["13. Rate limit + cache"]
    T9 --> T14["14. Predict endpoint + logging"]
    T11 --> T14
    T12 --> T14
    T13 --> T14
    T8 --> T14
    T14 --> T15["15. Predictions list + P10"]
    T9 --> T16["16. Batch (Celery)"]
    T12 --> T16
    T7 --> T16
    T5 --> T17["17. Retraining + hot-swap"]
    T9 --> T17
    T2 --> T18["18. RAG KB + retriever"]
    T18 --> T19["19. Explain service + P9"]
    T12 --> T19
    T13 --> T19
    T14 --> T20["20. Observability"]
    T11 --> T21["21. Frontend"]
    T20 --> T22["22. Dockerfiles + proxy"]
    T21 --> T22
    T22 --> T23["23. Compose + online artifacts"]
    T6 --> T24["24. CI + docs"]
    T23 --> T24
    T15 --> T25["25. E2E milestone verification"]
    T16 --> T25
    T17 --> T25
    T19 --> T25
    T24 --> T25
```
