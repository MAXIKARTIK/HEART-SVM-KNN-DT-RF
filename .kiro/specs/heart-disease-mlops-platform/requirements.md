# Requirements Document

## Introduction

The Heart Disease MLOps Platform turns an existing, completed heart-disease classification notebook (`heart-disease-prediction.ipynb` operating on `heart.csv`) into a deployed, full-stack machine learning platform. The platform provides reproducible model training, a FastAPI inference service that faithfully reproduces the notebook's preprocessing (no train/serve skew), asynchronous batch prediction, scheduled retraining, a retrieval-augmented (RAG) educational explanation feature, a React frontend, an automated test suite, and CI/CD. The system runs locally through Docker Compose and online for free on AWS plus perpetual-free managed services.

This is a portfolio and interview-grade project, **not a certified medical device**. Every prediction response, explanation, and user-facing surface must carry an "educational, not medical advice" disclaimer. The explanation feature is strictly educational and must refuse to provide diagnosis, treatment, or personalized medical advice.

The platform trains four classifiers (Decision Tree, Random Forest, K-Nearest Neighbors, Support Vector Machine). Random Forest is the default served model for balanced performance; all four are selectable per request, and SVM is exposed for the recall-first story. The technical specification in the Constraints section below has already been verified against the notebook and dataset in a prior session and is treated as locked ground truth.

## Glossary

### System Components

- **Training_Pipeline**: The reproducible offline process that loads `heart.csv`, applies preprocessing, tunes and fits the four models, evaluates them, and logs artifacts.
- **BoxCox_Transformer**: A custom scikit-learn transformer that learns Box-Cox lambda parameters during `fit` (on training data only) and applies the same lambdas during `transform`.
- **Feature_Encoder**: A scikit-learn `OneHotEncoder` configured with explicit categories and `drop='first'` used to one-hot encode `cp`, `restecg`, and `thal`.
- **Serving_Pipeline**: A serialized scikit-learn `Pipeline` (one per model) that bakes in all preprocessing so it can accept raw single-row input and produce a prediction.
- **MLflow_Registry**: The MLflow experiment-tracking and model-registry service (DagsHub-hosted online, local server for Compose) that stores runs, metrics, plots, and registered model versions with stages.
- **Inference_Service**: The backend component that loads the active model(s) from the registry and produces predictions and probabilities.
- **Prediction_API**: The FastAPI application exposing endpoints under the `/api/v1` prefix.
- **Input_Validator**: The Pydantic v2 model (`HeartInput`) that validates request payloads.
- **Persistence_Layer**: The SQLAlchemy + Alembic data-access layer backed by PostgreSQL at runtime and SQLite in tests.
- **Security_Layer**: The component enforcing API-key authentication and CORS policy.
- **Rate_Limiter**: The Redis-backed component that limits request frequency.
- **Cache**: The Redis-backed cache for model metadata and explanations.
- **Batch_Service**: The Celery worker that processes uploaded CSV files asynchronously.
- **Retraining_Scheduler**: The Celery Beat scheduler that triggers periodic retraining and model hot-swap.
- **Knowledge_Base**: The vector store (ChromaDB locally, Neon pgvector online) holding embedded educational content for RAG.
- **RAG_Service**: The component that retrieves relevant knowledge-base passages for a query.
- **Explain_Service**: The guardrailed component (LangChain + LangGraph + NVIDIA NIM) that produces educational explanations grounded in retrieved content.
- **Web_UI**: The React 19 + TypeScript + Vite frontend.
- **Reverse_Proxy**: The Caddy (or Nginx) service providing reverse proxying and automatic HTTPS.
- **Compose_Stack**: The local Docker Compose deployment of the full system.
- **Observability_Layer**: The component exposing Prometheus metrics and structured health information.
- **CI_Pipeline**: The GitHub Actions workflow running linting and tests.
- **Deployment_Target**: The AWS free-window VM hosting the API online.
- **Cost_Controls**: The AWS budget alerts and shutdown reminders that prevent charges.

### Domain Terms

- **Raw Features**: The 13 unprocessed input fields from `heart.csv` (excluding `target`).
- **Processed Features**: The 18-column feature vector produced by preprocessing.
- **Continuous Features**: `age`, `trestbps`, `chol`, `thalach`, `oldpeak`.
- **Categorical Features**: `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`.
- **Disclaimer**: The fixed "educational, not medical advice" statement attached to user-facing outputs.
- **Production Model**: The model version marked as the serving model in the registry (Random Forest by default).
- **Local Milestone**: The state where the full stack runs end-to-end via Docker Compose.
- **Online Milestone**: The state where the public frontend reaches the AWS-hosted API using managed free services.

## Constraints (Locked ML Specification)

These values are verified ground truth and MUST be encoded exactly.

### C1. Dataset Facts (`heart.csv`)

- 303 rows, 14 columns, 0 null values.
- Target balance: 165 rows of disease (`target=1`), 138 rows of no-disease (`target=0`).
- Column order: `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`.

### C2. Raw Feature Validation Ranges

| Feature | Type | Valid values |
|---|---|---|
| age | int | 1–120 |
| sex | int enum | {0, 1} |
| cp | int enum | {0, 1, 2, 3} |
| trestbps | int | positive integer |
| chol | int | positive integer |
| fbs | int enum | {0, 1} |
| restecg | int enum | {0, 1, 2} |
| thalach | int | positive integer |
| exang | int enum | {0, 1} |
| oldpeak | float | >= 0 |
| slope | int enum | {0, 1, 2} |
| ca | int enum | {0, 1, 2, 3, 4} |
| thal | int enum | {0, 1, 2, 3} |

Target: `target` where 1 = disease, 0 = no disease.

### C3. Preprocessing (baked into every Serving_Pipeline)

1. One-hot encode ONLY `cp`, `restecg`, `thal` with `drop_first=True`. All other columns are unchanged (`sex`, `fbs`, `exang` remain binary; `slope`, `ca` remain numeric). At serving time, use `OneHotEncoder` with EXPLICIT categories `cp{0,1,2,3}`, `restecg{0,1,2}`, `thal{0,1,2,3}` and `drop='first'`, so single-row inference matches training (a `pd.get_dummies` call on a single row would NOT).
2. Final 18-feature order (must match at serving time): `age, sex, trestbps, chol, fbs, thalach, exang, oldpeak, slope, ca, cp_1, cp_2, cp_3, restecg_1, restecg_2, thal_1, thal_2, thal_3`.
3. `train_test_split(test_size=0.2, random_state=0, stratify=y)` → train 242 rows / test 61 rows.
4. `oldpeak += 0.001` applied to both train and test.
5. Box-Cox on each of `age, trestbps, chol, thalach, oldpeak`: fit lambda on TRAIN ONLY, apply the same lambda to test; persist lambdas inside the pipeline.
6. `StandardScaler` is NOT global; it exists only inside the KNN and SVM pipelines.

### C4. Hyperparameter Tuning Helper

- `StratifiedKFold(n_splits=3, shuffle=True, random_state=0)`.
- `GridSearchCV(scoring='recall', n_jobs=-1, cv=<that kfold>)`.
- Returns `best_estimator_` and `best_params_`.

### C5. Models, Grids, Verified Best Params, and Test Metrics

- **Decision Tree** — `DecisionTreeClassifier(random_state=0)`; grid `{criterion:[gini,entropy], max_depth:[2,3], min_samples_split:[2,3,4], min_samples_leaf:[1,2]}`; best `{entropy, max_depth 2, min_samples_leaf 1, min_samples_split 2}`; test accuracy ≈ 0.79, class-1 P 0.78 / R 0.85 / F1 0.81.
- **Random Forest** — `RandomForestClassifier(random_state=0)`; grid `{n_estimators:[10,30,50,70,100], criterion:[gini,entropy], max_depth:[2,3,4], min_samples_split:[2,3,4,5], min_samples_leaf:[1,2,3], bootstrap:[True,False]}`; best `{bootstrap True, gini, max_depth 2, min_samples_leaf 3, min_samples_split 2, n_estimators 30}`; test accuracy ≈ 0.84, class-1 P 0.83 / R 0.88 / F1 0.85. **DEFAULT SERVED MODEL.**
- **KNN** — `Pipeline([StandardScaler, KNeighborsClassifier()])`; grid `{knn__n_neighbors: 1..11, knn__weights:[uniform,distance], knn__p:[1,2]}`; best `{n_neighbors 9, p 1, weights uniform}`; test accuracy ≈ 0.84, class-1 P 0.85 / R 0.85 / F1 0.85.
- **SVM** — `Pipeline([StandardScaler, SVC(probability=True)])`; grid `{svm__C:[0.0011,0.005,0.01,0.05,0.1,1,10,20], svm__kernel:[linear,rbf,poly], svm__gamma:[scale,auto,0.1,0.5,1,5], svm__degree:[2,3,4]}`; best `{C 0.0011, degree 2, gamma scale, kernel linear}`; test accuracy ≈ 0.79, class-1 P 0.73 / R 0.97 / F1 0.83, class-0 R 0.57.

### C6. Model Selection Policy

- The notebook chose SVM for maximum recall on the disease class (recall-1 = 0.97).
- The platform SERVES Random Forest by default (balanced) and makes all four models selectable per request.
- SVM is exposed for the recall-first story; the UI and README must state that SVM trades precision (more false positives) for recall.
- Selectable model identifiers: `decision_tree`, `random_forest`, `knn`, `svm`.

### C7. Confirmed Technology Decisions

- Backend: FastAPI + Pydantic v2. Frontend: React 19 + TypeScript + Vite + TanStack Query (+ Router) + Tailwind v4 + shadcn/ui.
- Packaging: `uv` (NOT `pip`; `pip` only as a trivial fallback). Linting/formatting: Ruff. Python 3.11. Node 20.
- Preprocessing baked into serialized scikit-learn pipelines (no train/serve skew); the notebook's saved `best_svm.pkl` is insufficient because it lacks one-hot encoding and Box-Cox.
- Prediction logging to PostgreSQL (SQLAlchemy + Alembic).
- API-key auth via `X-API-Key`, Redis-backed rate limiting, and CORS restricted to the frontend origin.
- Tooling: MLflow, Prometheus, Docker/Compose, Caddy (or Nginx) reverse proxy with auto-HTTPS, Git/GitHub, GitHub Actions.
- C++ is intentionally excluded.
- Free hosting: AWS t3.small free-window VM (compute) + Neon (Postgres + pgvector) + Upstash (Redis) + DagsHub (MLflow) + Cloudflare Pages (frontend) + NVIDIA NIM (LLM + embeddings). NO Oracle Cloud, NO Google Cloud, NO Hugging Face Pro.
- 12-factor environment configuration so identical code runs as a full local Compose stack OR as a VM plus managed services.

### C8. API Contract (prefix `/api/v1`)

- `GET /health` — liveness/readiness.
- `GET /models` — list models, their metrics, and the default.
- `POST /predict` — accepts the 13 raw fields plus optional `model`; returns `{prediction, probability, model, disclaimer}`, where `probability` is the probability of class 1 (disease present) as a float in [0, 1].
- `POST /batch` — accepts a CSV upload; returns a job id.
- `GET /batch/{id}` — returns job status and, when complete, results.
- `POST /explain` — accepts features, a prediction, and an optional free-text `question`; returns grounded educational text, citations, and a disclaimer.
- `GET /predictions` — returns recent prediction logs newest-first (auth required); accepts an optional `limit` query parameter (default 50, maximum 200).
- `GET /metrics` — Prometheus metrics.
- Auth: `X-API-Key` on write/predict endpoints; the reverse proxy injects the key server-side for the SPA proxy path (SPA proxy path guarded by rate limiting; the key protects direct API use).

### C9. Data Model

- `predictions` table: `id`, `created_at`, `model_name`, `input` (JSON), `prediction` (int), `probability` (float), `latency_ms`, `source`. The `input` column is a portable JSON column so tests run on SQLite while runtime uses PostgreSQL.
- `batch_jobs` table: `id`, `status`, `created_at`, `n_rows`, `result_ref`.
- `api_keys` table: `id`, `key_hash` (hashed API key), `label`, `created_at`, `active`. On startup the Security_Layer seeds one key from the `API_KEY` environment variable; the table supports multiple keys for future use.

---

## Requirements

### Requirement 1: Project Foundations and Tooling

**User Story:** As a developer, I want a reproducible, standardized project scaffold with modern tooling, so that the platform builds and runs identically across local and cloud environments.

#### Acceptance Criteria

1. THE Training_Pipeline and Prediction_API SHALL use Python 3.11 as the runtime version.
2. THE Web_UI SHALL use Node 20 as the runtime version.
3. THE platform SHALL use `uv` as the primary Python dependency manager and SHALL define all Python dependencies in a `uv`-compatible project file.
4. WHERE `uv` is unavailable, THE platform SHALL support a `pip`-based fallback for installing Python dependencies.
5. THE platform SHALL configure Ruff for linting and formatting of all Python source files.
6. THE platform SHALL read all environment-specific configuration (database URL, Redis URL, MLflow URI, API keys, NIM credentials, CORS origin) from environment variables following twelve-factor configuration principles.
7. WHEN the same source code is run as a local Compose stack or on the Deployment_Target with managed services, THE platform SHALL require only environment-variable changes and no source-code changes.
8. THE platform SHALL exclude C++ from the technology stack.
9. THE platform repository SHALL provide a `.env.example` file enumerating every required environment variable by name.

### Requirement 2: Preprocessing Transformers

**User Story:** As an ML engineer, I want the exact notebook preprocessing implemented as reusable transformers, so that training and serving share identical data transformations.

#### Acceptance Criteria

1. THE Feature_Encoder SHALL one-hot encode only `cp`, `restecg`, and `thal` using explicit categories `cp{0,1,2,3}`, `restecg{0,1,2}`, `thal{0,1,2,3}` with `drop='first'`.
2. WHEN the Feature_Encoder encodes a single-row input, THE Feature_Encoder SHALL produce the same columns as encoding the full training set.
3. THE Feature_Encoder SHALL leave `sex`, `fbs`, `exang`, `slope`, and `ca` unchanged.
4. THE preprocessing SHALL produce Processed Features in exactly this order: `age, sex, trestbps, chol, fbs, thalach, exang, oldpeak, slope, ca, cp_1, cp_2, cp_3, restecg_1, restecg_2, thal_1, thal_2, thal_3`.
5. THE preprocessing SHALL add 0.001 to `oldpeak` before the Box-Cox transformation.
6. WHEN the BoxCox_Transformer is fit, THE BoxCox_Transformer SHALL learn Box-Cox lambda parameters for `age`, `trestbps`, `chol`, `thalach`, and `oldpeak` from the training data only.
7. WHEN the BoxCox_Transformer transforms any data, THE BoxCox_Transformer SHALL apply the lambda parameters learned during `fit`.
8. THE BoxCox_Transformer SHALL persist its learned lambda parameters when serialized inside a Serving_Pipeline.
9. THE preprocessing SHALL NOT apply a global `StandardScaler` to any feature outside the KNN and SVM pipelines.

### Requirement 3: Model Training and Hyperparameter Tuning

**User Story:** As an ML engineer, I want the four models trained and tuned with the verified configuration, so that reproduced results match the notebook's benchmarks.

#### Acceptance Criteria

1. WHEN the Training_Pipeline loads `heart.csv`, THE Training_Pipeline SHALL confirm the dataset contains 303 rows, 14 columns, and 0 null values.
2. THE Training_Pipeline SHALL split the data using `train_test_split(test_size=0.2, random_state=0, stratify=y)` producing 242 training rows and 61 test rows.
3. THE Training_Pipeline SHALL tune hyperparameters using `GridSearchCV` with `scoring='recall'`, `n_jobs=-1`, and `StratifiedKFold(n_splits=3, shuffle=True, random_state=0)`.
4. THE Training_Pipeline SHALL train a Decision Tree using `DecisionTreeClassifier(random_state=0)` over the grid `{criterion:[gini,entropy], max_depth:[2,3], min_samples_split:[2,3,4], min_samples_leaf:[1,2]}`.
5. THE Training_Pipeline SHALL train a Random Forest using `RandomForestClassifier(random_state=0)` over the grid `{n_estimators:[10,30,50,70,100], criterion:[gini,entropy], max_depth:[2,3,4], min_samples_split:[2,3,4,5], min_samples_leaf:[1,2,3], bootstrap:[True,False]}`.
6. THE Training_Pipeline SHALL train a KNN model using `Pipeline([StandardScaler, KNeighborsClassifier()])` over the grid `{knn__n_neighbors: 1..11, knn__weights:[uniform,distance], knn__p:[1,2]}`.
7. THE Training_Pipeline SHALL train an SVM model using `Pipeline([StandardScaler, SVC(probability=True)])` over the grid `{svm__C:[0.0011,0.005,0.01,0.05,0.1,1,10,20], svm__kernel:[linear,rbf,poly], svm__gamma:[scale,auto,0.1,0.5,1,5], svm__degree:[2,3,4]}`.
8. WHEN each model is tuned, THE Training_Pipeline SHALL record the resulting `best_estimator_` and `best_params_`.
9. WHEN training completes, THE Training_Pipeline SHALL compute test-set accuracy and per-class precision, recall, and F1 for each model.
10. IF a reproduced model's test-set accuracy or class-1 recall deviates by more than 0.03 (absolute) from the corresponding locked value in Constraint C5, THEN THE Training_Pipeline SHALL surface the deviation as a failure signal.
11. THE platform SHALL pin the scikit-learn version in the project dependencies so that reproduced accuracy and recall remain within the tolerance defined in Requirement 3.10.

### Requirement 4: Experiment Tracking and Model Registry

**User Story:** As an ML engineer, I want every training run tracked and models registered, so that I can compare experiments and serve a designated Production model.

#### Acceptance Criteria

1. WHEN the Training_Pipeline trains models, THE Training_Pipeline SHALL log parameters, metrics, and artifacts for each model as an MLflow run in the MLflow_Registry.
2. THE Training_Pipeline SHALL generate evaluation plots including a confusion matrix, an ROC curve, and a recall comparison across the four models.
3. WHEN evaluation plots are generated, THE Training_Pipeline SHALL log the plots as artifacts to the MLflow_Registry.
4. WHEN training completes, THE Training_Pipeline SHALL register each trained model as a version in the MLflow_Registry.
5. THE Training_Pipeline SHALL mark a Production Model in the MLflow_Registry, defaulting to Random Forest.
6. THE Inference_Service SHALL load the model marked as the Production Model from the MLflow_Registry.

### Requirement 5: Serialized Serving Pipelines and Train/Serve Parity

**User Story:** As an ML engineer, I want all preprocessing baked into each serialized pipeline, so that raw input can be served without train/serve skew.

#### Acceptance Criteria

1. THE Training_Pipeline SHALL serialize, for each of the four models, a Serving_Pipeline that bakes in the Feature_Encoder, the `oldpeak` offset, and the BoxCox_Transformer.
2. WHERE a Serving_Pipeline is for the KNN or SVM model, THE Serving_Pipeline SHALL include a `StandardScaler` before the classifier.
3. WHEN a Serving_Pipeline receives a single raw 13-field input, THE Serving_Pipeline SHALL produce the 18-column Processed Feature vector in the order defined in Requirement 2.4.
4. WHEN the same raw input is submitted to a Serving_Pipeline at serving time and to the equivalent training transformation, THE Serving_Pipeline SHALL produce identical Processed Features.
5. THE platform SHALL NOT rely on the notebook's `best_svm.pkl` for serving, because it lacks one-hot encoding and Box-Cox transformation.

### Requirement 6: Inference Service and Model Selection

**User Story:** As an API consumer, I want to choose which trained model makes a prediction, so that I can compare balanced and recall-first behavior.

#### Acceptance Criteria

1. THE Inference_Service SHALL support the model identifiers `decision_tree`, `random_forest`, `knn`, and `svm`.
2. WHEN a prediction request omits the model identifier, THE Inference_Service SHALL use `random_forest` as the default model.
3. WHEN a prediction request specifies a supported model identifier, THE Inference_Service SHALL produce the prediction using the corresponding Serving_Pipeline.
4. WHEN the Inference_Service produces a prediction, THE Inference_Service SHALL return a class label (0 or 1) and a probability.
5. IF a prediction request specifies a model identifier that is not in the supported set, THEN THE Prediction_API SHALL reject the request with a validation error.

### Requirement 7: FastAPI Service Foundation

**User Story:** As an API consumer, I want health and model-catalog endpoints, so that I can verify service readiness and discover available models.

#### Acceptance Criteria

1. THE Prediction_API SHALL expose all endpoints under the `/api/v1` prefix.
2. WHEN a client requests `GET /api/v1/health`, THE Prediction_API SHALL return a success status describing service liveness and readiness.
3. WHEN a client requests `GET /api/v1/models`, THE Prediction_API SHALL return the list of available models, each model's test metrics, and the default model identifier.
4. THE `GET /api/v1/health` and `GET /api/v1/models` endpoints SHALL be accessible without an API key.

### Requirement 8: Input Validation

**User Story:** As an API consumer, I want strict input validation, so that malformed or out-of-range payloads are rejected before inference.

#### Acceptance Criteria

1. THE Input_Validator SHALL define a Pydantic v2 `HeartInput` schema containing the 13 raw fields with the types and ranges defined in Constraint C2.
2. THE Input_Validator SHALL accept an optional `model` field constrained to the set `{decision_tree, random_forest, knn, svm}`.
3. THE Input_Validator SHALL provide an example payload in the schema.
4. IF a request field is missing, out of its valid range, or of the wrong type, THEN THE Prediction_API SHALL reject the request with a descriptive validation error and SHALL NOT run inference.
5. WHEN the Input_Validator validates `oldpeak`, THE Input_Validator SHALL accept values greater than or equal to 0.
6. WHEN the Input_Validator validates `age`, THE Input_Validator SHALL accept integers from 1 to 120 inclusive.

### Requirement 9: Prediction Endpoint

**User Story:** As an API consumer, I want a single-prediction endpoint, so that I can classify one patient record and receive a probability and disclaimer.

#### Acceptance Criteria

1. WHEN a client submits a valid payload to `POST /api/v1/predict`, THE Prediction_API SHALL return a response body containing `prediction`, `probability`, `model`, and `disclaimer`.
2. WHEN the Prediction_API returns a prediction response, THE Prediction_API SHALL set `model` to the identifier of the model that produced the prediction.
3. THE Prediction_API SHALL attach the Disclaimer to every prediction response.
4. WHEN the Prediction_API processes a prediction, THE Prediction_API SHALL measure the inference latency in milliseconds.
5. WHEN the Prediction_API returns a prediction response, THE `probability` field SHALL be the probability of class 1 (disease present) expressed as a float in the inclusive range [0, 1].

### Requirement 10: Prediction Persistence

**User Story:** As an operator, I want every prediction logged, so that I can audit recent activity and monitor usage.

#### Acceptance Criteria

1. THE Persistence_Layer SHALL define a `predictions` table with columns `id`, `created_at`, `model_name`, `input` (JSON), `prediction` (int), `probability` (float), `latency_ms`, and `source`.
2. WHEN the Prediction_API completes a single prediction, THE Persistence_Layer SHALL insert a corresponding row into the `predictions` table.
3. THE Persistence_Layer SHALL store the `input` field using a portable JSON column type so that tests run on SQLite while runtime uses PostgreSQL.
4. THE Persistence_Layer SHALL manage schema changes through Alembic migrations.
5. WHEN a client requests `GET /api/v1/predictions` with a valid API key, THE Prediction_API SHALL return the most recent prediction log entries.
6. IF a client requests `GET /api/v1/predictions` without a valid API key, THEN THE Security_Layer SHALL reject the request.
7. WHEN the Prediction_API returns entries from `GET /api/v1/predictions`, THE Prediction_API SHALL order the entries newest-first by `created_at`.
8. THE `GET /api/v1/predictions` endpoint SHALL accept an optional `limit` query parameter that defaults to 50.
9. IF the `limit` query parameter is greater than 200, THEN THE Prediction_API SHALL clamp the number of returned entries to 200.

### Requirement 11: Security and Access Control

**User Story:** As an operator, I want authentication and origin controls, so that write and prediction endpoints are protected from unauthorized use.

#### Acceptance Criteria

1. THE Security_Layer SHALL require a valid `X-API-Key` header on prediction and write endpoints (`POST /api/v1/predict`, `POST /api/v1/batch`, `POST /api/v1/explain`, `GET /api/v1/predictions`).
2. IF a protected request has a missing or invalid `X-API-Key`, THEN THE Security_Layer SHALL reject the request with an authentication error.
3. THE Security_Layer SHALL restrict CORS to the configured frontend origin.
4. WHEN the Web_UI calls the API through the reverse-proxy SPA path, THE Reverse_Proxy SHALL inject the API key server-side so it is not exposed to the browser.
5. THE Persistence_Layer SHALL store API keys for validation by the Security_Layer.
6. WHEN the platform starts, THE Security_Layer SHALL seed a single API key from the `API_KEY` environment variable into the `api_keys` table.
7. THE `api_keys` table SHALL support storing multiple API keys so additional keys can be added in the future.

### Requirement 12: Rate Limiting and Caching

**User Story:** As an operator, I want rate limiting and caching, so that the service resists abuse and avoids redundant work.

#### Acceptance Criteria

1. THE Rate_Limiter SHALL use Redis to track request counts per client.
2. IF a client exceeds the configured request-rate threshold, THEN THE Rate_Limiter SHALL reject further requests with a rate-limit error until the window resets.
3. THE Reverse_Proxy SPA proxy path SHALL be guarded by rate limiting.
4. THE Cache SHALL use Redis to store model metadata and explanation results.
5. WHEN a cached model-metadata or explanation entry exists and is valid, THE Cache SHALL return the cached value instead of recomputing it.
6. THE Rate_Limiter SHALL default to 60 requests per minute per API key, configurable via the `RATE_LIMIT_PER_KEY_PER_MIN` environment variable.
7. THE Rate_Limiter SHALL default to 30 requests per minute per client IP address on the Reverse_Proxy SPA proxy path, configurable via the `RATE_LIMIT_PER_IP_PER_MIN` environment variable.
8. IF a client exceeds the applicable per-API-key or per-IP request-rate limit, THEN THE Rate_Limiter SHALL reject the request with HTTP status code 429 until the one-minute window resets.

### Requirement 13: Asynchronous Batch Prediction

**User Story:** As an API consumer, I want to upload a CSV for bulk scoring, so that I can classify many records without blocking on a single request.

#### Acceptance Criteria

1. WHEN a client uploads a CSV file to `POST /api/v1/batch`, THE Batch_Service SHALL create an asynchronous job and THE Prediction_API SHALL return a job id.
2. THE Batch_Service SHALL use Celery with Redis as the broker and result backend.
3. THE Persistence_Layer SHALL define a `batch_jobs` table with columns `id`, `status`, `created_at`, `n_rows`, and `result_ref`.
4. WHILE a batch job is processing, THE Prediction_API SHALL report the job status as pending or running when queried.
5. WHEN a client requests `GET /api/v1/batch/{id}` for a completed job, THE Prediction_API SHALL return the job status and the prediction results.
6. IF an uploaded CSV is malformed or contains rows that fail validation, THEN THE Batch_Service SHALL record the job as failed with an error description.
7. IF an uploaded CSV file exceeds the maximum upload size (default 5 MB / 5,242,880 bytes, configurable via the `BATCH_MAX_UPLOAD_BYTES` environment variable), THEN THE Prediction_API SHALL reject the request with HTTP status code 413, return a descriptive validation error, and SHALL NOT enqueue a batch job.
8. IF an uploaded CSV file contains more than the maximum number of data rows (default 10,000 rows, configurable via the `BATCH_MAX_ROWS` environment variable), THEN THE Prediction_API SHALL reject the request with HTTP status code 422, return a descriptive validation error, and SHALL NOT enqueue a batch job.

### Requirement 14: Scheduled Retraining and Hot-Swap

**User Story:** As an operator, I want models retrained on a schedule and swapped in automatically, so that the served model stays current without manual intervention.

#### Acceptance Criteria

1. THE Retraining_Scheduler SHALL use Celery Beat to trigger the Training_Pipeline on a configured schedule.
2. WHEN a scheduled retraining run completes, THE Retraining_Scheduler SHALL register the newly trained models in the MLflow_Registry.
3. WHEN a new model version is promoted to Production Model in the MLflow_Registry, THE Inference_Service SHALL begin serving the new model version within one model-cache time-to-live window without requiring a service restart.
4. IF a scheduled retraining run fails, THEN THE Retraining_Scheduler SHALL leave the currently served Production Model unchanged.
5. THE Retraining_Scheduler SHALL default to a weekly retraining schedule of Sunday at 03:00 UTC, configurable via the `RETRAIN_CRON` environment variable using cron syntax.
6. THE Inference_Service SHALL cache the current Production Model version with a time-to-live of 60 seconds, configurable via the `MODEL_CACHE_TTL_SECONDS` environment variable, and WHEN the registry's Production version changes, THE Inference_Service SHALL reload the new version within one time-to-live window.

### Requirement 15: RAG Knowledge Base Ingestion

**User Story:** As a developer, I want educational heart-health content embedded into a vector store, so that explanations can be grounded in retrievable sources.

#### Acceptance Criteria

1. THE Knowledge_Base SHALL store embedded educational passages in ChromaDB for local runs and in Neon pgvector for online runs.
2. WHEN the ingestion process runs, THE RAG_Service SHALL generate embeddings using NVIDIA NIM and store them with source metadata for citation.
3. WHEN the RAG_Service receives a query, THE RAG_Service SHALL retrieve the most relevant passages from the Knowledge_Base by vector similarity.
4. THE RAG_Service SHALL return source citations alongside retrieved passages.
5. THE Knowledge_Base SHALL be populated exclusively from authored educational Markdown documents committed in the repository, comprising a clinical-feature glossary and general, non-personalized cardiovascular risk-factor education.
6. THE ingestion process SHALL source content only from the repository's committed Markdown documents and SHALL NOT retrieve or scrape content from external websites.

### Requirement 16: Guardrailed Educational Explanation

**User Story:** As a user, I want an educational explanation of a prediction, so that I can understand contributing factors without receiving medical advice.

#### Acceptance Criteria

1. WHEN a client submits features, a prediction, and an optional free-text `question` to `POST /api/v1/explain`, THE Explain_Service SHALL return educational text grounded in Knowledge_Base passages, source citations, and the Disclaimer.
2. THE Explain_Service SHALL orchestrate retrieval and generation using LangChain and LangGraph with NVIDIA NIM as the language model.
3. IF the `question` asks for a diagnosis, treatment, or personalized medical advice, THEN THE Explain_Service SHALL refuse and SHALL return an educational response with the Disclaimer instead.
4. THE Explain_Service SHALL ground generated explanations in retrieved Knowledge_Base content rather than unsourced generation.
5. IF the `NIM_API_KEY` environment variable is unset, THEN THE Explain_Service SHALL degrade gracefully by returning an "unavailable" response so the rest of the platform continues to operate.
6. THE Explain_Service SHALL attach the Disclaimer to every explanation response, including refusal and unavailable responses.
7. WHEN a request to `POST /api/v1/explain` includes a `question`, THE Explain_Service SHALL screen the `question` through its guardrail before generating a response.
8. WHEN a request to `POST /api/v1/explain` omits the `question`, THE Explain_Service SHALL return an educational explanation of the prediction's contributing factors.

### Requirement 17: Educational Disclaimer

**User Story:** As a stakeholder, I want a consistent educational disclaimer everywhere, so that no output is mistaken for medical advice.

#### Acceptance Criteria

1. THE Prediction_API SHALL attach the Disclaimer to every prediction, batch, and explanation response.
2. THE Web_UI SHALL display the Disclaimer on every surface that shows a prediction or explanation.
3. THE platform documentation SHALL state that the platform is an educational, portfolio-grade project and not a certified medical device.

### Requirement 18: Observability and Metrics

**User Story:** As an operator, I want metrics and health information, so that I can monitor the service in production.

#### Acceptance Criteria

1. WHEN a client requests `GET /api/v1/metrics`, THE Observability_Layer SHALL return metrics in Prometheus exposition format.
2. THE Observability_Layer SHALL expose request counts, request latencies, and prediction counts as metrics.
3. THE Prediction_API SHALL emit structured logs for prediction, batch, and explanation requests.

### Requirement 19: Frontend Web Application

**User Story:** As a user, I want a web interface, so that I can enter a record, choose a model, view predictions, run batch jobs, and read explanations.

#### Acceptance Criteria

1. THE Web_UI SHALL be built with React 19, TypeScript, Vite, TanStack Query, TanStack Router, Tailwind v4, and shadcn/ui.
2. THE Web_UI SHALL provide a form for the 13 raw input fields with client-side validation matching the ranges in Constraint C2.
3. THE Web_UI SHALL allow the user to select any of the four models and SHALL default to Random Forest.
4. WHEN a user submits the prediction form, THE Web_UI SHALL display the returned prediction, probability, model, and Disclaimer.
5. THE Web_UI SHALL provide a CSV upload control that starts a batch job and displays job status and results.
6. THE Web_UI SHALL provide a control to request an educational explanation and SHALL display the grounded text, citations, and Disclaimer.
7. THE Web_UI SHALL state that SVM trades precision (more false positives) for higher recall on the disease class.

### Requirement 20: Containerization and Reverse Proxy

**User Story:** As a developer, I want each service containerized behind a reverse proxy, so that the platform deploys consistently with HTTPS.

#### Acceptance Criteria

1. THE platform SHALL provide a Dockerfile for the Prediction_API backend.
2. THE platform SHALL provide a Dockerfile for the Web_UI frontend.
3. THE Reverse_Proxy SHALL route external traffic to the Web_UI and the Prediction_API.
4. WHEN the platform is deployed online, THE Reverse_Proxy SHALL provision and renew HTTPS certificates automatically.

### Requirement 21: Local Docker Compose Milestone

**User Story:** As a developer, I want the full stack to run locally with one command, so that I can develop and demo without external services.

#### Acceptance Criteria

1. WHEN a developer runs `docker compose up`, THE Compose_Stack SHALL start the Prediction_API, Web_UI, PostgreSQL, Redis, Celery worker, Celery Beat, MLflow, and Reverse_Proxy.
2. WHEN the Compose_Stack is running, THE Reverse_Proxy SHALL serve the Web_UI.
3. WHEN the Compose_Stack is running, THE platform SHALL complete a single prediction end-to-end using the default Random Forest model and a selected model.
4. WHEN the Compose_Stack is running, THE platform SHALL complete a batch CSV job end-to-end.
5. WHEN the Compose_Stack is running and a NIM key is configured, THE platform SHALL complete a guardrailed explanation end-to-end.
6. WHEN a prediction is made in the Compose_Stack, THE Persistence_Layer SHALL log it to PostgreSQL and THE Training_Pipeline runs SHALL appear in MLflow.

### Requirement 22: Automated Testing

**User Story:** As a developer, I want a comprehensive automated test suite, so that correctness is verified before merge and deployment.

#### Acceptance Criteria

1. THE platform SHALL provide a Pytest test suite covering preprocessing transformers, the Inference_Service, API endpoints, Celery tasks, and the RAG/Explain flow.
2. THE platform SHALL use Hypothesis for property-based tests of preprocessing and inference behavior.
3. THE test suite SHALL run against SQLite using the portable JSON column so database tests require no PostgreSQL server.
4. WHEN the test suite runs, THE platform SHALL verify train/serve parity of Processed Features for generated raw inputs.
5. THE test suite SHALL verify that the Explain_Service refuses diagnosis, treatment, and personalized-advice requests and always attaches the Disclaimer.

### Requirement 23: Continuous Integration and Delivery

**User Story:** As a developer, I want CI/CD automation, so that linting and tests gate every change and the repository stays green.

#### Acceptance Criteria

1. WHEN a change is pushed or a pull request is opened, THE CI_Pipeline SHALL run Ruff linting and the full Pytest suite via GitHub Actions.
2. IF Ruff linting or any test fails, THEN THE CI_Pipeline SHALL report the workflow as failed.
3. THE platform SHALL be maintained in a fresh repository and pushed to the remote `https://github.com/MAXIKARTIK/HEART-SVM-KNN-DT-RF`.

### Requirement 24: Managed Service Provisioning and Online Deployment

**User Story:** As an operator, I want the platform deployed online for free with cost controls, so that a public demo runs without incurring charges.

#### Acceptance Criteria

1. THE platform SHALL connect to Neon (PostgreSQL + pgvector), Upstash (Redis), DagsHub (MLflow), and NVIDIA NIM (LLM + embeddings) as managed free services in the online configuration.
2. THE platform SHALL host the Prediction_API on an AWS free-window t3.small VM and the Web_UI on Cloudflare Pages.
3. WHEN the Online Milestone is reached, THE public Cloudflare Pages URL SHALL reach the AWS-hosted Prediction_API and complete a prediction end-to-end.
4. WHERE the `NIM_API_KEY` is configured online, THE platform SHALL complete a guardrailed explanation end-to-end.
5. THE Cost_Controls SHALL include an AWS budget with a $0 alert threshold and an end-of-free-window shutdown reminder.
6. THE platform SHALL NOT depend on Oracle Cloud, Google Cloud, or Hugging Face Pro.

### Requirement 25: Documentation

**User Story:** As a reviewer, I want complete documentation, so that I can understand, run, and evaluate the platform.

#### Acceptance Criteria

1. THE repository SHALL include a README describing the architecture, the four models, the recall-first SVM tradeoff, and the local and online run instructions.
2. THE README SHALL display the evaluation plots (confusion matrix, ROC curve, recall comparison) produced by the Training_Pipeline.
3. THE README SHALL state the educational, not-medical-advice disclaimer prominently.
4. THE README SHALL document every required environment variable and the mapping from each stack component to its role.

---

## Definition of Done

### Requirement 26: End-to-End Acceptance (Local and Online Milestones)

**User Story:** As a project owner, I want defined completion milestones, so that I can confirm the platform is genuinely done.

#### Acceptance Criteria

1. WHEN the Local Milestone is evaluated, THE platform SHALL serve the SPA via `docker compose up`, complete a prediction (Random Forest default plus model selection), complete a batch CSV job, and complete a guardrailed explanation, with predictions logged to PostgreSQL and runs recorded in MLflow.
2. WHEN the Local Milestone is evaluated, THE test suite and Ruff SHALL pass and THE GitHub Actions workflow SHALL be green.
3. WHEN the Online Milestone is evaluated, THE public Cloudflare Pages URL SHALL reach the AWS VM API end-to-end, including explanation when the NIM key is set, with managed free services connected.
4. WHEN the Online Milestone is evaluated, THE AWS Cost_Controls SHALL be in place and THE repository SHALL be pushed to `HEART-SVM-KNN-DT-RF` with a complete README.
