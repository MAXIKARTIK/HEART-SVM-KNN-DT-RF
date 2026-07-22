# Heart Disease MLOps Platform

> ⚠️ **Educational, portfolio-grade project — NOT a certified medical device.** It does not
> provide medical advice, diagnosis, or treatment. Every prediction and explanation carries this
> disclaimer. For any personal health question, consult a qualified healthcare professional.

A full-stack MLOps platform that turns a completed heart-disease classification notebook into a
deployed system: reproducible training with experiment tracking, a FastAPI inference service that
reproduces the notebook's preprocessing exactly (no train/serve skew), asynchronous batch scoring,
scheduled retraining with hot-swap, a guardrailed retrieval-augmented (RAG) explanation feature, a
React frontend, an automated test suite, and CI. It runs locally via Docker Compose and online for
free on an AWS free-window VM plus perpetual-free managed services.

## Models and the recall-first SVM tradeoff

Four classifiers are trained and tuned with a verified configuration (GridSearchCV, recall-scored,
stratified 3-fold):

| Model | Test accuracy | Precision (disease) | Recall (disease) | F1 (disease) |
|---|---|---|---|---|
| Decision Tree | ≈0.79 | 0.78 | 0.85 | 0.81 |
| **Random Forest (default)** | ≈0.84 | 0.83 | 0.88 | 0.85 |
| KNN | ≈0.84 | 0.85 | 0.85 | 0.85 |
| SVM (recall-first) | ≈0.79 | 0.73 | **0.97** | 0.83 |

**Random Forest** is the default served model for balanced performance. All four are selectable
per request. **SVM** is exposed for a recall-first story: it trades precision (more false
positives) for the highest recall on the disease class. The reproduced metrics are verified to
stay within ±0.03 of these locked values (scikit-learn is pinned).

## Architecture

- **Backend** — FastAPI + Pydantic v2. Preprocessing (one-hot with explicit categories, an
  `oldpeak` offset, and per-feature Box-Cox) is baked into each serialized scikit-learn
  `Pipeline`, so raw single-row input is served with no train/serve skew.
- **Experiment tracking / registry** — MLflow (local server in Compose; DagsHub online).
- **Async** — Celery (Redis broker) for batch scoring and Celery Beat for scheduled retraining.
  A newly promoted Production model is hot-swapped in within the inference cache TTL, no restart.
- **RAG explanation** — LangChain + LangGraph + NVIDIA NIM, grounded in a small, repo-committed
  educational knowledge base, behind a guardrail that refuses diagnosis/treatment/advice.
- **Persistence** — SQLAlchemy + Alembic on PostgreSQL (SQLite in tests via a portable JSON type).
- **Frontend** — React 19 + TypeScript + Vite + TanStack Query/Router + Tailwind v4 + shadcn-style UI.
- **Edge** — Caddy reverse proxy (auto-HTTPS online) serves the SPA and injects the API key
  server-side so it never reaches the browser.
- **Observability** — Prometheus metrics (`/api/v1/metrics`) and structured JSON logs.

### Evaluation plots

Training writes a confusion matrix, ROC curves, and a recall-comparison chart to
`backend/artifacts/plots/` and logs them to MLflow. Generate them by running training (below).

## API (prefix `/api/v1`)

| Endpoint | Auth | Purpose |
|---|---|---|
| `GET /health` | public | liveness/readiness |
| `GET /models` | public | model list, metrics, default |
| `POST /predict` | key | single prediction (`prediction`, `probability`, `model`, `disclaimer`) |
| `POST /batch` | key | upload CSV → job id (async) |
| `GET /batch/{id}` | key | job status + results |
| `POST /explain` | key | guardrailed educational explanation + citations |
| `GET /predictions` | key | recent prediction logs (newest-first, `limit` default 50, max 200) |
| `GET /metrics` | public | Prometheus metrics |

`probability` is P(class 1 / disease present) as a float in [0, 1].

## Run locally (Docker Compose)

```bash
docker compose -f deploy/docker-compose.yml up --build
```

This starts PostgreSQL, Redis, MLflow, ChromaDB, a one-shot trainer (trains + registers models,
promotes Random Forest), the API, a Celery worker and Beat, and the Caddy-served SPA. Then open
<http://localhost:8080>. Set `NIM_API_KEY` in your environment to enable the Explain feature.

## Run online (free)

The same images run on an AWS free-window `t3.small` VM wired to Neon (Postgres+pgvector), Upstash
(Redis), DagsHub (MLflow), and NVIDIA NIM, with the SPA on Cloudflare Pages — configured entirely
through environment variables. See [`deploy/aws-notes.md`](deploy/aws-notes.md) for VM bring-up,
managed-service setup, the AWS `$0` budget alert, and the end-of-free-window shutdown reminder.

## Development

```bash
# Backend (Python 3.11 via uv)
cd backend
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python ".[dev]"
.venv/bin/ruff check .
.venv/bin/pytest -m "not slow"      # fast lane
.venv/bin/pytest -m slow            # reproducibility (slower)
.venv/bin/python -m app.ml.train    # train, register, write artifacts/plots + schema.json

# Frontend (Node 20)
cd frontend
npm install
npm run typecheck && npm run build
npm run dev                         # proxies /api to http://localhost:8000
```

If `uv` is unavailable, a `pip install -r backend/requirements.txt` fallback is supported.

## Environment variables

All configuration is read from the environment (twelve-factor); see [`.env.example`](.env.example).

| Variable | Role |
|---|---|
| `DATABASE_URL` | SQLAlchemy database URL (Postgres runtime; Neon online) |
| `REDIS_URL` | Celery broker/result backend, rate-limit + cache store (Upstash online) |
| `MLFLOW_TRACKING_URI` / `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD` | MLflow registry (DagsHub online) |
| `MODEL_PROD_STAGE` / `MODEL_CACHE_TTL_SECONDS` | Production stage name; inference cache TTL (hot-swap window) |
| `API_KEY` | seeded (hashed) into `api_keys` on startup; required on write/predict endpoints |
| `CORS_ORIGIN` | allowed frontend origin |
| `RATE_LIMIT_PER_KEY_PER_MIN` / `RATE_LIMIT_PER_IP_PER_MIN` | rate-limit thresholds (60 / 30) |
| `BATCH_MAX_UPLOAD_BYTES` / `BATCH_MAX_ROWS` | batch upload guards (5 MB / 10,000 rows) |
| `RETRAIN_CRON` | retraining schedule (default Sun 03:00 UTC) |
| `KB_BACKEND` / `CHROMA_PATH` / `KB_DOCS_PATH` | knowledge-base backend and paths |
| `NIM_API_KEY` / `NIM_BASE_URL` / `NIM_LLM_MODEL` / `NIM_EMBED_MODEL` | NVIDIA NIM (unset → Explain degrades to "unavailable") |
| `DISCLAIMER_TEXT` | educational disclaimer attached to every response |

## Component → role

| Component | Role |
|---|---|
| `app/ml/preprocessing.py` | Box-Cox / one-hot / offset transformers baked into serving pipelines |
| `app/ml/train.py` | reproducible training, MLflow logging/registration, schema + plots |
| `app/ml/inference.py` | registry-backed inference with TTL cache + hot-swap |
| `app/api/v1/*` | FastAPI endpoints under `/api/v1` |
| `app/tasks/*` | Celery app, batch scoring, scheduled retraining |
| `app/rag/*` | knowledge base, retriever, guardrailed LangGraph Explain service |
| `frontend/` | React SPA (predict, batch, compare, explain) |
| `deploy/` | Compose stacks, VM Caddyfile, AWS notes |

## Testing

Pytest + Hypothesis. Property-based tests verify the ML contract (encoding shape/order,
single-row vs batch parity, train/serve parity, determinism, probability semantics, model
selection, guardrail invariants, prediction-log ordering) with a minimum of 100 examples each; a
slow, opt-in reproducibility test asserts the ±0.03 tolerance. Database tests run on SQLite via the
portable JSON column; NIM/RAG are mocked. CI (GitHub Actions) runs Ruff and the fast Pytest lane on
every push and pull request.

## License

MIT — see [`LICENSE`](LICENSE).
