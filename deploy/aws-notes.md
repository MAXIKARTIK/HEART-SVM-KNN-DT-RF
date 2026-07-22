# Online Deployment & Cost Controls (AWS free window + managed free services)

This platform runs online for free using an AWS free-window `t3.small` VM for compute plus
perpetual-free managed services. The application images are identical to local; only environment
variables change (twelve-factor). **Cloud provisioning is a manual operator step — the artifacts
here (compose file, Caddyfile, this doc) are what enable it.**

## Managed services (Requirement 24.1, 24.6)
- **Neon** — PostgreSQL + pgvector. Set `DATABASE_URL=postgresql+psycopg://…?sslmode=require`.
- **Upstash** — Redis. Set `REDIS_URL=rediss://default:<token>@<host>:<port>`.
- **DagsHub** — MLflow tracking/registry. Set `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
  `MLFLOW_TRACKING_PASSWORD`.
- **NVIDIA NIM** — LLM + embeddings. Set `NIM_API_KEY` (leave empty to disable /explain).
- **Cloudflare Pages** — hosts the SPA. Build `frontend/` with `VITE_API_BASE=https://<api-domain>/api/v1`.
- Do **not** use Oracle Cloud, Google Cloud, or Hugging Face Pro (Requirement 24.6).

## VM bring-up (AWS `t3.small`, ~6-month credit window, Requirement 24.2)
1. Launch a `t3.small` (2 GB) instance within the free/credit window; open ports 80 and 443.
2. Install Docker + the Docker Compose plugin.
3. Point a DNS A record (`DOMAIN`, e.g. `api.example.com`) at the VM's public IP.
4. Copy `deploy/.env.online.example` → `deploy/.env` and fill it in (managed-service URLs,
   `API_KEY`, `CORS_ORIGIN` = your Pages URL, `DOMAIN`, and `NIM_API_KEY`).
5. **One command:** `bash deploy/bootstrap.sh`
   This builds and starts API + worker + beat + Caddy (auto-HTTPS via Let's Encrypt), trains
   once (registers all four models in DagsHub MLflow and promotes Random Forest to Production),
   and ingests the knowledge base into embedded ChromaDB so `/explain` uses **vector similarity**
   retrieval (Requirement 15.2-15.3). Migrations run automatically on API start.

   Manual equivalent:
   ```bash
   docker compose --env-file deploy/.env -f deploy/docker-compose.online.yml up -d --build
   docker compose --env-file deploy/.env -f deploy/docker-compose.online.yml run --rm worker python -m app.ml.train
   docker compose --env-file deploy/.env -f deploy/docker-compose.online.yml run --rm worker python -m app.rag.ingest
   ```

Knowledge base uses **embedded ChromaDB on the VM** (`KB_BACKEND=chroma`, shared `/data/chroma`
volume between API and worker). Without a `NIM_API_KEY`, retrieval degrades to keyword matching
over the same committed KB and `/explain` returns an "unavailable" response — no feature crashes.

## Cost controls (Requirement 24.5)
- **AWS Budgets:** create a budget with a **$0 actual-spend alert threshold** and an email
  notification, so any charge triggers an immediate alert.
- **End-of-free-window shutdown reminder:** set a calendar reminder for the free-window end date
  to stop/terminate the instance. Prefer **stop** to preserve volumes; **terminate** to guarantee
  no further charges. Optionally add an EventBridge rule to stop the instance on a schedule.
- Managed free tiers (Neon/Upstash/DagsHub/Cloudflare) have no VM cost; monitor their dashboards.

## Online milestone check (Requirement 26.3, 26.4)
1. Open the public Cloudflare Pages URL; submit a prediction — it reaches the AWS VM API and
   returns a result end-to-end.
2. With `NIM_API_KEY` set, request an explanation and confirm a grounded, guardrailed response.
3. Confirm managed services are connected (MLflow runs visible on DagsHub; predictions persisted
   in Neon).
4. Confirm the AWS budget alert and the shutdown reminder are in place.
