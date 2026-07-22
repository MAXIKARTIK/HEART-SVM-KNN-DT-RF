#!/usr/bin/env bash
# One-command online bring-up for the AWS t3.small VM.
# Prereqs: Docker + Compose installed; deploy/.env filled from deploy/.env.online.example;
# DNS A record for $DOMAIN pointing at this VM; ports 80/443 open.
set -euo pipefail

cd "$(dirname "$0")/.."  # repo root (build context)

ENV_FILE="deploy/.env"
COMPOSE="docker compose --env-file ${ENV_FILE} -f deploy/docker-compose.online.yml"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "ERROR: ${ENV_FILE} not found. Copy deploy/.env.online.example -> ${ENV_FILE} and fill it in."
  exit 1
fi

echo "==> Building and starting API + worker + beat + Caddy (auto-HTTPS)…"
${COMPOSE} up -d --build

echo "==> Training once (registers models in DagsHub MLflow, promotes Random Forest)…"
${COMPOSE} run --rm worker python -m app.ml.train

echo "==> Ingesting the knowledge base into embedded ChromaDB (vector retrieval)…"
${COMPOSE} run --rm worker python -m app.rag.ingest

# shellcheck disable=SC1091
DOMAIN_VALUE="$(grep -E '^DOMAIN=' "${ENV_FILE}" | cut -d= -f2-)"
echo "==> Done. Verify: https://${DOMAIN_VALUE}/api/v1/health"
echo "    Point Cloudflare Pages (VITE_API_BASE=https://${DOMAIN_VALUE}/api/v1) at this API."
