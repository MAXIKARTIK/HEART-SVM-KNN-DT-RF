# Multi-stage: build the SPA with Node, then serve it with Caddy (static + /api proxy).
FROM node:20-alpine AS build
WORKDIR /app
COPY frontend/package.json ./
COPY frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

FROM caddy:2-alpine
COPY frontend/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /app/dist /srv
EXPOSE 80
