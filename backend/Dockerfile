# Shared backend image for the API, Celery worker, and Celery Beat (command differs per service).
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HEART_CSV_PATH=/app/data/heart.csv \
    KB_DOCS_PATH=/app/kb \
    CHROMA_PATH=/data/chroma

WORKDIR /app

RUN pip install --no-cache-dir uv

# Install dependencies first (better layer caching). Full runtime extras included.
COPY backend/pyproject.toml backend/README.md ./
COPY backend/app ./app
RUN uv pip install --system --no-cache ".[tracking,rag,postgres]"

COPY backend/alembic ./alembic
COPY backend/alembic.ini ./
COPY data ./data
COPY kb ./kb

EXPOSE 8000

# Default command runs the API; worker/beat override this in compose.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
