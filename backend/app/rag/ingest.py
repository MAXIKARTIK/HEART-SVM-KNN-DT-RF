"""Knowledge-base ingestion (Requirement 15.1-15.2, 15.5-15.6).

Sources content ONLY from the committed Markdown documents in ``kb/`` (no web scraping). When
the RAG extras (ChromaDB + NIM embeddings) are installed and a NIM key is configured, passages
are embedded and written to the configured vector store; otherwise ingestion just reports the
chunk count and the keyword retriever is used at query time.
"""

from __future__ import annotations

import logging

from app.core.config import get_settings
from app.rag.retriever import Passage, load_passages

logger = logging.getLogger(__name__)


def chunk_documents(docs_path: str | None = None) -> list[Passage]:
    """Load and chunk the repo Markdown KB into passages."""
    return load_passages(docs_path)


def _embed_and_store(passages: list[Passage]) -> bool:
    """Embed passages via NIM and store in ChromaDB / pgvector. Guarded; returns success."""
    settings = get_settings()
    if not settings.nim_api_key:
        logger.info("NIM_API_KEY unset; skipping vector embedding (keyword retriever will be used)")
        return False
    try:
        import chromadb
        from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
    except Exception:  # noqa: BLE001
        logger.info("RAG extras not installed; skipping vector embedding")
        return False

    embeddings = NVIDIAEmbeddings(model=settings.nim_embed_model, api_key=settings.nim_api_key)
    client = chromadb.PersistentClient(path=settings.chroma_path)
    collection = client.get_or_create_collection("heart-kb")
    vectors = embeddings.embed_documents([p.text for p in passages])
    collection.upsert(
        ids=[f"{p.source}-{i}" for i, p in enumerate(passages)],
        embeddings=vectors,
        documents=[p.text for p in passages],
        metadatas=[{"source": p.source} for p in passages],
    )
    return True


def ingest(docs_path: str | None = None) -> dict:
    """Ingest the KB; return a summary (chunk count, sources, whether vectors were stored)."""
    passages = chunk_documents(docs_path)
    stored = _embed_and_store(passages)
    return {
        "chunks": len(passages),
        "sources": sorted({p.source for p in passages}),
        "vector_store": stored,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Ingestion summary: %s", ingest())
