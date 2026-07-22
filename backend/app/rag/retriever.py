"""RAG retriever (Requirement 15).

Default retriever is a dependency-free keyword-overlap retriever over the committed Markdown
knowledge base, so retrieval + citations work locally without ChromaDB/NIM. A vector-store
retriever (ChromaDB / pgvector + NIM embeddings) is used when those extras are installed.
The knowledge base is sourced ONLY from repo Markdown -- never scraped from the web (15.5-15.6).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.core.config import get_settings


@dataclass
class Passage:
    text: str
    source: str

    def citation(self, max_len: int = 200) -> dict:
        snippet = self.text.strip().replace("\n", " ")
        if len(snippet) > max_len:
            snippet = snippet[:max_len].rstrip() + "..."
        return {"source": self.source, "snippet": snippet}


def _kb_dir() -> Path:
    settings = get_settings()
    candidate = Path(settings.kb_docs_path)
    if candidate.is_absolute() and candidate.exists():
        return candidate
    repo_root = Path(__file__).resolve().parents[3]
    for base in (repo_root / settings.kb_docs_path, repo_root / "kb", candidate):
        if base.exists():
            return base
    return repo_root / "kb"


def load_passages(docs_path: str | Path | None = None) -> list[Passage]:
    """Load and chunk the committed Markdown KB into paragraph-level passages (repo-only)."""
    base = Path(docs_path) if docs_path else _kb_dir()
    passages: list[Passage] = []
    for md_file in sorted(base.glob("*.md")):
        text = md_file.read_text(encoding="utf-8")
        # Chunk by blank-line-separated blocks; keep headed paragraphs together.
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if len(block) >= 40:  # skip trivial fragments
                passages.append(Passage(text=block, source=md_file.name))
    return passages


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class KeywordRetriever:
    """Ranks KB passages by token overlap with the query. No external dependencies."""

    def __init__(self, passages: list[Passage] | None = None):
        self._passages = passages if passages is not None else load_passages()

    def retrieve(self, query: str, k: int = 3) -> list[Passage]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return self._passages[:k]
        scored = [
            (len(query_tokens & _tokenize(p.text)), i, p) for i, p in enumerate(self._passages)
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [p for score, _, p in scored if score > 0][:k] or self._passages[:k]


class RAGService:
    """Retrieves relevant passages and exposes citations (Requirement 15.2-15.4)."""

    def __init__(self, retriever=None):
        self._retriever = retriever if retriever is not None else build_default_retriever()

    def retrieve(self, query: str, k: int = 3) -> list[Passage]:
        return self._retriever.retrieve(query, k=k)

    def citations(self, passages: list[Passage]) -> list[dict]:
        return [p.citation() for p in passages]


class ChromaVectorRetriever:
    """Vector-similarity retrieval over ChromaDB using NVIDIA NIM embeddings (Req 15.2-15.3).

    Falls back to keyword retrieval if the vector store is empty or a query fails, so the
    explanation is always grounded in the committed KB.
    """

    def __init__(self, embeddings=None, collection_name: str = "heart-kb"):
        import chromadb
        from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

        settings = get_settings()
        self._embeddings = embeddings or NVIDIAEmbeddings(
            model=settings.nim_embed_model, api_key=settings.nim_api_key
        )
        client = chromadb.PersistentClient(path=settings.chroma_path)
        self._collection = client.get_or_create_collection(collection_name)
        self._fallback = KeywordRetriever()

    def retrieve(self, query: str, k: int = 3) -> list[Passage]:
        try:
            vector = self._embeddings.embed_query(query)
            result = self._collection.query(query_embeddings=[vector], n_results=k)
            documents = (result.get("documents") or [[]])[0]
            metadatas = (result.get("metadatas") or [[]])[0]
            passages = [
                Passage(text=doc, source=(meta or {}).get("source", "kb"))
                for doc, meta in zip(documents, metadatas, strict=False)
            ]
            if passages:
                return passages
        except Exception:  # noqa: BLE001 - degrade to keyword retrieval
            pass
        return self._fallback.retrieve(query, k=k)


def build_default_retriever():
    """Chroma vector retriever when NIM + ChromaDB are available, else keyword retriever."""
    settings = get_settings()
    if settings.nim_api_key and settings.kb_backend == "chroma":
        try:
            return ChromaVectorRetriever()
        except Exception:  # noqa: BLE001 - extras/backend unavailable
            pass
    return KeywordRetriever()
