"""RAG retriever tests (Requirement 15): repo-only KB, keyword fallback, citations."""

from __future__ import annotations

from app.core.config import get_settings
from app.rag.retriever import (
    KeywordRetriever,
    RAGService,
    build_default_retriever,
    load_passages,
)


def test_kb_passages_are_loaded_from_repo_markdown():
    passages = load_passages()
    assert len(passages) >= 2
    sources = {p.source for p in passages}
    assert "clinical-feature-glossary.md" in sources
    assert "cardiovascular-risk-factors.md" in sources


def test_keyword_retriever_returns_relevant_passage_with_citation():
    rag = RAGService(retriever=KeywordRetriever())
    passages = rag.retrieve("what does cholesterol mean", k=3)
    assert passages
    joined = " ".join(p.text.lower() for p in passages)
    assert "cholesterol" in joined
    citations = rag.citations(passages)
    assert citations and {"source", "snippet"} <= set(citations[0])


def test_default_retriever_is_keyword_without_nim():
    # No NIM key configured locally -> keyword retriever (vector path needs NIM + chroma).
    get_settings.cache_clear()
    assert isinstance(build_default_retriever(), KeywordRetriever)


def test_default_retriever_falls_back_when_chroma_unavailable(monkeypatch):
    # NIM key set but chromadb not installed -> graceful fallback to keyword retrieval.
    monkeypatch.setenv("NIM_API_KEY", "test-key")
    monkeypatch.setenv("KB_BACKEND", "chroma")
    get_settings.cache_clear()
    try:
        assert isinstance(build_default_retriever(), KeywordRetriever)
    finally:
        get_settings.cache_clear()
