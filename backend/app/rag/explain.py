"""Guardrailed educational Explain service (Requirement 16).

Orchestrates retrieve -> generate -> guardrail. Uses LangGraph to wire the nodes when it is
installed, otherwise runs the identical node functions sequentially. Generation is grounded in
retrieved KB passages via NVIDIA NIM. If no NIM key (and no injected LLM) is available, the
service degrades gracefully to an "unavailable" response so the rest of the platform keeps
working. Every response -- ok, refused, and unavailable -- carries the Disclaimer.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from app.core.config import get_settings
from app.rag.guardrail import REFUSAL_MESSAGE, enforce_educational, should_refuse
from app.rag.retriever import RAGService

logger = logging.getLogger(__name__)

UNAVAILABLE_MESSAGE = (
    "The educational explanation feature is currently unavailable because no language-model "
    "provider is configured. Predictions and other features remain available."
)


class ExplainUnavailable(Exception):
    """Raised internally when generation cannot proceed (treated as an unavailable response)."""


def build_query(features: dict, prediction: int, question: str | None) -> str:
    label = "disease present" if prediction == 1 else "no disease"
    parts = [
        f"heart disease prediction: {label}",
        f"age {features.get('age')}",
        f"cholesterol {features.get('chol')}",
        f"resting blood pressure {features.get('trestbps')}",
        f"max heart rate {features.get('thalach')}",
        f"chest pain type {features.get('cp')}",
        f"ST depression {features.get('oldpeak')}",
    ]
    if question:
        parts.append(question)
    return "; ".join(parts)


def build_prompt(features: dict, prediction: int, question: str | None, context: str) -> str:
    label = "disease present (class 1)" if prediction == 1 else "no disease (class 0)"
    ask = question or "Explain the general factors that contributed to this prediction."
    return (
        "You are an educational assistant for a heart-disease ML demo. Using ONLY the "
        "context below, give a general, educational explanation. Do NOT provide diagnosis, "
        "treatment, or personalized medical advice.\n\n"
        f"Context:\n{context}\n\n"
        f"Prediction: {label}\n"
        f"Input features: {features}\n"
        f"Question: {ask}\n\n"
        "Educational explanation:"
    )


class ExplainService:
    def __init__(self, retriever=None, llm: Callable[[str], str] | None = None, settings=None):
        self.settings = settings or get_settings()
        self._rag = retriever if retriever is not None else RAGService()
        self._llm = llm

    def available(self) -> bool:
        return bool(self._llm) or self.settings.is_explain_available

    # --- nodes ---------------------------------------------------------------
    def _node_retrieve(self, state: dict) -> dict:
        state["passages"] = self._rag.retrieve(state["query"], k=3)
        return state

    def _node_generate(self, state: dict) -> dict:
        context = "\n\n".join(p.text for p in state["passages"])
        prompt = build_prompt(state["features"], state["prediction"], state["question"], context)
        state["text"] = self._generate(prompt)
        return state

    def _node_guardrail(self, state: dict) -> dict:
        state["text"] = enforce_educational(state["text"], self.settings.disclaimer_text)
        return state

    def _generate(self, prompt: str) -> str:
        if self._llm is not None:
            return self._llm(prompt)
        return self._nim_generate(prompt)

    def _nim_generate(self, prompt: str) -> str:
        try:
            from langchain_nvidia_ai_endpoints import ChatNVIDIA
        except Exception as exc:  # noqa: BLE001
            raise ExplainUnavailable("NIM client unavailable") from exc
        client = ChatNVIDIA(model=self.settings.nim_llm_model, api_key=self.settings.nim_api_key)
        return client.invoke(prompt).content

    def _run_nodes(self, state: dict) -> dict:
        nodes = [self._node_retrieve, self._node_generate, self._node_guardrail]
        graph = self._maybe_build_graph(nodes)
        if graph is not None:
            return graph.invoke(state)
        for node in nodes:
            state = node(state)
        return state

    def _maybe_build_graph(self, nodes):
        """Build a LangGraph StateGraph over the nodes if LangGraph is installed."""
        try:
            from langgraph.graph import END, START, StateGraph
        except Exception:  # noqa: BLE001
            return None
        try:
            graph = StateGraph(dict)
            graph.add_node("retrieve", nodes[0])
            graph.add_node("generate", nodes[1])
            graph.add_node("guardrail", nodes[2])
            graph.add_edge(START, "retrieve")
            graph.add_edge("retrieve", "generate")
            graph.add_edge("generate", "guardrail")
            graph.add_edge("guardrail", END)
            return graph.compile()
        except Exception:  # noqa: BLE001
            return None

    # --- entry point ---------------------------------------------------------
    def explain(self, features: dict, prediction: int, question: str | None = None) -> dict:
        disclaimer = self.settings.disclaimer_text

        if not self.available():
            return {
                "status": "unavailable",
                "explanation": enforce_educational(UNAVAILABLE_MESSAGE, disclaimer),
                "citations": [],
                "disclaimer": disclaimer,
            }

        # Screen the question BEFORE generation (Requirement 16.7).
        if should_refuse(question):
            return {
                "status": "refused",
                "explanation": enforce_educational(REFUSAL_MESSAGE, disclaimer),
                "citations": [],
                "disclaimer": disclaimer,
            }

        state = {
            "features": features,
            "prediction": prediction,
            "question": question,
            "query": build_query(features, prediction, question),
        }
        try:
            state = self._run_nodes(state)
        except ExplainUnavailable:
            return {
                "status": "unavailable",
                "explanation": enforce_educational(UNAVAILABLE_MESSAGE, disclaimer),
                "citations": [],
                "disclaimer": disclaimer,
            }

        return {
            "status": "ok",
            "explanation": state["text"],
            "citations": self._rag.citations(state["passages"]),
            "disclaimer": disclaimer,
        }


_service: ExplainService | None = None


def get_explain_service() -> ExplainService:
    global _service
    if _service is None:
        _service = ExplainService()
    return _service


def set_explain_service(service: ExplainService | None) -> None:
    global _service
    _service = service
