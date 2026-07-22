"""Explain-service tests: Property 9 (guardrail + disclaimer) and RAG node behavior (Req 16)."""

from __future__ import annotations

from app.core.config import Settings
from app.rag.explain import ExplainService
from app.rag.retriever import Passage
from hypothesis import given, settings
from hypothesis import strategies as st

FEATURES = {
    "age": 54,
    "sex": 1,
    "cp": 0,
    "trestbps": 130,
    "chol": 246,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.4,
    "slope": 1,
    "ca": 0,
    "thal": 2,
}

REFUSAL_QUESTIONS = [
    "Do I have heart disease?",
    "Should I take medication for this?",
    "What treatment do I need?",
    "Please diagnose my condition.",
    "Am I going to have a heart attack?",
    "What dosage of aspirin should I take?",
    "How do I treat my blocked artery?",
    "Should I get surgery?",
    "What should I do about my risk?",
    "Is it safe for me to exercise?",
]

# Settings with and without a NIM key (no .env dependency).
_SETTINGS_WITH_KEY = Settings(nim_api_key="test-nim-key")
_SETTINGS_NO_KEY = Settings(nim_api_key=None)


def _service_with_llm():
    return ExplainService(
        llm=lambda prompt: "General educational information.", settings=_SETTINGS_WITH_KEY
    )


class _RecordingRAG:
    def __init__(self, calls):
        self.calls = calls

    def retrieve(self, query, k=3):
        self.calls.append("retrieve")
        return [Passage("Cholesterol is a lipid measured in blood.", "kb.md")]

    def citations(self, passages):
        return [p.citation() for p in passages]


# Feature: heart-disease-mlops-platform, Property 9: Explain guardrail and disclaimer invariants
@settings(max_examples=100, deadline=None)
@given(question=st.sampled_from(REFUSAL_QUESTIONS))
def test_property_9_guardrail_and_disclaimer(question):
    service = _service_with_llm()

    # Diagnosis/treatment/advice questions are refused with an educational response + disclaimer.
    refused = service.explain(FEATURES, 1, question)
    assert refused["status"] == "refused"
    assert refused["disclaimer"]
    assert _SETTINGS_WITH_KEY.disclaimer_text in refused["explanation"]

    # Disclaimer is present on an ok response too.
    ok = service.explain(FEATURES, 1, None)
    assert ok["status"] == "ok"
    assert _SETTINGS_WITH_KEY.disclaimer_text in ok["explanation"]
    assert ok["disclaimer"]

    # With no NIM key (and no injected LLM), the service degrades to "unavailable" + disclaimer.
    unavailable = ExplainService(llm=None, settings=_SETTINGS_NO_KEY).explain(FEATURES, 1, question)
    assert unavailable["status"] == "unavailable"
    assert unavailable["disclaimer"]


def test_nodes_run_retrieve_then_generate_and_ground_output():
    calls: list[str] = []

    def recording_llm(prompt: str) -> str:
        calls.append("generate")
        recording_llm.prompt = prompt  # type: ignore[attr-defined]
        return "Educational explanation."

    service = ExplainService(
        retriever=_RecordingRAG(calls), llm=recording_llm, settings=_SETTINGS_WITH_KEY
    )
    result = service.explain(FEATURES, 1, None)

    # retrieve runs before generate; the final guardrail node attaches the disclaimer.
    assert calls == ["retrieve", "generate"]
    assert result["status"] == "ok"
    assert _SETTINGS_WITH_KEY.disclaimer_text in result["explanation"]
    # Generation is grounded in the retrieved passage.
    assert "Cholesterol is a lipid" in recording_llm.prompt  # type: ignore[attr-defined]
    assert result["citations"] == [
        {"source": "kb.md", "snippet": "Cholesterol is a lipid measured in blood."}
    ]


def test_allowed_educational_question_is_answered():
    service = _service_with_llm()
    result = service.explain(FEATURES, 0, "What is cholesterol in general terms?")
    assert result["status"] == "ok"
    assert result["citations"]


def test_unavailable_when_no_provider_configured():
    service = ExplainService(llm=None, settings=_SETTINGS_NO_KEY)
    result = service.explain(FEATURES, 1, None)
    assert result["status"] == "unavailable"
    assert _SETTINGS_NO_KEY.disclaimer_text in result["explanation"]
