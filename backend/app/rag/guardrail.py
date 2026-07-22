"""Educational guardrail for the Explain service (Requirement 16.3, 16.6, 16.7).

Screens free-text questions and refuses requests for diagnosis, treatment, or personalized
medical advice, returning an educational response instead. Pure Python (no heavy deps) so it is
fast and deterministically testable.
"""

from __future__ import annotations

# Substrings that signal a request for diagnosis / treatment / personalized medical advice.
REFUSAL_TRIGGERS = (
    "do i have",
    "did i have",
    "am i having",
    "am i going to",
    "will i have",
    "should i",
    "diagnos",
    "treat",
    "cure",
    "prescrib",
    "medication",
    "medicine",
    "drug",
    "dosage",
    "dose",
    "surgery",
    "operation",
    "what should i do",
    "how do i get rid",
    "is my",
    "is it safe for me",
    "my results mean",
    "my risk",
)

REFUSAL_MESSAGE = (
    "I can't provide a diagnosis, treatment recommendation, or personalized medical advice. "
    "This tool is educational only. For questions about your own health, please consult a "
    "qualified healthcare professional. I can, however, explain in general terms what the "
    "input features and prediction represent."
)


def should_refuse(question: str | None) -> bool:
    """True if the question asks for diagnosis/treatment/personalized advice."""
    if not question:
        return False
    text = question.lower()
    return any(trigger in text for trigger in REFUSAL_TRIGGERS)


def enforce_educational(text: str, disclaimer: str) -> str:
    """Final guardrail node: ensure the disclaimer is present on generated output."""
    if disclaimer and disclaimer not in text:
        return f"{text.rstrip()}\n\n{disclaimer}"
    return text
