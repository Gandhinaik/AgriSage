import re
from typing import Any, Dict, Iterable


TELUGU_SCRIPT = re.compile(r"[\u0C00-\u0C7F]")
HINDI_SCRIPT = re.compile(r"[\u0900-\u097F]")


def detect_language(text: str) -> str:
    if TELUGU_SCRIPT.search(text or ""):
        return "Telugu"
    if HINDI_SCRIPT.search(text or ""):
        return "Hindi"
    return "English"


def resolve_conversation_question(
    question: str,
    context: Dict[str, Any],
) -> str:
    text = (question or "").strip()
    if not text:
        return text

    short_message = len(text.split()) <= 8
    if short_message and context.get("crop"):
        follow_up_markers = re.search(
            r"\b(it|this|that|same|my|the|them|they|downwards|upwards|"
            r"yes|no|before|after|seedling|flowering|vegetative|"
            r"leaves|flowers|fruits|soil|wet|dry)\b",
            text,
            re.IGNORECASE,
        )
        if follow_up_markers:
            return f"In the context of {context['crop']}: {text}"

    return text


def remember_context(
    context: Dict[str, Any],
    intent: Dict[str, Any],
    question: str,
    answer: str,
    language: str = None,
) -> Dict[str, Any]:
    if intent.get("crop") and intent["crop"] != "Unknown":
        context["crop"] = intent["crop"]
    if intent.get("growth_stage") != "Unknown":
        context["growth_stage"] = intent["growth_stage"]
    if intent.get("problem_category") != "Unknown":
        context["problem_category"] = intent["problem_category"]
    context["language"] = language or detect_language(question)
    context.setdefault("symptoms", [])
    for symptom in intent.get("symptoms", []):
        if symptom not in context["symptoms"]:
            context["symptoms"].append(symptom)
    context["last_question"] = question
    context["last_answer"] = answer
    return context
