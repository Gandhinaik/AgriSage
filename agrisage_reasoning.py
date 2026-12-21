from typing import Any, Dict

from agrisage_intent import analyze_intent
from agrisage_diagnosis import build_diagnosis_context
from agrisage_conversation import resolve_conversation_question, remember_context
from agrisage_conversation import detect_language
from agrisage_prompts import build_advisor_context


def generate_advisor_answer(
    question: str,
    resources: Dict[str, Any],
    language: str,
    conversation_context: Dict[str, Any],
    answer_function,
) -> Dict[str, Any]:
    resolved_question = resolve_conversation_question(
        question,
        conversation_context,
    )
    intent = analyze_intent(
        f"{resolved_question} "
        f"{conversation_context.get('crop', '')} "
        f"{conversation_context.get('growth_stage', '')}"
    )
    diagnosis = build_diagnosis_context(intent)
    advisor_context = build_advisor_context(
        intent,
        diagnosis,
        conversation_context,
    )

    effective_language = language
    if (
        effective_language is None
        or str(effective_language).strip().lower() in ("auto", "auto detect")
    ):
        effective_language = conversation_context.get("language")
        if not effective_language:
            effective_language = detect_language(resolved_question)

    result = answer_function(
        resolved_question,
        resources,
        language=effective_language,
        reasoning_context=advisor_context,
    )
    remember_context(
        conversation_context,
        intent,
        resolved_question,
        result.get("answer", ""),
        effective_language,
    )
    result["intent"] = intent
    result["diagnosis"] = diagnosis
    result["resolved_question"] = resolved_question
    result["response_language"] = effective_language
    return result
