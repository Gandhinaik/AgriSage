import os
from typing import Any, Dict
from agrisage_research import format_research_context


GEMINI_TEMPERATURE = float(os.environ.get("AGRISAGE_GEMINI_TEMPERATURE", "0.2"))
GEMINI_MAX_OUTPUT_TOKENS = int(os.environ.get("AGRISAGE_GEMINI_MAX_TOKENS", "1200"))


def build_advisor_context(
    intent: Dict[str, Any],
    diagnosis: Dict[str, Any],
    conversation_context: Dict[str, Any],
) -> str:
    missing = ", ".join(diagnosis["missing_information"]) or "none"
    symptoms = ", ".join(intent.get("symptoms", [])) or "not clearly stated"
    previous_crop = conversation_context.get("crop", "Unknown")
    research_context = format_research_context(
        intent["crop"],
        intent["intent"],
    )
    research_section = f"\n{research_context}\n" if research_context else ""
    return f"""
AGRICULTURAL ADVISOR REASONING CONTEXT:
- Conversation crop: {previous_crop}
- Identified crop: {intent['crop']}
- Intent: {intent['intent']}
- Growth stage: {intent['growth_stage']}
- Problem category: {intent['problem_category']}
- Reported symptoms: {symptoms}
- Confidence level: {diagnosis['confidence']}
- Missing information: {missing}

Response style:
- Act as a responsible agricultural advisor.
- Explain what is understood before recommendations.
- Compare possible causes rather than confirming an uncertain diagnosis.
- Give practical checks and safe next steps.
- Ask at most one or two useful follow-up questions only when missing information matters.
- Never invent pesticide doses, field inspection results, or unsupported facts.
- Preserve source citations and distinguish source recommendations from general guidance.
- Adapt the answer naturally to the selected language.
{research_section}
"""
