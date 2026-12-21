from typing import Dict, List


def get_missing_diagnosis_fields(intent: Dict[str, object]) -> List[str]:
    missing = []
    if intent.get("crop") == "Unknown":
        missing.append("crop")
    if intent.get("growth_stage") == "Unknown":
        missing.append("growth stage")
    if intent["problem_category"] in (
        "Disease identification",
        "Pest identification",
    ):
        missing.extend(["affected plant part", "how symptoms spread"])
    return missing[:2]


def build_diagnosis_context(intent: Dict[str, object]) -> Dict[str, object]:
    missing = get_missing_diagnosis_fields(intent)
    category = intent["problem_category"]
    confidence = "Needs field confirmation"
    if intent.get("symptoms"):
        confidence = "Possible or likely cause"
    if category not in ("Disease identification", "Pest identification"):
        confidence = "Evidence-based guidance"
    return {
        "confidence": confidence,
        "missing_information": missing,
        "require_follow_up": bool(missing),
    }
