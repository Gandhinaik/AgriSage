import re
from typing import Dict, List


CROPS = (
    "chilli", "chili", "tomato", "brinjal", "eggplant", "onion", "rice",
    "wheat", "maize", "millet", "ragi", "groundnut", "peanut", "soybean",
    "cotton", "sugarcane", "mango", "banana", "guava", "pomegranate",
    "turmeric", "ginger", "garlic", "coconut", "coffee", "tea", "pulses",
)

CROP_LABELS = {
    "chili": "Chilli",
    "peanut": "Groundnut",
    "eggplant": "Brinjal",
}


def identify_crop(text: str) -> str:
    lowered = (text or "").lower()
    for crop in CROPS:
        if re.search(rf"\b{re.escape(crop)}\b", lowered):
            label = CROP_LABELS.get(crop, crop.title())
            return label
    return "Unknown"


def identify_intent(text: str) -> str:
    lowered = (text or "").lower()
    intent_rules = (
        ("Disease identification", ("disease", "symptom", "spot", "wilt", "curl", "yellow", "blight", "rot")),
        ("Pest identification", ("pest", "mite", "thrips", "whitefly", "borer", "midge", "insect")),
        ("Fertilizer guidance", ("fertilizer", "fertiliser", "nutrient", "urea", "nitrogen", "manure")),
        ("Irrigation guidance", ("irrigation", "water", "dry", "wet", "drought")),
        ("Harvesting and storage", ("harvest", "storage", "post-harvest", "yield")),
        ("Crop cultivation", ("cultivation", "sowing", "planting", "seed", "soil", "grow")),
    )
    for name, terms in intent_rules:
        if any(term in lowered for term in terms):
            return name
    return "General agricultural guidance"


def identify_growth_stage(text: str) -> str:
    lowered = (text or "").lower()
    for stage in (
        "seedling", "nursery", "vegetative", "flowering",
        "fruit setting", "fruiting", "harvest", "post-harvest",
    ):
        if stage in lowered:
            return stage.title()
    return "Unknown"


def identify_symptoms(text: str) -> List[str]:
    lowered = (text or "").lower()
    symptom_terms = (
        "yellowing", "leaf curl", "leaf curling", "wilting", "spots",
        "flower drop", "dropping flowers", "fruit drop", "stunted growth",
        "holes", "pest", "whitefly", "thrips", "mite",
    )
    return [term for term in symptom_terms if term in lowered]


def analyze_intent(question: str) -> Dict[str, object]:
    return {
        "intent": identify_intent(question),
        "crop": identify_crop(question),
        "growth_stage": identify_growth_stage(question),
        "problem_category": identify_intent(question),
        "symptoms": identify_symptoms(question),
    }
