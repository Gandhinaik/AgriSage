import json
import os
from typing import Iterable, List


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "research_papers.json",
)


def load_research_metadata() -> List[dict]:
    if not os.path.exists(RESEARCH_PATH):
        return []
    try:
        with open(RESEARCH_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list):
            return data
    except (OSError, json.JSONDecodeError):
        return []
    return []


def format_research_context(
    crop: str,
    topic: str,
) -> str:
    papers = load_research_metadata()
    if not papers:
        return ""

    relevant = []
    crop_lower = (crop or "").lower()
    topic_lower = (topic or "").lower()
    for paper in papers:
        paper_text = " ".join(
            str(paper.get(field, ""))
            for field in ("crop", "research_topic", "title", "abstract", "key_findings")
        ).lower()
        if (not crop_lower or crop_lower in paper_text) and (
            not topic_lower or topic_lower in paper_text
        ):
            relevant.append(paper)

    if not relevant:
        return ""

    lines = ["RESEARCH METADATA CONTEXT:"]
    for paper in relevant[:5]:
        lines.append(
            "- "
            + str(paper.get("title", "Unknown"))
            + " | Authors: "
            + str(paper.get("authors", "Unknown"))
            + " | Year: "
            + str(paper.get("publication_year", "Unknown"))
            + " | DOI: "
            + str(paper.get("doi", "Unknown"))
            + " | Key findings: "
            + str(paper.get("key_findings", "Abstract only"))
        )
    lines.append(
        "Use only the available metadata or abstract. "
        "Do not claim full-paper review or fabricate findings."
    )
    return "\n".join(lines)
