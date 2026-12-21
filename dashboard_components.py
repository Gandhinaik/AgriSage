import json
import os
from collections import Counter
from datetime import datetime

import pandas as pd
import plotly.express as px


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH = os.path.join(PROJECT_DIR, "data", "processed", "agrisage_tagged_chunks.json")
REPORT_PATH = os.path.join(PROJECT_DIR, "data", "evaluation", "document_ingestion_report.json")
EVALUATION_PATH = os.path.join(PROJECT_DIR, "data", "processed", "agrisage_final_evaluation.json")


def load_chunks():
    if not os.path.exists(CHUNKS_PATH):
        return []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_ingestion_report():
    if not os.path.exists(REPORT_PATH):
        return {}
    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def load_evaluation():
    if not os.path.exists(EVALUATION_PATH):
        return {}
    with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def knowledge_stats(chunks, query_history=None):
    documents = sorted({
        str(chunk.get("source_name") or chunk.get("source") or "Unknown")
        for chunk in chunks
    })
    categories = sorted({
        str(chunk.get("crop_category") or "Unknown")
        for chunk in chunks
        if chunk.get("crop_category") and chunk.get("crop_category") != "Unknown"
    })
    crops = sorted({
        str(chunk.get("crop_name") or "Unknown")
        for chunk in chunks
        if chunk.get("crop_name") and chunk.get("crop_name") != "Unknown"
    })
    topics = sorted({
        str(chunk.get("topic") or "Unknown")
        for chunk in chunks
        if chunk.get("topic") and chunk.get("topic") != "Unknown"
    })
    languages = sorted({
        str(chunk.get("language") or "Unknown")
        for chunk in chunks
        if chunk.get("language") and chunk.get("language") != "Unknown"
    })
    return {
        "documents": len(documents),
        "chunks": len(chunks),
        "categories": len(categories),
        "crops": len(crops),
        "topics": len(topics),
        "languages": len(languages),
        "language_names": languages,
        "document_names": documents,
        "category_names": categories,
        "crop_names": crops,
    }


def category_chart(chunks):
    counts = Counter(
        str(chunk.get("crop_category") or "Unknown")
        for chunk in chunks
    )
    frame = pd.DataFrame(counts.items(), columns=["Category", "Chunks"]).sort_values("Chunks", ascending=True)
    figure = px.bar(
        frame,
        x="Chunks",
        y="Category",
        orientation="h",
        color_discrete_sequence=["#15803D"],
        title="Indexed chunks by crop category",
    )
    figure.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="#17251D"),
        title_font=dict(size=16, color="#17251D"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return figure


def language_chart(chunks):
    counts = Counter(
        str(chunk.get("language") or "Unknown")
        for chunk in chunks
    )
    frame = pd.DataFrame(counts.items(), columns=["Language", "Chunks"])
    figure = px.pie(
        frame,
        names="Language",
        values="Chunks",
        hole=0.58,
        color_discrete_sequence=["#15803D", "#22C55E", "#86EFAC", "#14532D"],
        title="Document distribution by language",
    )
    figure.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="#17251D"),
        title_font=dict(size=16, color="#17251D"),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure


def document_chart(chunks):
    counts = Counter(
        str(chunk.get("source_name") or chunk.get("source") or "Unknown")
        for chunk in chunks
    )
    frame = pd.DataFrame(counts.items(), columns=["Document", "Chunks"]).sort_values("Chunks", ascending=True)
    figure = px.bar(
        frame,
        x="Chunks",
        y="Document",
        orientation="h",
        color_discrete_sequence=["#14532D"],
        title="Chunks by document",
    )
    figure.update_layout(
        template="plotly_white",
        font=dict(family="Inter, sans-serif", color="#17251D"),
        title_font=dict(size=16, color="#17251D"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return figure


def topic_chart(chunks):
    counts = Counter(
        str(chunk.get("topic") or "Unknown")
        for chunk in chunks
        if chunk.get("topic") and chunk.get("topic") != "Unknown"
    )
    if not counts:
        return None
    frame = pd.DataFrame(counts.items(), columns=["Topic", "Chunks"]).sort_values("Chunks", ascending=False).head(12)
    return px.bar(
        frame,
        x="Topic",
        y="Chunks",
        color_discrete_sequence=["#15803D"],
        title="Indexed chunks by agricultural topic",
    )
