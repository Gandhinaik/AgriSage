
import os
import re
import json
import numpy as np
import chromadb
import streamlit as st

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from google import genai
from agrisage_prompts import GEMINI_MAX_OUTPUT_TOKENS, GEMINI_TEMPERATURE


# ==========================================================
# 1. PROJECT CONFIGURATION
# ==========================================================

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

CHUNKS_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "agrisage_tagged_chunks.json"
)

CHROMA_PATH = os.path.join(PROJECT_DIR, "chroma_db")

COLLECTION_NAME = "agrisage_agriculture_v3"

EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"


# ==========================================================
# 2. AGRICULTURAL TOPIC DEFINITIONS
# ==========================================================

AGRICULTURE_TOPICS = {
    "broad_mite": [
        "broad mite",
        "polyphagotarsonemus latus"
    ],
    "thrips": [
        "thrips",
        "scirtothrips dorsalis",
        "thrips parvispinus"
    ],
    "whitefly": [
        "whitefly",
        "white fly",
        "bemisia tabaci"
    ],
    "leaf_curl": [
        "leaf curl virus",
        "begomovirus",
        "begomo virus"
    ],
    "fusarium_wilt": [
        "fusarium wilt",
        "fusarium oxysporum"
    ],
    "powdery_mildew": [
        "powdery mildew",
        "leveillula taurica"
    ],
    "anthracnose": [
        "anthracnose",
        "colletotrichum"
    ]
}


TOPIC_PATTERNS = {
    "broad_mite": [
        r"\bBroad\s+mite\s*:",
        r"\bMite\s*\(\s*Polyphagotarsonemus\s+latus"
    ],
    "thrips": [
        r"\bThrips\s*\(\s*Scirtothrips\s+dorsalis",
        r"\bBlack\s+thrip\s*\(\s*Thrips\s+parvispinus"
    ],
    "whitefly": [
        r"\bWhite\s*fly\s*\(\s*Bemisia\s+tabaci"
    ],
    "leaf_curl": [
        r"\bLeaf\s+curl\s+virus",
        r"\bBegomo\s+virus"
    ],
    "fusarium_wilt": [
        r"\bFusarium\s+wilt\s*:"
    ],
    "powdery_mildew": [
        r"\bPowdery\s+mildew"
    ],
    "anthracnose": [
        r"\bAnthracnose\s*:"
    ]
}


SECTION_PATTERNS = [
    r"Integrated Pest management",
    r"Fusarium\s+wilt",
    r"Die-back\s*(?:&|and)\s*Anthracnose",
    r"Anthracnose",
    r"Thrips\s*\(\s*Scirtothrips",
    r"Black\s+thrip",
    r"Mite\s*\(\s*Polyphagotarsonemus",
    r"Broad\s+mite",
    r"White\s*fly\s*\(\s*Bemisia",
    r"Gall\s+midge",
    r"Fruit\s+borer",
    r"Damping\s+off",
    r"Powdery\s+mildew",
    r"Leaf\s+curl\s+virus",
    r"Begomo\s+virus"
]


# ==========================================================
# 3. QUESTION CLASSIFICATION
# ==========================================================

MANAGEMENT_TERMS = [
    "manage", "management", "control",
    "treat", "treatment", "prevent",
    "prevention", "remedy", "solution",
    "spray", "pesticide", "fungicide",
    "dose", "application"
]

SYMPTOM_TERMS = [
    "symptom", "signs", "damage",
    "identify", "appearance", "affected"
]


def identify_agriculture_topic(question):

    question = question.lower()
    matched_topics = []

    for topic, keywords in AGRICULTURE_TOPICS.items():
        if any(keyword in question for keyword in keywords):
            matched_topics.append(topic)

    return matched_topics


def is_management_question(question):

    question = question.lower()

    return any(
        term in question
        for term in MANAGEMENT_TERMS
    )


def is_symptom_question(question):

    question = question.lower()

    return any(
        term in question
        for term in SYMPTOM_TERMS
    )


def detect_response_language(question):
    if re.search(r"[\u0C00-\u0C7F]", question):
        return "Telugu"

    if re.search(r"[\u0900-\u097F]", question):
        return "Hindi"

    roman_telugu_markers = (
        r"\b(mirap|miriyalu|panta|pantalo|lakshanalu|lakshanam|"
        r"emiti|ela|elaanti|enduku|endela|purugu|purugulu|"
        r"tegulu|tegalu|tella|vyras|vyadhi|samasyalu|nivarana|"
        r"nivarinch|jarugutundi|jarigin|cheyali|unnayi|undi|"
        r"miryap|miryala|raithu)\b"
    )
    if re.search(roman_telugu_markers, question, re.IGNORECASE):
        return "Roman Telugu"

    return "English"


def normalize_agriculture_query(query):

    query = query.lower()

    replacements = {
        "whitefly": "white fly",
        "leafcurl": "leaf curl",
        "broadmite": "broad mite",
        "powderymildew": "powdery mildew",
        "fusariumwilt": "fusarium wilt"
    }

    for old, new in replacements.items():
        query = query.replace(old, new)

    return query


def tokenize_text(text):

    return re.findall(
        r"\b[a-z0-9]+\b",
        text.lower()
    )


# ==========================================================
# 4. TOPIC-SPECIFIC EVIDENCE EXTRACTION
# ==========================================================

def extract_topic_section_v2(text, topic):

    patterns = TOPIC_PATTERNS.get(topic, [])

    start_match = None

    for pattern in patterns:

        match = re.search(
            pattern,
            text,
            re.IGNORECASE
        )

        if match:
            if (
                start_match is None
                or match.start() < start_match.start()
            ):
                start_match = match

    if start_match is None:
        return None

    start = start_match.start()
    next_positions = []

    for pattern in SECTION_PATTERNS:

        # Begomo virus is part of the leaf-curl section.
        if (
            topic == "leaf_curl"
            and pattern == r"Begomo\s+virus"
        ):
            continue

        for match in re.finditer(
            pattern,
            text,
            re.IGNORECASE
        ):

            if match.start() > start:
                next_positions.append(match.start())

    end = (
        min(next_positions)
        if next_positions
        else len(text)
    )

    return text[start:end].strip()


# ==========================================================
# 5. SYMPTOM AND MANAGEMENT EVIDENCE FILTERS
# ==========================================================

SYMPTOM_INDICATORS = [
    "chlorot", "blotch", "spot",
    "powdery growth", "shedding",
    "yellow", "curl", "wilt",
    "twist", "deform", "stunt",
    "lesion", "necros", "discolor",
    "dry", "rott", "defoliat",
    "serrated", "bunchy",
    "elongated", "hard fruit"
]


MANAGEMENT_INDICATORS = [
    "spray", "application", "apply",
    "recommended", "control",
    "fungicide", "insecticide",
    "wettable sulphur", "carbendazim",
    "myclobutanil", "azoxystrobin",
    "difenoconazole", "field sanitation",
    "remove infected", "destroy infected"
]


def contains_symptom_evidence(text):

    text = text.lower()

    return any(
        word in text
        for word in SYMPTOM_INDICATORS
    )


def contains_management_evidence(text):

    text = text.lower()

    return any(
        word in text
        for word in MANAGEMENT_INDICATORS
    )


def clean_symptom_answer(answer):

    lines = answer.split("\n")
    cleaned_lines = []

    for line in lines:

        lower_line = line.lower()

        if "suck the sap" in lower_line:
            continue

        if "feeding by a high population" in lower_line:
            continue

        cleaned_lines.append(line)

    answer = "\n".join(cleaned_lines)

    answer = answer.replace(
        "Reduced yields",
        "**Production impact:** Reduced yields"
    )

    return answer


# ==========================================================
# 6. LOAD MODELS AND DATABASE
# ==========================================================

@st.cache_resource(show_spinner="Loading AgriSage AI models...")
def load_resources():

    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(
            f"Tagged chunks file not found: {CHUNKS_PATH}"
        )

    with open(
        CHUNKS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        tagged_chunks = json.load(file)

    if not tagged_chunks:
        raise ValueError("No tagged agricultural chunks are available.")

    all_indices = list(range(len(tagged_chunks)))

    tokenized_chunks = [
        tokenize_text(chunk["text"])
        for chunk in tagged_chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    chroma_client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )

    collection = chroma_client.get_collection(
        name=COLLECTION_NAME
    )

    if collection.count() < len(tagged_chunks):
        raise ValueError(
            "ChromaDB record count is lower than the tagged chunk count."
        )

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    reranker = CrossEncoder(
        RERANKER_MODEL_NAME
    )

    return {
        "chunks": tagged_chunks,
        "chilli_indices": all_indices,
        "bm25": bm25,
        "collection": collection,
        "embedding_model": embedding_model,
        "reranker": reranker
    }


# ==========================================================
# 7. CHILLI HYBRID RETRIEVAL
# ==========================================================

def chilli_hybrid_retrieval(
    query,
    resources,
    top_k=10,
    candidate_k=10
):

    embedding_model = resources["embedding_model"]
    collection = resources["collection"]
    bm25 = resources["bm25"]
    all_indices = resources["chilli_indices"]
    tagged_chunks = resources["chunks"]

    query_embedding = embedding_model.encode(
        ["query: " + query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    semantic_results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(candidate_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    normalized_query = normalize_agriculture_query(query)

    query_tokens = tokenize_text(normalized_query)

    bm25_scores = bm25.get_scores(query_tokens)

    bm25_indices = sorted(
        all_indices,
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:candidate_k]

    # Reciprocal Rank Fusion
    rrf_scores = {}
    rrf_k = 60

    for rank, chunk_id in enumerate(
        semantic_results["ids"][0],
        start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_k + rank)
        )

    for rank, idx in enumerate(
        bm25_indices,
        start=1
    ):

        chunk_id = f"improved_chunk_{idx}"

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_k + rank)
        )

    ranked_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    final_results = []
    chunk_index_by_id = {
        str(chunk.get("chunk_id")): index
        for index, chunk in enumerate(tagged_chunks)
    }

    for chunk_id, score in ranked_results[:top_k]:
        if chunk_id in chunk_index_by_id:
            idx = chunk_index_by_id[chunk_id]
        elif chunk_id.startswith("improved_chunk_"):
            idx = int(chunk_id.rsplit("_", 1)[-1])
        else:
            continue
        chunk = tagged_chunks[idx]

        final_results.append({
            "chunk_id": chunk_id,
            "text": chunk["text"],
            "source": chunk["source"],
            "page": chunk["page"],
            "crop_scope": chunk["crop_scope"],
            "rrf_score": score
        })

    return final_results


# ==========================================================
# 8. BGE RERANKING
# ==========================================================

def rerank_results(
    query,
    candidate_results,
    resources,
    top_k=10
):

    if not candidate_results:
        return []

    reranker = resources["reranker"]

    pairs = [
        [query, result["text"]]
        for result in candidate_results
    ]

    scores = reranker.predict(pairs)

    reranked_results = []

    for result, score in zip(
        candidate_results,
        scores
    ):

        new_result = result.copy()
        new_result["rerank_score"] = float(score)

        reranked_results.append(new_result)

    reranked_results.sort(
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]


# ==========================================================
# 9. GENERAL AND SYMPTOM RETRIEVAL
# ==========================================================

def agrisage_retrieve(
    question,
    resources,
    top_k=5
):

    topics = identify_agriculture_topic(question)

    if not topics:
        return []

    candidates = chilli_hybrid_retrieval(
        question,
        resources,
        top_k=10,
        candidate_k=10
    )

    if not candidates:
        return []

    reranked = rerank_results(
        question,
        candidates,
        resources,
        top_k=10
    )

    final_evidence = []
    seen_chunks = set()

    symptom_query = is_symptom_question(question)

    for result in reranked:

        chunk_id = result["chunk_id"]

        if chunk_id in seen_chunks:
            continue

        for topic in topics:

            extracted_text = extract_topic_section_v2(
                result["text"],
                topic
            )

            if not extracted_text:
                continue

            content = re.sub(
                r"^[^:\n]+:\s*",
                "",
                extracted_text
            ).strip()

            if len(content.split()) < 12:
                continue

            if (
                symptom_query
                and not contains_symptom_evidence(extracted_text)
            ):
                continue

            new_result = result.copy()
            new_result["text"] = extracted_text

            final_evidence.append(new_result)
            seen_chunks.add(chunk_id)

            break

        if len(final_evidence) >= top_k:
            break

    # Remove duplicate passages contained in longer passages.
    filtered_evidence = []

    for i, item in enumerate(final_evidence):

        current_text = re.sub(
            r"\s+",
            " ",
            item["text"].lower()
        ).strip()

        duplicate = False

        for j, other in enumerate(final_evidence):

            if i == j:
                continue

            other_text = re.sub(
                r"\s+",
                " ",
                other["text"].lower()
            ).strip()

            if (
                current_text in other_text
                and len(other_text) > len(current_text)
            ):
                duplicate = True
                break

        if not duplicate:
            filtered_evidence.append(item)

    return filtered_evidence[:top_k]


# ==========================================================
# 10. MANAGEMENT RETRIEVAL
# ==========================================================

def agrisage_management_retrieve(
    question,
    resources,
    top_k=5
):

    topics = identify_agriculture_topic(question)

    if not topics:
        return []

    candidates = chilli_hybrid_retrieval(
        question,
        resources,
        top_k=50,
        candidate_k=50
    )

    if not candidates:
        return []

    reranked = rerank_results(
        question,
        candidates,
        resources,
        top_k=50
    )

    final_evidence = []
    seen_chunks = set()

    for result in reranked:

        chunk_id = result["chunk_id"]

        if chunk_id in seen_chunks:
            continue

        for topic in topics:

            extracted_text = extract_topic_section_v2(
                result["text"],
                topic
            )

            if not extracted_text:
                continue

            if not contains_management_evidence(extracted_text):
                continue

            new_result = result.copy()
            new_result["text"] = extracted_text

            final_evidence.append(new_result)
            seen_chunks.add(chunk_id)

            break

        if len(final_evidence) >= top_k:
            break

    return final_evidence


# ==========================================================
# 11. UNIFIED RETRIEVAL
# ==========================================================

def agrisage_unified_retrieve(
    question,
    resources,
    top_k=5
):
    if is_management_question(question):
        retrieval_type = "Management"
    elif is_symptom_question(question):
        retrieval_type = "Symptoms"
    else:
        retrieval_type = "General"

    candidates = chilli_hybrid_retrieval(
        question,
        resources,
        top_k=20,
        candidate_k=20
    )
    evidence = rerank_results(
        question,
        candidates,
        resources,
        top_k=top_k
    )

    return {
        "question": question,
        "retrieval_type": retrieval_type,
        "evidence": evidence
    }


# ==========================================================
# 12. GEMINI CLIENT
# ==========================================================

def get_gemini_client():

    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            api_key = None

    if not api_key:
        raise ValueError(
            "Gemini API key is missing. "
            "Configure GEMINI_API_KEY in Streamlit secrets."
        )

    return genai.Client(api_key=api_key)


# ==========================================================
# 13. GROUNDED ANSWER GENERATION
# ==========================================================

def agrisage_unified_answer(
    question,
    resources,
    language=None,
    reasoning_context=None,
):

    if language is None or str(language).strip().lower() == "auto":
        language = detect_response_language(question)

    retrieval_result = agrisage_unified_retrieve(
        question,
        resources,
        top_k=5
    )

    evidence = retrieval_result["evidence"]
    retrieval_type = retrieval_result["retrieval_type"]

    if not evidence:
        return {
            "question": question,
            "retrieval_type": retrieval_type,
            "answer": (
                "Sorry, I could not find sufficient information "
                "about this topic in the available agricultural documents."
            ),
            "sources": [],
            "evidence": []
        }

    prompt = build_rag_prompt(
        question,
        evidence,
        retrieval_type,
        language=language,
        reasoning_context=reasoning_context,
    )

    try:
        client = get_gemini_client()

        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
            config={
                "temperature": GEMINI_TEMPERATURE,
                "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
            },
        )

        answer = response.text

        if not answer:
            raise ValueError("Gemini returned an empty response.")

        if retrieval_type == "Symptoms":
            answer = clean_symptom_answer(answer)

    except Exception as error:
        raise RuntimeError(
            f"Answer generation failed: {error}"
        ) from error

    sources = [
        {
            "source": item["source"],
            "page": item["page"],
            "chunk_id": item["chunk_id"]
        }
        for item in evidence
    ]

    return {
        "question": question,
        "retrieval_type": retrieval_type,
        "answer": answer,
        "sources": sources,
        "evidence": evidence
    }


def build_rag_prompt(
    question,
    evidence,
    retrieval_type,
    language="English",
    reasoning_context=None,
):

    context = ""

    for i, item in enumerate(evidence, start=1):
        context += f"""
[S{i}]
Source: {item['source']}
Page: {item['page']}

Content:
{item['text']}

--------------------------------
"""

    prompt = f"""
You are AgriSage, an agricultural assistant
supporting all crops and agricultural topics represented in the supplied documents.

Answer the user's question using ONLY the evidence below.

QUESTION TYPE:
{retrieval_type}

REQUIRED OUTPUT LANGUAGE: {language}

STRICT LANGUAGE RULES:
1. Write the entire answer in {language}.
2. Do not answer in another language.
3. If the required language is English, use English only.
4. If the required language is Telugu, use natural Telugu only.
5. Translate the explanations and headings into the required language.
6. Technical agricultural terms may include their English names in brackets.
7. Keep source citations such as [S1] unchanged.

STRICT ANSWERING RULES:
1. Do not use outside knowledge.
2. Do not invent facts or recommendations.
3. Answer exactly what the user asks.
4. Use simple, clear language.
5. Include evidence IDs such as [S1] after factual claims.
6. Use only evidence IDs that support each claim.
7. If evidence is insufficient, clearly say so.
8. Do not confuse symptoms of different diseases.
9. Never invent pesticide doses or application schedules.
10. Identify management recommendations as information
    reported by the source documents.
11. For older pesticide recommendations, advise users
    to check current official guidance and product labels.
12. Avoid unrelated information.

{reasoning_context or ""}

For symptom questions:
- Report only symptoms or visible effects on the relevant crop.
- Exclude pest feeding behaviour.
- Separate visible symptoms from production impacts.

EVIDENCE:
{context}

USER QUESTION:
{question}

Provide a clear, structured answer entirely in {language}.
"""

    return prompt
