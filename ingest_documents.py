import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone

import chromadb
import fitz
from sentence_transformers import SentenceTransformer


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(PROJECT_DIR, "data", "processed")
REPORT_DIR = os.path.join(PROJECT_DIR, "data", "evaluation")
CHROMA_DIR = os.path.join(PROJECT_DIR, "chroma_db")
CHUNKS_PATH = os.path.join(PROCESSED_DIR, "agrisage_tagged_chunks.json")
MANIFEST_PATH = os.path.join(PROCESSED_DIR, "ingestion_manifest.json")
REPORT_PATH = os.path.join(REPORT_DIR, "document_ingestion_report.json")
COLLECTION_NAME = "agrisage_agriculture_v3"
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-base"


CROP_CATEGORIES = {
    "Cereals": ("rice", "wheat", "maize", "millet", "ragi", "barley"),
    "Pulses": ("pulses", "red gram", "chickpea", "green gram", "black gram", "lentil"),
    "Oilseeds": ("groundnut", "peanut", "soybean", "sunflower", "sesame", "mustard"),
    "Commercial Crops": ("cotton", "sugarcane"),
    "Vegetables": ("chilli", "pepper", "tomato", "brinjal", "eggplant", "onion", "vegetable"),
    "Fruits": ("mango", "banana", "guava", "pomegranate", "papaya", "citrus"),
    "Spices": ("turmeric", "ginger", "garlic", "cardamom"),
    "Plantation Crops": ("tea", "coffee", "coconut", "rubber"),
    "Medicinal Crops": ("medicinal", "ayurvedic"),
}


def clean_text(text):
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"\s+\n", "\n", text)
    return text.strip()


def detect_language(text):
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "Telugu"
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi"
    return "English"


def detect_crop_category(text):
    lowered = text.lower()
    matches = []
    for category, crops in CROP_CATEGORIES.items():
        if any(crop in lowered for crop in crops):
            matches.append(category)
    if "Vegetables" in matches:
        return "Vegetables"
    if matches:
        return matches[0]
    return "General Agriculture"


def detect_crop_name(text):
    lowered = text.lower()
    names = (
        "chilli", "tomato", "brinjal", "eggplant", "onion", "rice", "wheat",
        "maize", "millet", "ragi", "groundnut", "soybean", "sunflower",
        "cotton", "sugarcane", "mango", "banana", "guava", "pomegranate",
        "turmeric", "ginger", "garlic", "coconut", "coffee", "tea",
    )
    found = [name.title() for name in names if re.search(rf"\b{re.escape(name)}s?\b", lowered)]
    return ", ".join(found[:3]) if found else "Unknown"


def chunk_text(text, chunk_size=900, overlap=150):
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = clean_text(text[start:end])
        if len(chunk) >= 40:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def stable_chunk_id(document_id, page_number, chunk_index, text):
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"{document_id}_p{page_number}_c{chunk_index}_{digest}"


def discover_pdfs():
    return sorted(
        os.path.join(root, name)
        for root, _, files in os.walk(RAW_DIR)
        for name in files
        if name.lower().endswith(".pdf")
    )


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_pdf(path):
    document = fitz.open(path)
    extracted = []
    for page_number in range(document.page_count):
        page = document.load_page(page_number)
        text = clean_text(page.get_text("text"))
        if len(text) < 30:
            try:
                import pytesseract
                from PIL import Image
                import io
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                text = clean_text(pytesseract.image_to_string(image, lang="eng+hin+tel"))
            except Exception:
                text = ""
        extracted.append((page_number + 1, text))
    document.close()
    return extracted


def load_existing_chunks():
    if not os.path.exists(CHUNKS_PATH):
        return []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize_existing_chunk(chunk, index):
    text = clean_text(str(chunk.get("text", "")))
    source = str(chunk.get("source") or chunk.get("source_name") or "Unknown")
    return {
        "document_id": chunk.get("document_id") or source,
        "chunk_id": chunk.get("chunk_id") or f"legacy_chunk_{index}",
        "source_name": source,
        "source": source,
        "page": int(chunk.get("page") or chunk.get("page_number") or 0),
        "page_number": int(chunk.get("page") or chunk.get("page_number") or 0),
        "crop_name": chunk.get("crop_name") or "Unknown",
        "crop_category": chunk.get("crop_category") or "General Agriculture",
        "topic": chunk.get("topic") or "Unknown",
        "language": chunk.get("language") or detect_language(text),
        "region": chunk.get("region") or "Unknown",
        "publication_year": chunk.get("publication_year") or "Unknown",
        "text": text,
        "crop_scope": chunk.get("crop_scope") or "other_or_unknown",
    }


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    pdf_files = discover_pdfs()
    manifest = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
            manifest = json.load(file)

    existing = load_existing_chunks()
    existing_by_source = {}
    for chunk in existing:
        source = str(chunk.get("source") or chunk.get("source_name") or "Unknown")
        existing_by_source.setdefault(source, []).append(chunk)

    final_chunks = []
    report_documents = []
    failed = []
    skipped_duplicates = 0

    for path in pdf_files:
        source_name = os.path.basename(path)
        digest = file_hash(path)
        if manifest.get(source_name, {}).get("sha256") == digest:
            legacy = existing_by_source.get(source_name, [])
            if legacy:
                final_chunks.extend(normalize_existing_chunk(c, i) for i, c in enumerate(legacy))
                skipped_duplicates += len(legacy)
                report_documents.append({
                    "document_name": source_name,
                    "status": "unchanged",
                    "pages": manifest[source_name].get("pages", 0),
                    "chunks": len(legacy),
                })
                continue

        try:
            pages = extract_pdf(path)
            document_id = hashlib.sha256(digest.encode("utf-8")).hexdigest()[:16]
            document_chunks = []
            for page_number, page_text in pages:
                if not page_text:
                    continue
                category = detect_crop_category(page_text)
                crop_name = detect_crop_name(page_text)
                language = detect_language(page_text)
                for chunk_index, chunk in enumerate(chunk_text(page_text)):
                    chunk_id = stable_chunk_id(document_id, page_number, chunk_index, chunk)
                    document_chunks.append({
                        "document_id": document_id,
                        "chunk_id": chunk_id,
                        "source_name": source_name,
                        "source": source_name,
                        "page": page_number,
                        "page_number": page_number,
                        "crop_name": crop_name,
                        "crop_category": category,
                        "topic": "Unknown",
                        "language": language,
                        "region": "Unknown",
                        "publication_year": "Unknown",
                        "text": chunk,
                        "crop_scope": crop_name.lower().replace(" ", "_") if crop_name != "Unknown" else "other_or_unknown",
                    })
            final_chunks.extend(document_chunks)
            manifest[source_name] = {
                "sha256": digest,
                "pages": len(pages),
                "chunks": len(document_chunks),
                "processed_at": datetime.now(timezone.utc).isoformat(),
            }
            report_documents.append({
                "document_name": source_name,
                "status": "processed",
                "pages": len(pages),
                "chunks": len(document_chunks),
            })
        except Exception as error:
            failed.append({"document_name": source_name, "reason": str(error)})

    if not final_chunks:
        raise RuntimeError("No valid document chunks were generated.")

    for index, chunk in enumerate(final_chunks):
        if not chunk.get("chunk_id"):
            chunk["chunk_id"] = f"chunk_{index}"

    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(final_chunks, file, ensure_ascii=False, indent=2)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)

    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    embeddings = model.encode(
        ["passage: " + str(chunk["text"]) for chunk in final_chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    ids = [str(chunk["chunk_id"]) for chunk in final_chunks]
    documents = [str(chunk["text"]) for chunk in final_chunks]
    metadatas = [{
        "source": str(chunk["source_name"]),
        "page": int(chunk["page_number"]),
        "crop_scope": str(chunk["crop_scope"]),
        "crop_category": str(chunk["crop_category"]),
        "crop_name": str(chunk["crop_name"]),
        "language": str(chunk["language"]),
        "document_id": str(chunk["document_id"]),
    } for chunk in final_chunks]
    batch_size = 400
    for start in range(0, len(final_chunks), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            embeddings=embeddings[start:end].tolist(),
        )

    category_counts = Counter(chunk["crop_category"] for chunk in final_chunks)
    language_counts = Counter(chunk["language"] for chunk in final_chunks)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_pdf_files": len(pdf_files),
        "processed_documents": len(report_documents),
        "failed_documents": failed,
        "total_pages": sum(item["pages"] for item in report_documents),
        "total_chunks": len(final_chunks),
        "duplicate_chunks_skipped": skipped_duplicates,
        "documents": report_documents,
        "categories": dict(category_counts),
        "languages": dict(language_counts),
        "chroma_collection": COLLECTION_NAME,
        "chroma_record_count": collection.count(),
        "embedding_model": EMBEDDING_MODEL_NAME,
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
