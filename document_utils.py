import os
from pathlib import Path


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(PROJECT_DIR, "data", "raw")


def find_document(document_name):
    if not document_name:
        return None

    expected = Path(document_name).name
    direct = Path(RAW_DIR) / expected
    candidates = [direct]
    candidates.extend(Path(RAW_DIR).rglob(expected))

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def list_indexed_documents(chunks):
    names = sorted({
        str(chunk.get("source_name") or chunk.get("source") or "")
        for chunk in chunks
        if chunk.get("source_name") or chunk.get("source")
    })
    return [
        {
            "name": name,
            "path": find_document(name),
        }
        for name in names
    ]
