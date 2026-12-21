# AgriSage

AgriSage is a multilingual agricultural assistant built with Streamlit, Gemini, Multilingual-E5, ChromaDB, BM25, Reciprocal Rank Fusion, BGE reranking, and hands-free browser voice capture.

## Architecture

```text
Farmer question
  -> language detection
  -> E5 query embedding
  -> ChromaDB semantic retrieval
  -> BM25 keyword retrieval
  -> Reciprocal Rank Fusion
  -> BGE reranking
  -> agricultural reasoning
  -> Gemini grounded answer
  -> source citations
  -> optional text-to-speech
```

## Included project data

- `data/raw/`: source PDF documents.
- `data/processed/agrisage_tagged_chunks.json`: tagged chunk records.
- `chroma_db/`: bundled persistent ChromaDB database.
- `assets/`: logo, styles, images, and India GeoJSON.
- `data/evaluation/`: ingestion and application evaluation reports.

The app loads the existing `agrisage_agriculture_v3` collection. The embedding and reranker models are downloaded by `sentence-transformers` into the runtime cache on first use.

## Folder structure

```text
app.py
kpp.py
agrisage_backend.py
agrisage_reasoning.py
agrisage_intent.py
agrisage_diagnosis.py
agrisage_conversation.py
agrisage_prompts.py
agrisage_citations.py
agrisage_research.py
voice_utils.py
crop_assets.py
subject_assets.py
document_utils.py
dashboard_components.py
ingest_documents.py
assets/
data/
chroma_db/
.streamlit/
tests/
```

The Streamlit entry point is `app.py`. It executes the existing `kpp.py` dashboard and preserves all supporting modules.

## Local installation

Python 3.12 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create local secrets using the safe template:

```powershell
copy .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Then replace the placeholder in `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "your-real-key"
```

Run:

```powershell
streamlit run app.py
```

## Streamlit Community Cloud

1. Push this folder to GitHub.
2. Choose `app.py` as the main file.
3. Select Python 3.12 if the hosting UI exposes a Python selector.
4. Open **App settings -> Secrets**.
5. Add:

```toml
GEMINI_API_KEY = "your-real-key"
```

6. Deploy.

Never commit `.streamlit/secrets.toml`.

## Environment variables

Optional:

- `GEMINI_API_KEY`
- `AGRISAGE_GEMINI_TEMPERATURE` (default `0.2`)
- `AGRISAGE_GEMINI_MAX_TOKENS` (default `1200`)

Streamlit secrets are preferred on Community Cloud.

## Voice support

The browser microphone requires localhost or HTTPS and microphone permission. Voice activity detection runs in the browser. Speech recognition uses Google Speech Recognition through `SpeechRecognition`; gTTS generates MP3 answer audio.

Both services require network access in the deployment runtime.

## Verification commands

```powershell
python -m compileall -q app.py kpp.py agrisage_backend.py
python -m unittest discover -s . -p "test_*.py"
streamlit run app.py
```

## Deployment limitations

- Community Cloud storage is ephemeral; uploaded runtime state is not guaranteed to persist.
- Hugging Face model downloads occur on startup or first use and need enough memory and startup time.
- Bundled ChromaDB remains read-only unless ingestion is run in a writable environment.
- Google Speech Recognition and gTTS need outbound network access.
- Microphone access only works on localhost or HTTPS.
- TTS autoplay can be blocked by browser autoplay policies; a manual player remains available.
- The PDF ingestion OCR fallback requires Tesseract to be installed separately on deployment systems.
