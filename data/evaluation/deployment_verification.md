# AgriSage Deployment Verification

## Package checks

- Final folder structure created.
- ZIP integrity extraction succeeded.
- Python syntax compilation passed.
- ChromaDB opened successfully.
- Bundled chunk count: 1,243.
- Bundled Chroma collection count: 1,243.
- Embedding model loaded successfully.
- BGE reranker loaded successfully.
- Tomato retrieval test returned 5 evidence results.
- English text-to-speech generated 13,824 bytes.
- Telugu text-to-speech generated 16,704 bytes.
- Hands-free test suite: 23 tests passed.
- Packaged test suite: 18 tests passed.
- Streamlit packaged startup: HTTP 200.
- No real API key is included in the deployment package.

## Not fully tested

- Gemini response generation requires a real `GEMINI_API_KEY` secret.
- Google Speech Recognition requires live microphone/browser permission and network access.
- Browser microphone permission and autoplay behavior depend on the deployment origin and browser.
- Community Cloud memory limits and first-start model download time can vary.
