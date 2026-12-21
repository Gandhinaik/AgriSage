
# AgriSage
## Advanced Multilingual Agricultural RAG Assistant

### 1. Project Overview

AgriSage is an AI-powered multilingual agricultural question-answering
system designed to provide reliable information about chilli cultivation,
pests, diseases, symptoms and management.

The system supports English, Telugu and Hindi.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant
information from agricultural PDF documents and generate grounded answers
with source citations.

### 2. Knowledge Sources

The initial knowledge base contains three agricultural PDF documents:

1. Horticulture-CPG-2020 page 2.pdf
2. VegetableCropsenglish_ 3.pdf
3. chilienglish_ page one.pdf

Total extracted pages: 481
Total extracted characters: 879,208

### 3. System Methodology

The system follows these stages:

1. PDF ingestion and text extraction.
2. Text cleaning and preprocessing.
3. Document chunking.
4. Multilingual embedding generation using multilingual-e5-base.
5. Vector storage using ChromaDB.
6. Hybrid retrieval using semantic search and BM25.
7. Reciprocal Rank Fusion.
8. Cross-encoder reranking using bge-reranker-v2-m3.
9. Grounded answer generation using Gemini.
10. Source citation and evaluation.

### 4. Multilingual Evaluation

A manually prepared dataset of 21 questions was used.

- English: 7 questions
- Telugu: 7 questions
- Hindi: 7 questions

Seven agricultural topics were tested:

- Broad mite
- Thrips
- Whitefly
- Leaf curl
- Fusarium wilt
- Powdery mildew
- Anthracnose

### 5. Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Topic Detection Accuracy | 100% |
| Topic Retrieval Hit Rate | 100% |
| Average Topic Recall@K | 95.24% |
| Answer Generation Success | 100% |
| Language Script Pass Rate | 100% |
| Citation Presence Rate | 100% |

### 6. Interpretation

All 21 questions were successfully matched to their expected topics
and retrieved at least one manually identified relevant passage.

The average topic Recall@K was 95.24%.

All 21 answer-generation requests eventually succeeded after retrying
one temporary Gemini API 503 error.

All generated answers passed the script-presence and citation-presence
checks after the retry.

### 7. Limitations

1. Evaluation used only 21 manually prepared questions.
2. Citation presence does not guarantee factual claim support.
3. Script detection does not establish translation quality.
4. Evaluation needs a larger and independently reviewed test dataset.
5. The current knowledge base focuses on chilli cultivation.
6. Gemini API availability and rate limits can affect generation.

### 8. Future Enhancements

1. Add more crops and agricultural knowledge sources.
2. Improve multilingual symptom and management intent detection.
3. Add speech-based question answering.
4. Improve answer-quality evaluation with human reviewers.
5. Deploy the application using Streamlit.
6. Add user feedback and answer-rating features.

### 9. Conclusion

AgriSage demonstrates how Retrieval-Augmented Generation can be used
to build a multilingual agricultural question-answering assistant.

The preliminary evaluation shows promising topic detection, retrieval,
answer generation and citation-presence results across English,
Telugu and Hindi.

The system provides a foundation for further development into a
larger and more comprehensive agricultural advisory assistant.
