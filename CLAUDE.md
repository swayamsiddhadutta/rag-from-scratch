# rag-from-scratch
Goal: learn and implement different RAG types, one folder each, as a public portfolio.

## Order
01-basic → 02-hybrid (BM25 + vectors) → 03-reranking → 04-query-rewriting → 05-agentic → 06-graph.
Run each one on the 20 eval questions before starting the next, and compare scores.

## Rules
- Everything in English: code, comments, questions, READMEs.
- Python. LLM: OpenAI or free Gemini key (LLM_PROVIDER in .env). Vector store: Chroma or FAISS.
- Dataset: Constitution of India (English PDF), fetched by data/download.py, not committed.
- Shared code in common/, eval in eval/ (questions.json + evaluate.py <folder>).
- Each folder's README: how it works, where it fails, what the next technique fixes.
- Learning first: explain the concept, then write code. Ask before big changes.
