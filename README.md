# RAG from Scratch

A hands-on journey through **Retrieval-Augmented Generation (RAG)** architectures, built one step at a time.
Each folder is a self-contained implementation of one RAG technique, all run on the **same dataset** and scored
against the **same evaluation set**, so you can see exactly what each technique adds.

> Goal: understand *why* each technique exists, not just *how* to call a library.

## Dataset

**The Constitution of India** (official English PDF, published by the Legislative Department, Government of India).
It is long, highly structured (Parts, Articles, Schedules, Amendments) and full of cross-references, which makes it a
great stress test for retrieval: exact article numbers reward keyword search, paraphrased questions reward semantic search,
and "how does X relate to Y" questions reward graph-based approaches.

- `python data/download.py` fetches the PDF into `data/` (see `data/README.md`)
- `eval/questions.json` holds 32 questions (20 direct lookups, 12 harder ones) with known answers and the source Article(s)

## Roadmap

| # | Folder | Technique | What it teaches | Status |
|---|--------|-----------|-----------------|--------|
| 01 | [`01-basic`](01-basic) | Naive vector RAG | Chunking, embeddings, vector store, top-k retrieval, prompt stuffing | Implemented |
| 02 | [`02-hybrid`](02-hybrid) | Hybrid search (BM25 + vectors) | Why keyword search still matters; fusion (RRF) | Implemented |
| 03 | [`03-reranking`](03-reranking) | Retrieve-then-rerank | Cross-encoders vs bi-encoders; precision at the top | Implemented |
| 04 | [`04-query-rewriting`](04-query-rewriting) | Query rewriting (multi-query, HyDE) | Fixing bad questions before retrieval | Planned |
| 05 | [`05-agentic`](05-agentic) | Agentic RAG | LLM decides when/what to retrieve; tool use; multi-hop | Planned |
| 06 | [`06-graph`](06-graph) | GraphRAG | Entity/relationship extraction; graph traversal for connected questions | Planned |

## Stack

- **Language:** Python 3.11+
- **LLM + embeddings:** OpenAI, or a free Google Gemini API key (switchable via `.env`)
- **Vector store:** ChromaDB or FAISS
- **PDF parsing:** `pypdf`
- **Evaluation:** a shared script that runs every technique on `eval/questions.json` and reports retrieval hit-rate and answer correctness

## Repository layout

```
rag-from-scratch/
├── data/                 # Constitution of India PDF (not committed) + download notes
├── eval/                 # Shared evaluation questions and scoring script
├── common/               # Shared helpers: PDF loading, chunking, LLM/embedding clients
├── 01-basic/
├── 02-hybrid/
├── 03-reranking/
├── 04-query-rewriting/
├── 05-agentic/
└── 06-graph/
```

Every technique folder will contain:

- `README.md`: the idea, a diagram, trade-offs, and results on the eval set
- `rag.py`: the implementation
- `notes.md`: what I learned, what surprised me, what broke

## Getting started

```bash
git clone https://github.com/swayamsiddhadutta/rag-from-scratch.git
cd rag-from-scratch
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add OPENAI_API_KEY or GEMINI_API_KEY
python data/download.py
```

## Results

A comparison table across all techniques will live here as each one is completed.

| Technique | Retrieval hit-rate | Answer accuracy | Notes |
|-----------|--------------------|-----------------|-------|
| 01 Basic | 17/20 (85%) | 18/20 (90%) | OpenAI `text-embedding-3-small` + `gpt-4o-mini`, questions 1-20. On the 12 harder ones (21-32): retrieval 1/9, answers 6/12. 2 real retrieval misses (Art. 21A, 324); 2 eval false misses. See [01-basic](01-basic/README.md#results). |
| 02 Hybrid | 16/20 (80%) | 18/20 (90%) | Same models and chunks, questions 1-20. On 21-32: retrieval 3/9, answers 5/12. Fixed 3 retrieval misses, caused 2. See [02-hybrid](02-hybrid/README.md#results). |
| 03 Reranking | 18/20 (90%) | 18/20 (90%) | Adds a local cross-encoder (MiniLM), questions 1-20; both misses are checker errors. On 21-32: retrieval 5/9, answers 6/12. See [03-reranking](03-reranking/README.md#results). |

## License

MIT
