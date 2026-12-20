# 01 - Basic (naive) vector RAG

The baseline every other technique is compared against.

```
PDF ──> pages ──> chunks (1000 chars, 200 overlap) ──> embeddings ──> Chroma
                                                                        │
question ──> embedding ──> top-5 nearest chunks (cosine) ───────────────┘
                                   │
                                   └──> prompt (context + question) ──> LLM ──> answer
```

## Run it

```bash
python data/download.py                    # once
python 01-basic/rag.py --build             # chunk + embed + store (once per provider)
python 01-basic/rag.py "Which Article abolishes untouchability?"
python eval/evaluate.py 01-basic           # score on the 20 eval questions
```

## Key ideas

- **Chunking:** fixed-size character windows that prefer to break at a paragraph or sentence. Overlap keeps an Article that crosses a boundary intact in at least one chunk.
- **Embeddings:** each chunk becomes a vector; similar meaning means nearby vectors.
- **Retrieval:** the question is embedded the same way, and the 5 closest chunks by cosine distance are returned.
- **Generation:** the chunks are pasted into the prompt, and the LLM is told to answer only from them and cite Articles.

## Where it breaks (and what the next folders fix)

- Exact lookups like "Article 21A" depend on the embedding noticing a number, which it often doesn't. **02-hybrid** adds BM25 keyword search.
- The top 5 by vector distance are not always the 5 most relevant. **03-reranking** re-scores them with a cross-encoder.
- Vague or badly worded questions retrieve poorly. **04-query-rewriting** fixes the query first.

## Results

| Provider | Retrieval hit-rate | Answer accuracy |
|----------|--------------------|-----------------|
| - | - | - |

_Fill in after running `python eval/evaluate.py 01-basic`._
