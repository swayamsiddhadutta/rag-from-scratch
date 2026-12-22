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
python eval/evaluate.py 01-basic             # all 32 eval questions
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

OpenAI `text-embedding-3-small` + `gpt-4o-mini`:

| Questions | Retrieval hit-rate | Answer accuracy |
|-----------|--------------------|-----------------|
| 1-20, direct lookups | 17/20 (85%) | 18/20 (90%) |
| 21-32, harder types | 1/9 (11%) | 6/12 (50%) |

The two retrieval rates are not measured the same way: 1-20 need one chunk that mentions the Article, 21-32 need every evidence quote. Three of the harder questions have nothing to retrieve, so they are left out.

Settings: 1000-char chunks, 200 overlap, chunked page by page (1286 chunks), top-5 retrieval, temperature 0.

### Questions 1-20: what the 4 misses really were

| # | Question | Retrieval | Answer | Cause |
|---|----------|-----------|--------|-------|
| 6 | Free and compulsory education age group | miss | correct | **Real retrieval miss.** Article 21A was not in the top 5 (Article 45 and others were). The model answered "six to fourteen, Article 21A" from its own memory, ignoring the "context only" instruction. A correct answer hid bad retrieval. |
| 7 | Supreme Court judge retirement age | miss | correct | **False miss.** The retrieved chunk is Article 124, but its "124." heading was cut off at the chunk boundary, so the checker found no Article number. |
| 15 | Which Article protects life and liberty | hit | wrong | **False miss.** "Article 21 protects life and personal liberty" is correct but lacks the required phrase "procedure established by law". The keyword checker is too strict. |
| 19 | Which body conducts elections | miss | wrong | **Real failure.** Article 324 (Election Commission) was not retrieved; Articles 325-328 were. The model correctly said it didn't know. The question says "conducts elections", the text says "superintendence, direction and control of... elections". |

So there are 2 real retrieval failures (#6 and #19) and 2 problems in the eval itself (#7 and #15).

### Questions 21-32: what happened

| # | Question | Retrieval | Answer | What happened |
|---|----------|-----------|--------|---------------|
| 21 | Chief Election Commissioner's retirement age | n/a | correct | Said "I don't know". |
| 22 | Basic structure doctrine | n/a | correct | Said "I don't know". |
| 23 | Removing the Comptroller and Auditor-General | miss | wrong | Found Article 148 ("in like manner... as a Judge of the Supreme Court") but not Article 124, which holds the procedure. |
| 24 | Removing a High Court judge | miss | correct | Found the Article 124 procedure but not the clause in 217 that points to it, and cited the wrong clause. |
| 25 | Governor's minimum age + Parliament quorum | miss | wrong | No result covered the Governor's age; the model gave up on both parts. |
| 26 | Finance Commission: how often, who chairs it now | hit | wrong | Answered the first part but did not say the current chair is missing. |
| 27 | When was the Rajya Sabha last dissolved | miss | wrong | The text says "Council of States". |
| 28 | What does Article 500 say | n/a | correct | Said "I don't know". |
| 29 | Vice-President vs Rajya Sabha minimum age | miss | correct | **From memory.** The Rajya Sabha age was not in the chunks, and the cited Article was wrong. |
| 30 | Kinds of emergency | miss | wrong | Found Articles 352 and 360, missed 356. |
| 31 | Is property a fundamental right | miss | wrong | Article 300A was not retrieved. |
| 32 | Voting age, asked in Hinglish | miss | correct | **From memory.** Said 18, then said the context did not contain it. |

With one or two questions per type these are hints, not reliable percentages.

### Takeaways

- Direct lookups flatter this pipeline. Indirect references, several-part questions and everyday wording break retrieval first.
- Keyword grading cannot see answers that come from memory (#6, #29, #32). A faithfulness check would.
- A system prompt alone does not keep a model grounded. A model that already knows the Constitution can hide retrieval failures.
- Chunk boundaries split Article headings from their text, which hurts both retrieval and the eval's Article check.
- Keyword grading is cheap and deterministic but gives false misses; an LLM judge would fix #15.
