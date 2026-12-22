# 02 - Hybrid search (BM25 + vectors)

Vector search finds chunks with a similar *meaning*. BM25 finds chunks that share the question's *words*. Hybrid search runs both and merges the two lists.

```
             ┌──> Chroma (vectors)  ──> top 20 ──┐
question ────┤                                   ├──> RRF ──> top 5 ──> prompt ──> LLM
             └──> BM25 (keywords)   ──> top 20 ──┘
```

It reads the index built by `01-basic` and uses the same prompt, so any change in score comes from the search itself.

## Run it

```bash
python 01-basic/rag.py --build             # once, if you haven't already
python 02-hybrid/rag.py "Is the right to property a fundamental right?"
python 02-hybrid/check_bm25.py             # our BM25 against the rank_bm25 library
python eval/evaluate.py 02-hybrid
```

## Key ideas

- **BM25** ([`bm25.py`](bm25.py), written from scratch) adds up a score for each question word found in a chunk:
  - rare words count more: "property" is in 53 of 1286 chunks, "the" is in 1273
  - repeats help less each time (`k1 = 1.5`)
  - long chunks are penalised a little (`b = 0.75`)
- **RRF (reciprocal rank fusion)** merges by position: each list gives a chunk `1 / (60 + rank)`. BM25 scores and cosine distances are on different scales, so adding them directly would make no sense.
- **BM25 needs no embeddings.** It is built in memory at startup, with no extra API calls.

`check_bm25.py` confirms our scores equal `rank_bm25`'s when both use the same IDF. With its own IDF the library ranks differently: it raises the weight of words found in more than half the chunks ("the", "to", "a"), while ours leaves them near zero.

## Results

OpenAI `text-embedding-3-small` + `gpt-4o-mini`, top 5, one run:

| Questions | Retrieval: 01 Basic | Retrieval: 02 Hybrid | Answers: 01 Basic | Answers: 02 Hybrid |
|-----------|---------------------|----------------------|-------------------|--------------------|
| 1-20, direct lookups | 17/20 (85%) | 16/20 (80%) | 18/20 (90%) | 18/20 (90%) |
| 21-32, harder types | 1/9 (11%) | **3/9 (33%)** | 6/12 (50%) | 5/12 (42%) |

Overall this is close to a draw. It fixed three retrieval misses and caused two new ones.

| # | Question | Change | Why |
|---|----------|--------|-----|
| 19 | Which body conducts elections | retrieval and answer fixed | Article 324 was 8th by vector, 1st by BM25. |
| 25 | Governor's age + Parliament quorum | retrieval and answer fixed | The Governor passage was 8th by vector, 5th by BM25. |
| 31 | Is property a fundamental right | retrieval and answer fixed | Article 300A was 7th by vector, 5th by BM25. |
| 3 | Lok Sabha minimum age | retrieval broken | Article 84 was 1st by vector but 22nd by BM25, so chunks that were average in both lists overtook it. |
| 20 | Which Article defines a Money Bill | retrieval broken | Article 110 was 1st by vector, 13th by BM25. The answer was still right. |
| 5 | Maximum size of the Council of States | answer broken | Said 238 (the State representatives) and left out the 12 nominated members. |
| 24 | Removing a High Court judge | answer marked wrong | Gave the right process but left out "proved misbehaviour or incapacity". |
| 29 | Vice-President vs Rajya Sabha age | answer broken | Rajya Sabha passage still missing; the model invented 35. |
| 32 | Voting age, asked in Hinglish | answer marked wrong | Now says "I don't know" instead of answering from memory, which is the more honest answer. |

## Where it breaks (and what the next folders fix)

- **RRF rewards agreement, not relevance.** A chunk ranked 1st in one list can lose to a chunk that is mediocre in both. The right text is usually found, just not in the top 5: for 28 of the 29 questions with evidence, all of it is in one of the two top-20 lists (27 of 29 with vector search alone). **03-reranking** reads those candidates and picks the best 5.
- **Different words still miss.** "Rajya Sabha" is "Council of States" in the text, and the Hinglish question shares no useful word with it. **04-query-rewriting** targets this.
- **Indirect references still miss.** Article 148 says "in like manner... as a Judge of the Supreme Court" without naming Article 124. **05-agentic** or **06-graph** can follow that link.
