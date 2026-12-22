# 03b - Parent-document retrieval

Search small pieces, but give the LLM the whole Article each piece came from.

```mermaid
flowchart LR
    Q["Question"] --> R["03-reranking<br/>top 5 pieces"]
    R --> N["Article number<br/>of each piece"]
    N --> S[("articles.json<br/>501 whole Articles")]
    S --> P["Each Article once"] --> L["LLM"]
```

Small pieces are easier to match, because each covers one idea. Whole Articles are easier to answer from, because nothing is cut off. This uses each for what it is good at.

## Run it

```bash
export CHUNKING=articles
python 01-basic/rag.py --build             # index the pieces (once)
python 03b-parent-document/rag.py --build  # save the whole Articles (once, no API calls)
python 03b-parent-document/rag.py "How are Supreme Court judges appointed, what qualifications do they need, and how are they removed?"
python eval/evaluate.py 03b-parent-document
```

## Key ideas

- **Search does not change.** Same index, same reranker, same top 5 pieces. Only what the LLM reads changes.
- **The whole Articles have no embeddings.** They are looked up by number, so a JSON file is enough.
- **Each Article appears once.** Five pieces come from 3.7 Articles on average.
- **It only matters for split Articles.** 319 of the 501 fit in one piece already. The Preamble and the Schedules have no parent Article, so their pieces are used as they are.

## Results

Article chunks, `text-embedding-3-small` + `gpt-4o-mini`, three runs each. Retrieval was the same in every run.

| | 03 Reranking | 03b Parent-document |
|---|---|---|
| Retrieval, 1-20 | 20/20 | 20/20 |
| Retrieval, 21-32 | 6/9 | 6/9 |
| Retrieval, 33-36 (new) | 0/4 | **3/4** |
| Answers, 1-20 | 20, 20, 20 / 20 | 19, 19, 20 / 20 |
| Answers, 21-32 | 9, 9, 9 / 12 | 9, 9, 9 / 12 |
| Answers, 33-36 (new) | 0, 0, 0 / 4 | **2, 2, 2** / 4 |
| Average context | 4,000 characters | 6,100 characters (longest 14,300) |

**Questions 33-36 were chosen because `03-reranking` fails on them**, after trying 22 questions, mostly about long Articles. They show what this technique fixes, not how often it helps. On the 32 earlier questions it fixed nothing.

| # | Question | Pieces | Whole Articles |
|---|----------|--------|----------------|
| 33 | Supreme Court judges: appointment, qualifications, removal | wrong qualifications, citing Article 124(3) | right |
| 34 | Financial emergency: approval and powers | leaves out salary cuts and State Money Bills | always has the salary cuts, only sometimes the Money Bills |
| 35 | National emergency: approval, renewal, revocation | leaves out that the Lok Sabha can end it | right |
| 36 | The longest President's Rule can last | "I don't know" | "I don't know" |

### What went wrong on #33

The qualifications are in the second piece of Article 124. Its rank at each step:

| Search text | Vectors | BM25 | Reranker |
|-------------|---------|------|----------|
| The full three-part question | **5th** | 143rd | 9th |
| Only the qualifications part | 1st | 10th | **2nd** |

Vector search had it in the top 5. **The reranker pushed it out**: that piece answers one part of a three-part question, and pieces about High Court judges scored higher. The LLM then answered from what was left, with a confident citation. Parent-document retrieval repairs this because other pieces of Article 124 were still in the top 5. Splitting the question should too, but has not been tested end to end.

## Where it breaks (and what the next folders fix)

- **It cannot expand what is not in the top 5.** #36 and #30 both need Article 356. For #36 search does find it, but the reranker puts its best piece 10th, because the text never says "President's Rule". [**04-query-rewriting**](../04-query-rewriting/README.md) fixes #36.
- **It does not follow references.** #23 needs Article 124, which Article 148 only hints at. **05-agentic** or **06-graph** can.
- **More text is not always used.** On #34 the Money Bills clause was in the prompt every time and often left out of the answer. On #5 (12 + 238 members) the model declined to add the two numbers in two of the three runs, which never happened with pieces.
- **Cost.** About 50% more context on average, and much more when a long Article is found.
