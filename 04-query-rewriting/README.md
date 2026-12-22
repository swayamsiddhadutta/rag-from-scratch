# 04 - Query rewriting

People say "President's Rule". The Constitution says "failure of constitutional machinery in States". Here an LLM first rewrites the question to sound closer to the document, and both versions are searched.

```mermaid
flowchart LR
    Q["Question"] --> S1["Search + rerank"]
    Q --> W["LLM rewrites it"]
    W --> S2["Search + rerank"]
    S1 --> T["Take turns<br/>top 5 pieces"]
    S2 --> T
    T --> P["Whole Articles<br/>(03b)"] --> L["LLM"]
    Q --> L
```

## Run it

```bash
export CHUNKING=articles
python 01-basic/rag.py --build             # index the pieces (once)
python 03b-parent-document/rag.py --build  # save the whole Articles (once)
python 04-query-rewriting/rag.py "What is the longest President's Rule can last?"
python 04-query-rewriting/rag.py --show-query "What is the longest President's Rule can last?"
python eval/evaluate.py 04-query-rewriting
QUERY_MODE=hyde python eval/evaluate.py 04-query-rewriting
```

## Key ideas

- **Two kinds of rewrite.** `reword` describes the question in constitutional terms. `hyde` writes a made-up passage that would answer it and searches with that. Either way the text is thrown away after the search, and the answer is written from the original question.
- **The rewriter never sees the document.** It relies on what the LLM learned in training. That works for a famous public text, and would not for a company's private jargon.
- **Keep the original question.** Searching only with the reworded one dropped questions 1-20 from 20/20 to 17/20. One rewrite turned "Money Bill" into "Financial Bill", which is something else.
- **Rerank each version against itself.** The reranker is confused by everyday names too, so scoring everything against the original question would undo the rewrite.

## Results

Article chunks, `text-embedding-3-small` + `gpt-4o-mini`, top 5 pieces, three runs each:

| | 03 Reranking | 03b Parent-document | 04 reword | 04 HyDE |
|---|---|---|---|---|
| Answers, 1-20 | 20, 20, 20 | 19, 19, 20 | **20, 20, 20** | 19, 19, 19 |
| Answers, 21-32 (of 12) | 9, 9, 9 | 9, 9, 9 | 9, 9, 9 | 9, 10, 10 |
| Answers, 33-36 (of 4) | 0, 0, 0 | 2, 2, 2 | **4, 3, 3** | 3, 3, 4 |
| **Total (of 36)** | 29, 29, 29 | 30, 30, 31 | **33, 32, 32** | 31, 32, 33 |

Questions 33-36 were chosen because `03-reranking` fails on them, so the gain there is larger than a typical one.

- **#36 (President's Rule) is fixed in all six runs, and it takes both steps.** The rewrite gets one piece of Article 356 into the top 5; `03b` brings in the rest. With pieces alone, no rewrite had all the evidence in the top 5.
- **Rewording is the default** because it did not lose anything. HyDE lost #5 in all three runs: the model had 12 and 238 but would not add them. Its passages also vary more, so the retrieved text differed between runs on 16 of 36 questions, against 7 for rewording.
- **HyDE sometimes finds more.** It fixed #30 once and #31 once in three runs. That is not reliable enough to count as solved.

### What was tried first

Compared on search only: is all the evidence in what the LLM would read? Each row uses 5 pieces swapped for whole Articles. The unseen questions are not part of the eval and were not used to write the prompts; the 17 with several parts mostly worked already.

| Searched with | 1-20 | 21-32 | 33-36 | 10 unseen, short | 17 unseen, several parts |
|---|---|---|---|---|---|
| Original question | 20/20 | 6/9 | 3/4 | 9/10 | 17/17 |
| Original + reworded | 20/20 | 6/9 | **4/4** | **10/10** | 17/17 |
| Original + HyDE | 20/20 | 6/9 | **4/4** | **10/10** | 17/17 |
| Original + question split into parts | 20/20 | 6/9 | 3/4 | 9/10 | 17/17 |

- **"Make it formal" is not enough.** The first prompt only asked for formal wording, and gave back "the maximum duration for which President's Rule may be continued". It fixed nothing. Asking which legal subject is meant is what worked, though not in the way planned: the rewrite still says "President's Rule" but adds "under Article 356". Every piece starts with its Article number, so that is enough to find it. The LLM is recalling the Article number from its training, which is also how it could go wrong.
- **Splitting the question was left out.** Without whole Articles it does fix #33 (three questions in one), but whole Articles already fix that without extra searches.

## Where it breaks (and what the next folders fix)

- **#23, removing the Comptroller.** Article 148 says "like a Judge of the Supreme Court", which means Article 124. The question's wording is fine; a link has to be followed. **05-agentic** or **06-graph** can.
- **#30, kinds of emergency.** Article 356 is one of three, and the question gives no hint that one is missing.
- **#31, property.** Article 300A is rarely found, and with rewording the model answers from memory: correct, but not supported by what it was given.
- **#34, financial emergency.** The Money Bills clause is always in the prompt and often left out of the answer.
- **Cost.** One more short LLM call and twice the searching and reranking per question.
