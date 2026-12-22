# 05 - Agentic RAG

Article 148 says the Comptroller is removed "in like manner and on the like grounds as a Judge of the Supreme Court". The rule itself is in Article 124, and nothing in the question or in 148 says so. Here the LLM reads what was found, notices what is missing, and looks it up.

```mermaid
flowchart LR
    Q["Question"] --> F["04-query-rewriting<br/>first passages"]
    F --> D{"LLM: is anything<br/>missing?"}
    D -->|"yes, at most 3 times"| T["search(query) or<br/>read_article(number)"]
    T --> D
    D -->|no| A["Same answer prompt"] --> L["LLM"]
```

## Run it

```bash
export CHUNKING=articles
python 01-basic/rag.py --build             # index the pieces (once)
python 03b-parent-document/rag.py --build  # save the whole Articles (once)
python 05-agentic/rag.py "How can the Comptroller and Auditor-General be removed?"
python 05-agentic/rag.py --steps "How can the Comptroller and Auditor-General be removed?"  # show the lookups
python eval/evaluate.py 05-agentic
```

Tool use is only implemented for `LLM_PROVIDER=openai`.

## Key ideas

- **An agent is a loop.** The LLM replies with a tool call or with DONE. The code runs the tool, adds the result to the conversation, and asks again. The tools are the same functions the earlier folders use.
- **It adds one thing.** The first passages come from `04-query-rewriting` and the answer uses the same prompt, so any change in score comes from the extra lookups.
- **The loop has a limit.** Three lookups of three pieces each, so a confused agent cannot run forever or flood the context.
- **It has to say what is missing.** Every tool call has a `missing` field that quotes the words pointing elsewhere. The first version did not have it: the agent searched for the question again and reopened Articles it already held.

## Results

Article chunks, `text-embedding-3-small` + `gpt-4o-mini`, three runs each:

| | 03 Reranking | 03b Parent-document | 04 Rewording | 05 Agentic |
|---|---|---|---|---|
| Answers, 1-20 | 20, 20, 20 | 19, 19, 20 | 20, 20, 20 | 20, 20, 20 |
| Answers, 21-32 (of 12) | 9, 9, 9 | 9, 9, 9 | 9, 9, 9 | **12, 11, 11** |
| Answers, 33-36 (of 4) | 0, 0, 0 | 2, 2, 2 | 4, 3, 3 | 3, 3, 3 |
| **Total (of 36)** | 29, 29, 29 | 30, 30, 31 | 33, 32, 32 | **35, 34, 34** |

The prompt was adjusted once after looking at #23, #30, #31 and #34, so part of this gain is tuning on the test.

### Question by question, against 04

| # | Question | 04 | 05 | Why |
|---|----------|----|----|-----|
| 23 | Removing the Comptroller | 0 of 3 | **3 of 3** | Quotes "as a Judge of the Supreme Court" and searches for that |
| 30 | Kinds of emergency | 0 of 3 | **3 of 3** | Opens Article 356 by number, which it can only know from training |
| 31 | Is property a fundamental right | 0 of 3 | 1 of 3 | By luck: Article 300A was not found in any run |
| 34 | Financial emergency | 1 of 3 | 0 of 3 | The Money Bills clause is in the prompt, the answer leaves it out |

The other 32 questions were right in every run of both.

### Questions outside the eval

One run each. The first two were used while adjusting the prompt, the third was not.

| Question | Needs | Found? |
|---|---|---|
| Removing the Chief Election Commissioner | 324, then 124 | yes |
| Removing a State Election Commissioner | 243K, then the rules for High Court judges | **no** |
| Who is disqualified from a Panchayat | 243F, then 191 | found, but the answer does not list all the grounds |

## Is it worth it?

| Same 4 questions, per question | 04 Rewording | 05 Agentic |
|---|---|---|
| Tokens read | 1,300 | 4,700 |
| Cost | $0.0003 | $0.0009 |

Over the whole eval the agent read about 7,000 tokens and cost about $0.0012 per question.

| Time per answer, 10 questions, one run each | 04 Rewording | 05 Agentic |
|---|---|---|
| Median | 5.1 s | 9.8 s |
| Fastest to slowest | 4.0 to 8.1 s | 6.6 to 15.4 s |

So the agent takes about twice as long. Most of the extra time is spent waiting for the LLM, not searching: even with no lookups it added 1 to 3 seconds just to decide that nothing was missing, and with lookups it added 4 to 9. Measured on a laptop, one question at a time, on #2, 6, 10, 14, 18, 22, 23, 28, 31 and 34.

- **Most lookups are wasted.** The agent looked something up in 91 of 108 runs, about twice per question, and only #23 and #30 clearly needed it. It even checks two more Articles for "Which Article abolishes untouchability?".
- **A sensible next version** would use the agent only when a cheaper check says something is missing.

## Where it breaks (and what the next folder might fix)

- **It does not notice every reference.** The State Election Commissioner question has the same shape as the Comptroller one and still fails.
- **It repeats itself.** On #31 it searched for "fundamental right" and "property" three times. Article 300A never uses the words "fundamental right".
- **It leans on what the model already knows.** Opening Article 356 by number would not work on private documents.
- **A plain link map would not replace it.** A pattern match for "article 124" finds 292 links between Articles, and none of them reaches the missing Article for #23, #30 or #31. **06-graph** would need an LLM to work out the implied ones.
