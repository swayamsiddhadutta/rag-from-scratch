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
- `eval/questions.json` holds 36 questions (20 direct lookups, 16 harder ones) with known answers and the source Article(s)

### How the document is structured

The right-hand path follows one real rule, how a Supreme Court judge is removed, from top to bottom.

```mermaid
flowchart TD
    C["Constitution of India"] --> Pre["Preamble"]
    C --> Part["Parts I to XXII<br/>25 in this PDF, some lettered like IVA"]
    C --> Sch["12 Schedules"]
    C --> App["3 Appendices"]
    Part --> Ch["Chapters<br/>only in Parts V, VI, XI, XII, XIV, XVII"]
    Part --> Art["Articles 1 to 395<br/>501 with lettered ones like 21A"]
    Ch --> Art
    Art --> Cl["Clauses (1), (2), (3)"]
    Cl --> Sub["Sub-clauses (a), (b), (c)"]
    Cl --> Prov["Provisos and Explanations"]

    Part -.-> E1["Part V: The Union"]
    E1 -.-> E2["Chapter IV: The Union Judiciary"]
    E2 -.-> E3["Article 124: Supreme Court"]
    E3 -.-> E4["Clause (4): removal of a judge"]

    style Art stroke-width:4px
```

The **Article** (thick border) is the unit used for chunking and for citations.

## Roadmap

| # | Folder | Technique | What it teaches | Status |
|---|--------|-----------|-----------------|--------|
| 01 | [`01-basic`](01-basic) | Naive vector RAG | Chunking, embeddings, vector store, top-k retrieval, prompt stuffing | Implemented |
| 02 | [`02-hybrid`](02-hybrid) | Hybrid search (BM25 + vectors) | Why keyword search still matters; fusion (RRF) | Implemented |
| 03 | [`03-reranking`](03-reranking) | Retrieve-then-rerank | Cross-encoders vs bi-encoders; precision at the top | Implemented |
| 03b | [`03b-parent-document`](03b-parent-document) | Parent-document retrieval | Search small pieces, answer from whole Articles | Implemented |
| 04 | [`04-query-rewriting`](04-query-rewriting) | Query rewriting (rewording, HyDE) | Searching in the document's own words | Implemented |
| 05 | [`05-agentic`](05-agentic) | Agentic RAG | LLM reads what was found and looks up what is missing; tool use; multi-hop | Implemented |
| 06 | [`06-graph`](06-graph) | GraphRAG | Entity/relationship extraction; graph traversal for connected questions | Planned |

## How it fits together

Each technique adds one step to the one before it. They share the same index and the same answer prompt.

```mermaid
flowchart TD
    subgraph Indexing["Indexing (once)"]
        PDF["Constitution PDF"] --> Split["Split into chunks<br/>by page or by Article"]
        Split --> Embed["Embed each chunk"]
        Embed --> DB[("Chroma index")]
    end

    Q["Question"] --> Vec["Vector search<br/>(meaning)"]
    Q --> BM["BM25 keyword search<br/>(exact words)"]
    DB --> Vec
    DB --> BM

    Vec -->|"01 basic: top 5"| Prompt["Prompt = rules + retrieved text + question"]
    Vec -->|top 20| RRF["Merge ranks (RRF)"]
    BM -->|top 20| RRF
    RRF -->|"02 hybrid: top 5"| Prompt
    Vec -->|top 20| CE["Cross-encoder reranks<br/>both lists"]
    BM -->|top 20| CE
    CE -->|"03 reranking: top 5"| Prompt
    CE -->|top 5| Par["Swap each piece for<br/>its whole Article"]
    Par -->|"03b parent-document"| Prompt
    Q -.->|"04 only"| RW["LLM rewrites the question"]
    RW -.->|"searched and reranked too"| CE
    Prompt -.->|"05 only: something missing?"| AG["LLM looks it up<br/>at most 3 times"]
    AG -.-> Prompt
    Prompt --> LLM["LLM"] --> A["Answer with Article numbers"]
```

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
├── 03b-parent-document/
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

### Same pipelines, one Article per chunk

The table above uses fixed-size chunks cut page by page. [`common/article_chunking.py`](common/article_chunking.py) cuts at each Article instead, starts every piece with the Article number and title, and leaves out the contents pages and amendment footnotes. Models, prompt, top 5 and the 1000-character limit are unchanged. One run each:

| Technique | Retrieval 1-20 | Retrieval 21-32 | Answers 1-20 | Answers 21-32 |
|-----------|----------------|-----------------|--------------|---------------|
| 01 Basic | 17 → 19 / 20 | 1 → **6** / 9 | 18 → 18 / 20 | 6 → 6 / 12 |
| 02 Hybrid | 16 → 19 / 20 | 3 → 2 / 9 | 18 → 18 / 20 | 5 → 4 / 12 |
| 03 Reranking | 18 → **20** / 20 | 5 → **6** / 9 | 18 → **19** / 20 | 6 → 6 / 12 |

- **Better chunks did more for plain vector search than hybrid search or reranking had.** Its retrieval on the harder questions went from 1/9 to 6/9.
- **Hybrid search is now worse than vectors alone.** BM25 ranks several of the right Articles low (45th to 75th), and RRF gives both lists equal weight.
- **Answers on the harder questions did not improve.** With reranking, #24, #26 and #27 have all their evidence and are still marked wrong, so the prompt or the model was the next thing to look at (see below).
- Part of the gain on 1-20 comes from the checker, which looks for an Article number that every chunk now carries. Checked against exact quotes instead, 01 and 02 each gain one question and 03 gains none.

```bash
CHUNKING=articles python 01-basic/rag.py --build      # separate index, the page-based one is kept
CHUNKING=articles python eval/evaluate.py 03-reranking
```

```mermaid
xychart-beta
    title "Length of the 501 Articles"
    x-axis "Characters" ["0-500", "500-1k", "1k-1.5k", "1.5k-2k", "2k-2.5k", "2.5k-3k", "3k-3.5k", "3.5k-4k", "over 4k"]
    y-axis "Articles" 0 --> 180
    bar [152, 167, 102, 30, 16, 15, 3, 7, 9]
```

Why 1000 characters: it is a common default, kept here so that only the cut points change. It holds 319 of the 501 Articles (64%) whole; the median Article is 758 characters and the longest 7829. A limit of 2000 would hold 90%.

### Same passages, better answer prompt

The first prompt only said: use the context, cite Articles, say you don't know if the answer is not there. The current one (`SYSTEM_PROMPT` in [`01-basic/rag.py`](01-basic/rag.py)) also asks for every condition, partial answers, and a correction when the question is based on a mistake. **The two tables above were measured with the first prompt.** Here both prompts got exactly the same retrieved passages, so retrieval is unchanged:

| Technique | Chunks | Answers 1-20 | Answers 21-32 |
|-----------|--------|--------------|---------------|
| 01 Basic | Articles | 18 → 19 / 20 | 6 → **9** / 12 |
| 02 Hybrid | Articles | 18 → 18 / 20 | 4 → 6 / 12 |
| 03 Reranking | Articles | 19 → **20** / 20 | 6 → **9** / 12 |
| 03 Reranking | Pages | 18 → 19 / 20 | 6 → 7 / 12 |

- With reranking on Article chunks, #24, #26 and #27 are now right, in both of two runs. The other rows are one run each.
- Not every change is a gain. With hybrid, #29 is right only because the model remembered Article 84, and #19 was lost. On page chunks, #29 went from right to wrong.
- The prompt was tuned on questions 21-32, so 8 new questions were asked afterwards. Two "I don't know" answers became correct ones, and one became an overreach: the passages do not say whether voting is a fundamental right, but the answer says it is not.
- **A prompt reduces answers from memory but does not stop them.** On #31 the model still used the 44th Amendment from memory in one of two runs.

### Whole Articles, query rewriting, then an agent

[`03b-parent-document`](03b-parent-document) finds pieces exactly as `03-reranking` does, then gives the LLM the whole Article each one came from. Four questions (33-36) were added because `03-reranking` fails on them. Three runs each, Article chunks, current prompt:

| Technique | Answers 1-20 | Answers 21-32 | Answers 33-36 |
|-----------|--------------|---------------|---------------|
| 03 Reranking | 20, 20, 20 / 20 | 9, 9, 9 / 12 | 0, 0, 0 / 4 |
| 03b Parent-document | 19, 19, 20 / 20 | 9, 9, 9 / 12 | **2, 2, 2** / 4 |
| 04 Query rewriting | 20, 20, 20 / 20 | 9, 9, 9 / 12 | **4, 3, 3** / 4 |
| 05 Agentic | 20, 20, 20 / 20 | **12, 11, 11** / 12 | 3, 3, 3 / 4 |

- **Whole Articles fix answers built from half an Article, and nothing else.** The 32 earlier questions did not improve.
- **They cannot help when no piece of the Article makes the top 5**, as with #36 on President's Rule.
- **[`04-query-rewriting`](04-query-rewriting) fixes that one** by also searching with a rewritten question, which names Article 356, then using whole Articles. Neither step is enough alone.
- **[`05-agentic`](05-agentic) follows references.** For #23 it reads "as a Judge of the Supreme Court" in Article 148 and looks up Article 124. It also takes about twice as long, costs about three times as much, and most of its lookups are not needed.

## License

MIT
