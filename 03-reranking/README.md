# 03 - Retrieve, then rerank

`02-hybrid` usually found the right text but ranked it too low. Here a second model reads each candidate and puts the best ones first.

```
             ┌──> Chroma (vectors)  ──> top 20 ──┐
question ────┤                                   ├──> up to 40 candidates ──> cross-encoder ──> top 5 ──> LLM
             └──> BM25 (keywords)   ──> top 20 ──┘
```

The chunks, both searches and the prompt are the same as in `02-hybrid`. Only the merging step changes.

## Run it

```bash
python 01-basic/rag.py --build             # once, if you haven't already
python 03-reranking/rag.py "Which Article defines a Money Bill?"
python eval/evaluate.py 03-reranking
```

The first run downloads the model (about 92 MB) from Hugging Face. After that it runs locally with `onnxruntime`: no API cost, about 0.3 s for 26 chunks on an Apple Silicon Mac.

## Key ideas

- **Bi-encoder (the embeddings):** question and chunk become vectors *separately*. Fast, because chunk vectors are computed once, but the comparison is coarse.
- **Cross-encoder (the reranker):** question and chunk go through the model *together*, so every question word can be compared with every chunk word. More accurate, but too slow for all 1286 chunks, so it only sees the candidates.
- **It replaces RRF.** RRF only knows positions. The cross-encoder reads the text, so a chunk found by one search can still win.
- **It can only reorder.** A chunk that neither search found cannot come back.

Model: [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (6 layers, about 22 million parameters, trained on English web searches). [`cross_encoder.py`](cross_encoder.py) reproduces the example scores on its model card.

## Results

OpenAI `text-embedding-3-small` + `gpt-4o-mini`, top 5, one run each:

| | 01 Basic | 02 Hybrid | 03 Reranking |
|---|----------|-----------|--------------|
| Retrieval, 1-20 (direct lookups) | 17/20 (85%) | 16/20 (80%) | **18/20 (90%)** |
| Retrieval, 21-32 (harder types) | 1/9 (11%) | 3/9 (33%) | **5/9 (56%)** |
| Answers, 1-20 | 18/20 (90%) | 18/20 (90%) | 18/20 (90%) |
| Answers, 21-32 | 6/12 (50%) | 5/12 (42%) | 6/12 (50%) |

Retrieval improved clearly; answers barely moved.

**Both misses on 1-20 are checker errors.** The retrieved chunks for #6 (Article 21A) and #7 (Article 124) contain the answer, but the checker looks for the Article number at the start of a line. In the PDF, 21A is printed as `2[21A.` and the 124 heading is in another chunk. Read by hand, retrieval on 1-20 is 20/20, against 18/20 for `01-basic` and 17/20 for `02-hybrid`, where #7 is the same false miss.

### What changed compared with 02-hybrid

| # | Question | Retrieval | Answer | Why |
|---|----------|-----------|--------|-----|
| 3, 20 | Lok Sabha age; Money Bill | fixed | same | The chunks RRF had pushed down are back. |
| 24 | Removing a High Court judge | fixed | still wrong | Both passages found, but the answer leaves out "proved misbehaviour or incapacity". |
| 27 | Rajya Sabha last dissolved | fixed | still wrong | The passage says "Council of States" and the LLM did not make the connection. |
| 32 | Voting age, asked in Hinglish | fixed | fixed | Now supported by Article 326. The scores of the top chunks were nearly equal (-10.8 to -11.1), so this may be luck. |
| 29 | Vice-President vs Rajya Sabha age | still missing | right, by luck | The Rajya Sabha passage was 9th. The answer cites the wrong Article. |
| 31 | Is property a fundamental right | **broken** | **broken** | The model preferred passages about Fundamental Rights and property; Article 300A fell to 15th. |

## Where it breaks (and what the next folders fix)

- **The LLM is now part of the problem.** On #24, #26 and #27 the evidence was retrieved and the answer was still incomplete or "I don't know". Better retrieval cannot fix those; a better prompt or model might. (Measured later: [a better prompt fixed all three](../README.md#same-passages-better-answer-prompt) on Article chunks.)
- **Indirect references.** For #23 the reranker put Article 124 24th out of 30, because the passage never mentions the Comptroller. Reading one passage at a time cannot follow a link. **05-agentic** or **06-graph** can.
- **Vocabulary.** "Rajya Sabha" is "Council of States" in the text. **04-query-rewriting** targets this.
- **A web-search model on legal text** (#31). A larger or multilingual reranker, or an LLM as reranker, would show how much is left to gain.
