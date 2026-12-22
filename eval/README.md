# Evaluation

`questions.json` holds 36 questions about the Constitution of India. Questions 1-20 are direct
lookups; 21-36 are harder, one to three per type. Each has:

- `answer`: the known correct answer
- `articles`: the Article(s) the answer comes from
- `answer_keywords`: words a correct answer must contain (`|` separates alternatives, e.g. `65|sixty-five`)

Questions 21-36 also have:

- `category`: the type of question, so scores can be compared per type (missing means `direct`)
- `evidence`: exact quotes that must all be retrieved. An Article number is not enough here: Article 217 *mentions* Article 124 without containing its text
- `expect_refusal`: the answer must say that the document does not cover it (all or part of the question)

Run any technique against it:

```bash
python eval/evaluate.py 01-basic
python eval/evaluate.py 01-basic --retrieval-only   # skips LLM answer calls
python eval/evaluate.py 01-basic --ids 21-32        # only some questions
```

- **Retrieval hit-rate:** was all the `evidence` retrieved? Without `evidence`: did any retrieved chunk mention an expected Article? Fully unanswerable questions are left out
- **Answer accuracy:** does the answer contain every expected keyword, and admit what is missing when `expect_refusal` is set?

Both are printed per category and overall. Questions 33-36 were added because `03-reranking` fails on them, so report them separately from 1-32.

With one to three questions per type, read the category scores as hints, not percentages.
