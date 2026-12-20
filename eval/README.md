# Evaluation

`questions.json` holds 20 questions about the Constitution of India. Each has:

- `answer`: the known correct answer
- `articles`: the Article(s) the answer comes from
- `answer_keywords`: words a correct answer must contain (`|` separates alternatives, e.g. `65|sixty-five`)

Run any technique against it:

```bash
python eval/evaluate.py 01-basic
python eval/evaluate.py 01-basic --retrieval-only   # skips LLM answer calls
```

- **Retrieval hit-rate:** did any retrieved chunk contain one of the expected Articles?
- **Answer accuracy:** does the answer contain every expected keyword?
