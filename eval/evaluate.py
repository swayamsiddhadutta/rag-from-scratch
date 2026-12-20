"""Score a RAG technique on eval/questions.json.

Usage:
    python eval/evaluate.py 01-basic
    python eval/evaluate.py 01-basic --retrieval-only   # no LLM answer calls

Two metrics:
- Retrieval hit-rate: share of questions where a retrieved chunk mentions one of
  the expected Articles (e.g. "17." at the start of a line, or "article 17").
- Answer accuracy: share of answers that contain every expected keyword
  (each keyword may list alternatives separated by "|"). Simple and strict,
  but free and repeatable; an LLM judge can come later.
"""
import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from common.config import QUESTIONS_PATH  # noqa: E402


def load_technique(folder: str):
    path = ROOT / folder / "rag.py"
    spec = importlib.util.spec_from_file_location(f"technique_{folder}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mentions_article(text: str, article: str) -> bool:
    a = re.escape(article)
    patterns = [
        rf"(?m)^\s*{a}\.\s",          # "17. Abolition of Untouchability."
        rf"(?i)\barticles?\s+{a}\b",  # "article 17"
    ]
    return any(re.search(p, text) for p in patterns)


def answer_correct(answer: str, keywords: list[str]) -> bool:
    low = answer.lower()
    return all(any(alt.lower() in low for alt in kw.split("|")) for kw in keywords)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("technique", help="Folder name, e.g. 01-basic")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    technique = load_technique(args.technique)
    questions = json.loads(QUESTIONS_PATH.read_text())
    hits = correct = 0

    for q in questions:
        if args.retrieval_only:
            chunks, reply = technique.retrieve(q["question"], args.k), ""
        else:
            reply, chunks = technique.answer(q["question"], args.k)
        hit = any(mentions_article(c["text"], a) for c in chunks for a in q["articles"])
        ok = answer_correct(reply, q["answer_keywords"]) if reply else False
        hits += hit
        correct += ok
        mark = lambda b: "Y" if b else "-"  # noqa: E731
        print(f"[{q['id']:>2}] retrieval {mark(hit)}  answer {mark(ok)}  {q['question']}")

    n = len(questions)
    print(f"\n{args.technique}: retrieval hit-rate {hits}/{n} ({hits / n:.0%})", end="")
    if not args.retrieval_only:
        print(f", answer accuracy {correct}/{n} ({correct / n:.0%})", end="")
    print()


if __name__ == "__main__":
    main()
