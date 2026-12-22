"""Score a RAG technique on eval/questions.json.

Usage:
    python eval/evaluate.py 01-basic
    python eval/evaluate.py 01-basic --retrieval-only   # no LLM answer calls
    python eval/evaluate.py 01-basic --ids 21-32        # only some questions

Two metrics, reported overall and per category:
- Retrieval hit-rate: share of questions where all the evidence was retrieved.
  Questions with "evidence" need every quote to appear in a retrieved chunk.
  The others need a chunk that mentions an expected Article (e.g. "17." at the
  start of a line, or "article 17"). Unanswerable questions have nothing to
  retrieve, so they are left out of this metric.
- Answer accuracy: share of answers that contain every expected keyword
  (each keyword may list alternatives separated by "|"). With "expect_refusal"
  the answer must also say that the document does not cover it. Simple and
  strict, but free and repeatable; an LLM judge can come later.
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


def normalize(text: str) -> str:
    """Lowercase, straighten apostrophes and collapse whitespace (PDF lines wrap mid-sentence)."""
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def retrieval_hit(q: dict, chunks: list[dict]) -> bool | None:
    """True/False, or None when the document holds no evidence to retrieve."""
    if q.get("evidence"):
        texts = [normalize(c["text"]) for c in chunks]
        return all(any(normalize(quote) in t for t in texts) for quote in q["evidence"])
    if not q["articles"]:
        return None
    return any(mentions_article(c["text"], a) for c in chunks for a in q["articles"])


# Ways a model says "this is not in the document".
REFUSAL = re.compile(
    r"\b(?:don't|do not|doesn't|does not|didn't|did not) (?:\w+ ){0,2}?"
    r"(?:know|have|contain|state|specify|mention|provide|say|include|define|exist|cover|indicate)\b"
    r"|\bnot (?:\w+ ){0,2}?(?:stated|specified|mentioned|provided|contained|included|defined|covered|available)\b"
    r"|\bnot in the (?:provided |given )?(?:text|context|document|constitution)\b"
    r"|\bno (?:information|mention|article \d+)\b"
)


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(normalize(answer)))


def answer_correct(answer: str, keywords: list[str], expect_refusal: bool = False) -> bool:
    low = normalize(answer)
    if expect_refusal and not is_refusal(answer):
        return False
    return all(any(alt.lower() in low for alt in kw.split("|")) for kw in keywords)


def parse_ids(spec: str) -> set[int]:
    """"3,21-23" -> {3, 21, 22, 23}"""
    ids: set[int] = set()
    for part in spec.split(","):
        first, _, last = part.partition("-")
        ids.update(range(int(first), int(last or first) + 1))
    return ids


def rate(results: list[bool]) -> str:
    return f"{sum(results)}/{len(results)} ({sum(results) / len(results):.0%})" if results else "n/a"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("technique", help="Folder name, e.g. 01-basic")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--ids", type=parse_ids, help="Only these question ids, e.g. 21-32 or 3,7")
    args = parser.parse_args()

    technique = load_technique(args.technique)
    questions = json.loads(QUESTIONS_PATH.read_text())
    if args.ids:
        questions = [q for q in questions if q["id"] in args.ids]
    if not questions:
        parser.error("no questions match --ids")
    # category -> (retrieval results, answer results)
    scores: dict[str, tuple[list[bool], list[bool]]] = {}
    mark = {True: "Y", False: "-", None: "n/a"}

    for q in questions:
        category = q.get("category", "direct")
        hits, correct = scores.setdefault(category, ([], []))
        if args.retrieval_only:
            chunks, reply = technique.retrieve(q["question"], args.k), ""
        else:
            reply, chunks = technique.answer(q["question"], args.k)
        hit = retrieval_hit(q, chunks)
        if hit is not None:
            hits.append(hit)
        line = f"[{q['id']:>2}] retrieval {mark[hit]:<3}"
        if not args.retrieval_only:
            ok = answer_correct(reply, q["answer_keywords"], q.get("expect_refusal", False))
            correct.append(ok)
            line += f"  answer {mark[ok]}"
        print(f"{line}  {q['question']}")

    all_hits = [h for hits, _ in scores.values() for h in hits]
    all_correct = [c for _, correct in scores.values() for c in correct]
    print(f"\n{args.technique}")
    for name, hits, correct in [*((n, *s) for n, s in scores.items()), ("overall", all_hits, all_correct)]:
        line = f"  {name:<16} retrieval {rate(hits):<13}"
        if not args.retrieval_only:
            line += f"  answers {rate(correct)}"
        print(line.rstrip())


if __name__ == "__main__":
    main()
