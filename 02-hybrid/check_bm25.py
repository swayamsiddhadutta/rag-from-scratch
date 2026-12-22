"""Check our BM25 against the rank_bm25 library on the real chunks and eval questions.

rank_bm25 uses a slightly different IDF, so we give it ours: the rest of the
formula must then produce identical scores. No API calls.

Usage: python 02-hybrid/check_bm25.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from rank_bm25 import BM25Okapi  # noqa: E402

from bm25 import BM25, tokenize  # noqa: E402
from common.chunking import chunk_pages  # noqa: E402
from common.config import QUESTIONS_PATH  # noqa: E402
from common.pdf_loader import load_pages  # noqa: E402

texts = [c.text for c in chunk_pages(load_pages())]
questions = [q["question"] for q in json.loads(QUESTIONS_PATH.read_text())]
ours = BM25(texts)
library = BM25Okapi([tokenize(t) for t in texts], k1=ours.k1, b=ours.b)
own_idf = dict(library.idf)


def top5(scores) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]


biggest_gap, same_top5 = 0.0, 0
for q in questions:
    mine = ours.scores(q)
    library.idf = own_idf
    same_top5 += top5(mine) == top5(library.get_scores(tokenize(q)))
    library.idf = ours.idf
    biggest_gap = max(biggest_gap, *(abs(a - b) for a, b in zip(mine, library.get_scores(tokenize(q)))))

print(f"{len(questions)} questions x {len(texts)} chunks")
print(f"Same IDF: biggest score difference {biggest_gap:.1e}")
print(f"Library's own IDF: identical top 5 on {same_top5}/{len(questions)} questions")
assert biggest_gap < 1e-9, "BM25 scores do not match rank_bm25"
