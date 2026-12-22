"""02 - Hybrid search: BM25 keywords + vectors, merged with RRF.

Pipeline:
    question -> vector search (Chroma) -> top 20 --+
    question -> keyword search (BM25)  -> top 20 --+--> RRF -> top-k -> prompt -> LLM

It reads the index built by 01-basic, so both use the same chunks and embeddings
and any change in score comes from the search itself.

Usage:
    python 01-basic/rag.py --build                 # index the PDF (once)
    python 02-hybrid/rag.py "Is the right to property a fundamental right?"
"""
import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from bm25 import BM25  # noqa: E402
from common import llm  # noqa: E402

TOP_K = 5
CANDIDATES = 20  # how many results each search contributes
RRF_K = 60       # the usual constant; softens the gap between rank 1 and rank 2


def _load_basic():
    # "01-basic" is not a valid module name, so load it by path.
    spec = importlib.util.spec_from_file_location("basic_rag", HERE.parent / "01-basic" / "rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


basic = _load_basic()


@lru_cache(maxsize=1)
def _keyword_index() -> tuple[BM25, list[dict]]:
    """Build BM25 in memory over the chunks stored in 01-basic's Chroma collection."""
    stored = basic._collection().get(include=["documents", "metadatas"])
    if not stored["ids"]:
        raise RuntimeError("Index is empty. Run `python 01-basic/rag.py --build` first.")
    chunks = [
        {"id": id_, "text": doc, "page": meta["page"]}
        for id_, doc, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])
    ]
    return BM25([c["text"] for c in chunks]), chunks


def keyword_search(question: str, k: int = CANDIDATES) -> list[dict]:
    bm25, chunks = _keyword_index()
    return [chunks[i] for i in bm25.top(question, k)]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """Reciprocal rank fusion: each list gives a chunk 1 / (k + rank). Returns id -> score.

    Only positions are used, because BM25 scores and cosine distances are on
    different scales and cannot be added together.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1 / (k + rank)
    return scores


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Return the k best chunks after merging both searches, best first."""
    candidates = max(CANDIDATES, k)
    vector_hits = basic.retrieve(question, candidates)
    keyword_hits = keyword_search(question, candidates)
    vector_ids = [c["id"] for c in vector_hits]
    keyword_ids = [c["id"] for c in keyword_hits]

    by_id = {c["id"]: c for c in vector_hits + keyword_hits}
    scores = rrf([vector_ids, keyword_ids])
    rank_in = lambda ids, id_: ids.index(id_) + 1 if id_ in ids else None  # noqa: E731
    return [
        {
            "id": id_, "text": by_id[id_]["text"], "page": by_id[id_]["page"],
            "score": scores[id_],
            "vector_rank": rank_in(vector_ids, id_),
            "keyword_rank": rank_in(keyword_ids, id_),
        }
        for id_ in sorted(scores, key=scores.get, reverse=True)[:k]
    ]


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Retrieve context and ask the LLM. Same prompt as 01-basic."""
    chunks = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=basic.SYSTEM_PROMPT), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    text, chunks = answer(args.question, args.k)
    print(text)
    print("\nSources (rank in each search):")
    for c in chunks:
        print(f"  page {c['page']:>3}  vector {c['vector_rank'] or '-':>2}  keyword {c['keyword_rank'] or '-':>2}")


if __name__ == "__main__":
    main()
