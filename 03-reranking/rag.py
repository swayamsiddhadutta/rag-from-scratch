"""03 - Retrieve, then rerank with a cross-encoder.

Pipeline:
    question -> vector search top 20 --+
    question -> BM25 top 20          --+--> up to 40 candidates
             -> cross-encoder scores each one -> top-k -> prompt -> LLM

Same chunks, searches and prompt as 02-hybrid. Only the merging step changes:
the cross-encoder reads the text, where RRF only looked at positions.

Usage:
    python 01-basic/rag.py --build                 # index the PDF (once)
    python 03-reranking/rag.py "Which Article defines a Money Bill?"
"""
import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from common import llm  # noqa: E402
from cross_encoder import CrossEncoder  # noqa: E402

TOP_K = 5
CANDIDATES = 20  # from each search


def _load_hybrid():
    # "02-hybrid" is not a valid module name, so load it by path.
    spec = importlib.util.spec_from_file_location("hybrid_rag", HERE.parent / "02-hybrid" / "rag.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hybrid = _load_hybrid()


@lru_cache(maxsize=1)
def _reranker() -> CrossEncoder:
    return CrossEncoder()


def candidates(question: str) -> list[dict]:
    """Everything either search found, without duplicates."""
    found = hybrid.basic.retrieve(question, CANDIDATES) + hybrid.keyword_search(question, CANDIDATES)
    return list({c["id"]: {"id": c["id"], "text": c["text"], "page": c["page"]} for c in found}.values())


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Return the k candidates the cross-encoder scores highest, best first."""
    found = candidates(question)
    scores = _reranker().scores(question, [c["text"] for c in found])
    ranked = sorted(zip(scores, found), key=lambda pair: pair[0], reverse=True)
    return [{**chunk, "score": score} for score, chunk in ranked[:k]]


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Retrieve context and ask the LLM. Same prompt as 01-basic."""
    chunks = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=hybrid.basic.SYSTEM_PROMPT), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    text, chunks = answer(args.question, args.k)
    print(text)
    print("\nSources: " + ", ".join(f"page {c['page']} ({c['score']:.1f})" for c in chunks))


if __name__ == "__main__":
    main()
