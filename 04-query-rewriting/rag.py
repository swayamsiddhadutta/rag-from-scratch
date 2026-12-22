"""04 - Query rewriting: search with the question and with a version in the document's own words.

Pipeline:
    question ----------------> search + rerank --+
        |                                        +--> take turns -> top 5 pieces
        +-> LLM rewrites it -> search + rerank --+          -> whole Articles -> prompt -> LLM

Each version is reranked against itself, because the reranker trips over everyday names too.
The answer is always written from the original question.

QUERY_MODE picks the rewrite:
    reword (default)  describe the question in the Constitution's wording
    hyde              write a made-up passage that would answer it, and search with that

Usage (needs the Article chunks):
    export CHUNKING=articles
    python 01-basic/rag.py --build                 # index the pieces (once)
    python 03b-parent-document/rag.py --build      # save the whole Articles (once)
    python 04-query-rewriting/rag.py "What is the longest President's Rule can last?"
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import llm  # noqa: E402

TOP_K = 5
POOL = 40  # up to 20 candidates from each of the two searches

PROMPTS = {
    "reword": """You prepare search queries for the text of the Constitution of India.
The Constitution uses formal legal wording and often does not contain the names people use in daily life.
Work out which constitutional subject the question is about, then write one search query that describes it in the wording the Constitution would use. Replace any popular name with a description of what it means legally. Translate Hindi or Hinglish.
Keep every part of the question. Do not answer it. Reply with the query only.""",
    "hyde": """Write a short passage, at most 80 words, in the style of the Constitution of India that would answer the question. Use formal constitutional wording instead of popular names. It is only used as a search query, so it does not have to be correct. Reply with the passage only.""",
}
MODE = os.getenv("QUERY_MODE", "reword").lower()
if MODE not in PROMPTS:
    raise ValueError(f"QUERY_MODE must be one of {', '.join(PROMPTS)}, not {MODE!r}")


def _load_parent_document():
    # "03b-parent-document" is not a valid module name, so load it by path.
    path = HERE.parent / "03b-parent-document" / "rag.py"
    spec = importlib.util.spec_from_file_location("parent_rag", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


parent = _load_parent_document()


def rewrite(question: str) -> str:
    """One extra LLM call. It sees only the question, never the document."""
    return llm.chat(question, system=PROMPTS[MODE]).strip() or question


def take_turns(rankings: list[list[dict]], k: int) -> list[dict]:
    """Best of each list, then second best of each, and so on, without duplicates."""
    merged: dict[str, dict] = {}
    for rank in range(max(map(len, rankings))):
        for ranking in rankings:
            if rank < len(ranking):
                merged.setdefault(ranking[rank]["id"], ranking[rank])
    return list(merged.values())[:k]


def search(question: str, rewritten: str, k: int = TOP_K) -> list[dict]:
    pieces = take_turns([parent.reranking.retrieve(q, POOL) for q in (question, rewritten)], k)
    return parent.parents(pieces)


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    return search(question, rewrite(question), k)


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Retrieve context and ask the LLM. Same prompt as 01-basic."""
    chunks = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=parent.reranking.hybrid.basic.SYSTEM_PROMPT), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of pieces to retrieve")
    parser.add_argument("--show-query", action="store_true", help="Only print the rewritten query")
    args = parser.parse_args()

    if args.show_query:
        print(rewrite(args.question))
        return
    text, chunks = answer(args.question, args.k)
    print(text)
    print("\nSources: " + ", ".join(f"{c['id']} (page {c['page']})" for c in chunks))


if __name__ == "__main__":
    main()
