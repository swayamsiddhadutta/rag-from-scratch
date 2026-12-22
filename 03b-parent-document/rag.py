"""03b - Parent-document retrieval: search small pieces, read whole Articles.

Pipeline:
    question -> 03-reranking -> top 5 pieces
             -> Article number of each piece -> whole Articles, each once -> prompt -> LLM

Search is unchanged. Only what the LLM reads changes.

Usage (needs the Article chunks):
    export CHUNKING=articles
    python 01-basic/rag.py --build                 # index the pieces (once)
    python 03b-parent-document/rag.py --build      # save the whole Articles (once, no API calls)
    python 03b-parent-document/rag.py "How are Supreme Court judges removed?"
"""
import argparse
import importlib.util
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import config, llm  # noqa: E402
from common.article_chunking import full_articles  # noqa: E402
from common.pdf_loader import load_pages  # noqa: E402

STORE = HERE / "articles.json"  # Article number -> whole text. No vectors: nothing searches it.
TOP_K = 5

if config.CHUNKING != "articles":
    raise RuntimeError("Parent-document retrieval needs Article chunks. Run it with CHUNKING=articles.")


def _load_reranking():
    # "03-reranking" is not a valid module name, so load it by path.
    path = HERE.parent / "03-reranking" / "rag.py"
    spec = importlib.util.spec_from_file_location("reranking_rag", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))  # rag.py imports cross_encoder from its own folder
    spec.loader.exec_module(module)
    return module


reranking = _load_reranking()


def build_store() -> int:
    articles = full_articles(load_pages())
    STORE.write_text(json.dumps(articles, ensure_ascii=False, indent=1))
    return len(articles)


@lru_cache(maxsize=1)
def _articles() -> dict[str, dict]:
    if not STORE.exists():
        raise RuntimeError("No Articles saved. Run `python 03b-parent-document/rag.py --build` first.")
    return json.loads(STORE.read_text())


def parents(pieces: list[dict]) -> list[dict]:
    """Swap each piece for its whole Article, keeping the order and dropping repeats."""
    found: dict[str, dict] = {}
    for piece in pieces:
        match = re.match(r"art(\w+)-c\d+$", piece["id"])
        if not match:  # Preamble and Schedules have no parent Article, so the piece is used as it is.
            found[piece["id"]] = piece
        elif f"art{match[1]}" not in found:
            found[f"art{match[1]}"] = {**piece, **_articles()[match[1]], "id": f"art{match[1]}"}
    return list(found.values())


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Whole Articles for the k best pieces. Usually fewer than k, because pieces share an Article."""
    return parents(reranking.retrieve(question, k))


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Retrieve context and ask the LLM. Same prompt as 01-basic."""
    chunks = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=reranking.hybrid.basic.SYSTEM_PROMPT), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--build", action="store_true", help="Save the whole Articles to articles.json")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of pieces to retrieve")
    args = parser.parse_args()

    if args.build:
        print(f"Saved {build_store()} Articles to {STORE}")
    if args.question:
        text, chunks = answer(args.question, args.k)
        print(text)
        print("\nSources: " + ", ".join(f"{c['id']} (page {c['page']}, {len(c['text'])} chars)" for c in chunks))
    if not args.build and not args.question:
        parser.print_help()


if __name__ == "__main__":
    main()
