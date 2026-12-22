"""01 - Basic (naive) vector RAG.

Pipeline:
    PDF -> pages -> fixed-size chunks -> embeddings -> Chroma
    question -> embedding -> top-k nearest chunks -> prompt -> LLM answer

Usage:
    python 01-basic/rag.py --build                 # index the PDF (once)
    python 01-basic/rag.py "Which Article abolishes untouchability?"
    CHUNKING=articles python 01-basic/rag.py --build   # one Article per chunk
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb  # noqa: E402

from common import config, llm  # noqa: E402
from common.article_chunking import chunk_articles  # noqa: E402
from common.chunking import chunk_pages  # noqa: E402
from common.pdf_loader import load_pages  # noqa: E402

DB_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION = f"constitution_{config.LLM_PROVIDER}"  # embeddings differ per provider
if config.CHUNKING == "articles":
    COLLECTION += "_articles"
TOP_K = 5

SYSTEM_PROMPT = """You answer questions about the Constitution of India using only the passages provided.
- Every fact, Article number and date in your answer must be written in a passage. Do not add anything you remember, and do not guess from a passage about something else.
- Check every passage, not only the first. Include each condition, ground and majority that answers the question. For a list, go Article by Article so that none is left out.
- If the passages answer only part of the question, give that part and say which part they do not cover.
- The question may be based on a mistake. If a passage shows that the thing asked about cannot happen or works differently, that is the answer: say so and give what the passage states.
- Only if no passage does any of this, say you don't know because the passages do not cover it.
- Cite the Article number(s) you rely on."""


def _collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    # Cosine distance is the usual choice for text embeddings.
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def build_index(chunk_size: int = 1000, overlap: int = 200) -> int:
    pages = load_pages()
    split = chunk_articles if config.CHUNKING == "articles" else chunk_pages
    chunks = split(pages, size=chunk_size, overlap=overlap)
    print(f"{len(pages)} pages -> {len(chunks)} chunks. Embedding...")

    client = chromadb.PersistentClient(path=str(DB_DIR))
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = _collection()

    vectors = llm.embed([c.text for c in chunks])
    collection.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[getattr(c, "metadata", None) or {"page": c.page} for c in chunks],
    )
    print(f"Indexed {collection.count()} chunks into {DB_DIR}")
    return collection.count()


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Return the k chunks closest to the question, best first."""
    collection = _collection()
    if collection.count() == 0:
        raise RuntimeError("Index is empty. Run `python 01-basic/rag.py --build` first.")
    result = collection.query(query_embeddings=llm.embed([question]), n_results=k)
    return [
        {"id": id_, "text": doc, "page": meta["page"], "distance": dist}
        for id_, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0],
            result["metadatas"][0], result["distances"][0],
        )
    ]


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Retrieve context and ask the LLM. Returns (answer, retrieved chunks)."""
    chunks = retrieve(question, k)
    context = "\n\n---\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)
    prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=SYSTEM_PROMPT), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--build", action="store_true", help="(Re)build the vector index")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of chunks to retrieve")
    args = parser.parse_args()

    if args.build:
        build_index()
    if args.question:
        text, chunks = answer(args.question, args.k)
        print(text)
        print("\nSources: " + ", ".join(f"page {c['page']}" for c in chunks))
    if not args.build and not args.question:
        parser.print_help()


if __name__ == "__main__":
    main()
