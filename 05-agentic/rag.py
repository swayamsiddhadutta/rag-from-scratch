"""05 - Agentic RAG: the LLM reads what was found and decides whether to look further.

Pipeline:
    question -> 04-query-rewriting -> passages
             -> LLM: enough? --no--> search(query) or read_article(number) -> more passages --+
                  ^                                                                           |
                  +---------------------------------------------------------------------------+
                  |yes (or no lookups left)
                  v
             same answer prompt as before -> LLM

The tools are ordinary functions. The LLM only chooses which one to call, and with what.

Usage (needs the Article chunks):
    export CHUNKING=articles
    python 01-basic/rag.py --build                 # index the pieces (once)
    python 03b-parent-document/rag.py --build      # save the whole Articles (once)
    python 05-agentic/rag.py "How can the Comptroller and Auditor-General be removed?"
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common import llm  # noqa: E402

TOP_K = 5
MAX_LOOKUPS = 3  # after the first search
LOOKUP_K = 3     # pieces per extra search, so the context does not explode

AGENT_PROMPT = """You check whether a set of passages from the Constitution of India is enough to answer a question fully.
Look for what is missing:
- a passage relies on a rule that is set out somewhere else, and that rule is not in the passages;
- part of the question has no passage;
- the question asks for all kinds of something, and the passages may not show all of them.
A passage that says something works like, in the manner of, or subject to another rule is not complete without that other rule.
If something is missing, look it up with a tool, one thing at a time. Search for the missing thing itself, not for the question again. You already have the listed Articles in full, so never look those up.
If nothing is missing, reply with the single word DONE. Do not answer the question."""

MISSING = {"type": "string", "description": "What the passages do not say yet, quoting the words that point to it if there are any"}

TOOLS = [
    {"type": "function", "function": {
        "name": "search",
        "description": "Search the Constitution by meaning and keywords. Returns whole Articles.",
        "parameters": {"type": "object", "properties": {
            "missing": MISSING,
            "query": {"type": "string", "description": "What to look for, in formal legal wording"}},
            "required": ["missing", "query"]}}},
    {"type": "function", "function": {
        "name": "read_article",
        "description": "Read one Article when you already know its number.",
        "parameters": {"type": "object", "properties": {
            "missing": MISSING,
            "number": {"type": "string", "description": 'Article number only, for example "21" or "239AA"'}},
            "required": ["missing", "number"]}}},
]


def _load_rewriting():
    # "04-query-rewriting" is not a valid module name, so load it by path.
    path = HERE.parent / "04-query-rewriting" / "rag.py"
    spec = importlib.util.spec_from_file_location("rewriting_rag", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rewriting = _load_rewriting()


def run_tool(name: str, arguments: str) -> list[dict]:
    """Run the tool the LLM asked for. A bad call finds nothing, it does not crash."""
    try:
        args = json.loads(arguments)
        if name == "search":
            return rewriting.parent.retrieve(str(args["query"]), LOOKUP_K)
        if name == "read_article":
            number = str(args["number"]).strip()
            article = rewriting.parent._articles().get(number)
            return [{**article, "id": f"art{number}"}] if article else []
    except (json.JSONDecodeError, KeyError, TypeError):
        pass
    return []


def as_text(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(f"[page {c['page']}]\n{c['text']}" for c in chunks)


def have(found: dict[str, dict]) -> str:
    """The list of what the LLM already holds, so that it does not ask for it again."""
    return "You have: " + ", ".join(i.replace("art", "Article ", 1) if i.startswith("art") else i for i in found)


def gather(question: str, k: int = TOP_K) -> tuple[list[dict], list[str]]:
    """Collect passages until the LLM is satisfied. Also returns the lookups it made."""
    found = {c["id"]: c for c in rewriting.retrieve(question, k)}
    messages = [
        {"role": "system", "content": AGENT_PROMPT},
        {"role": "user", "content": f"Question: {question}\n\nPassages:\n{as_text(list(found.values()))}\n\n{have(found)}"},
    ]
    steps: list[str] = []
    while len(steps) < MAX_LOOKUPS:
        reply = llm.chat_with_tools(messages, TOOLS)
        if not reply.tool_calls:
            break
        messages.append(reply.model_dump(exclude_none=True))
        for call in reply.tool_calls:  # every call needs a reply, even past the limit
            if len(steps) >= MAX_LOOKUPS:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": "No lookups left."})
                continue
            steps.append(f"{call.function.name}({call.function.arguments})")
            new = [c for c in run_tool(call.function.name, call.function.arguments) if c["id"] not in found]
            found.update({c["id"]: c for c in new})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": f"{as_text(new) or 'Nothing new found.'}\n\n{have(found)}"})
    return list(found.values()), steps


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    return gather(question, k)[0]


def answer(question: str, k: int = TOP_K) -> tuple[str, list[dict]]:
    """Gather passages, then ask the LLM. Same prompt as 01-basic."""
    chunks = retrieve(question, k)
    prompt = f"Context:\n{as_text(chunks)}\n\nQuestion: {question}\nAnswer:"
    return llm.chat(prompt, system=rewriting.parent.reranking.hybrid.basic.SYSTEM_PROMPT), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", help="Question to ask")
    parser.add_argument("-k", type=int, default=TOP_K, help="Number of pieces in the first search")
    parser.add_argument("--steps", action="store_true", help="Only show what the agent looks up")
    args = parser.parse_args()

    if args.steps:
        chunks, steps = gather(args.question, args.k)
        print("\n".join(steps) or "(no extra lookups)")
    else:
        text, chunks = answer(args.question, args.k)
        print(text)
    print("\nSources: " + ", ".join(f"{c['id']} (page {c['page']})" for c in chunks))


if __name__ == "__main__":
    main()
