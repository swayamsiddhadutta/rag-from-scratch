"""Paths and settings shared by every technique."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PDF_PATH = ROOT / "data" / "constitution_of_india.pdf"
QUESTIONS_PATH = ROOT / "eval" / "questions.json"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()  # "openai" or "gemini"

# "pages" (fixed-size chunks) or "articles" (common/article_chunking.py). Each has its own index.
CHUNKING = os.getenv("CHUNKING", "pages").lower()
if CHUNKING not in ("pages", "articles"):
    raise ValueError(f"CHUNKING must be 'pages' or 'articles', not {CHUNKING!r}")

# Model names change often, so they are configurable from .env.
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
