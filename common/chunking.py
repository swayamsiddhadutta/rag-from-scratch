"""Split pages into overlapping chunks.

This is the simplest strategy that works well: fixed-size character windows
that try to break on a paragraph or sentence boundary, with some overlap so an
Article that spans a boundary still appears whole in at least one chunk.
"""
from dataclasses import dataclass

from common.pdf_loader import Page


@dataclass
class Chunk:
    id: str
    text: str
    page: int


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to cut at a paragraph break, then a sentence end.
            window = text[start:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "))
            if cut > size // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_pages(pages: list[Page], size: int = 1000, overlap: int = 200) -> list[Chunk]:
    chunks = []
    for page in pages:
        for j, piece in enumerate(_split_text(page.text, size, overlap)):
            chunks.append(Chunk(id=f"p{page.number}-c{j}", text=piece, page=page.number))
    return chunks
