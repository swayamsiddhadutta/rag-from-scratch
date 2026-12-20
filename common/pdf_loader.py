"""Load the Constitution PDF into a list of pages with their page numbers."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from common.config import PDF_PATH


@dataclass
class Page:
    number: int  # 1-based page number in the PDF
    text: str


def load_pages(path: Path = PDF_PATH) -> list[Page]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python data/download.py` first."
        )
    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(Page(number=i, text=text))
    return pages
