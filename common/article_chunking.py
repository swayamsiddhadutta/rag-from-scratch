"""Split the Constitution by Article instead of by page.

1. Clean each page: drop the page header and the amendment footnotes.
2. Find the Article headings ("148. Comptroller and Auditor-General of India.—").
   Numbers must go up in small steps, which rejects list items and footnotes.
3. One Article per chunk. Long Articles are split into pieces, and every piece
   starts with the Article number and title, so both the embedding and BM25 see
   them. The number, title, Part and page are also stored as metadata.

The Preamble, Schedules and Appendices are split the same way, one section each.
"""
import re
from bisect import bisect_right
from dataclasses import dataclass, field

from common.chunking import _split_text
from common.pdf_loader import Page

PREAMBLE_PAGE = 32
BODY_PAGES = range(33, 284)       # Articles 1 to 395
BACK_PAGES = range(284, 403)      # Schedules and Appendices

MAX_STEP = 5                      # largest gap allowed between Article numbers (238 to 243 were repealed)
ORDINALS = "First|Second|Third|Fourth|Fifth|Sixth|Seventh|Eighth|Ninth|Tenth|Eleventh|Twelfth"
NUMBER = r"\d{1,3}[A-Z]{0,2}"
OPEN = r"[*\uf02a]*(?:\d{0,2}\*?\[)*"  # amendment marks printed before a heading: "2[21A."
DASH = "—⎯–"
FOOTNOTE_START = (
    r"(?:Subs\b|Ins\b|Added|Omitted|Rep\b|The (?:words?|brackets?|letters?|figures?|proviso|expression|entry)|Cl\b|Cls\b|Clauses?\b"
    r"|Sub-cl|Proviso|Explanation|Art\b|Arts\b|Article \d+\w* (?:has|was|sub|re|ins|om)|Now\b|Entr|See\b|Chapter|Part\b|In )"
)
FOOTNOTE_WORDS = re.compile(r"Subs\.|Ins\.|omitted|ibid|w\.e\.f\.|renumbered|re-lettered|Amendment\)|C\.O\.")


@dataclass
class ArticleChunk:
    id: str
    text: str
    page: int
    metadata: dict = field(default_factory=dict)


def clean_page(text: str) -> str:
    """Remove the running header, the printed page number and the footnotes."""
    text = re.sub(r"(?m)^\s*\d*\s*THE CONSTITUTION OF INDIA\s*\d*\s*$", "", text, count=1)
    text = re.sub(rf"\A\s*\((?:Part|{ORDINALS}|Appendix)\b.{{0,120}}?\)[ \t]*\n", "", text, flags=re.S | re.I)
    # A footnote continued from the page before sits at the top, above a gap of blank lines.
    text = re.sub(rf"\A\s*\d{{1,2}}\.\s+{FOOTNOTE_START}.{{0,900}}?\n[ \t]*\n[ \t]*\n", "", text, flags=re.S)
    # The page's own footnotes run from their first line to the end of the page.
    heading = re.compile(rf"(?m)^[ \t]*{OPEN}\d{{2,3}}[A-Z]{{0,2}}\.\s+(?!{FOOTNOTE_START})[A-Z]")
    for m in reversed(list(re.finditer(rf"(?m)^[ \t]*\d{{1,2}}\.\s+{FOOTNOTE_START}", text))):
        if FOOTNOTE_WORDS.search(text[m.start():m.start() + 400]):
            # A few pages print them above an Article: then stop at its heading.
            article = heading.search(text, m.end())
            text = text[:m.start()] + (text[article.start():] if article else "")
    return re.sub(r"\n\s*\d{1,3}\s*\Z", "", text).strip()


def _join(pages: dict[int, str], numbers: range) -> tuple[str, list[int], list[int]]:
    """Join cleaned pages, remembering where each one starts so a position maps back to a page."""
    text, starts, used = "", [], []
    for n in numbers:
        if n in pages:
            starts.append(len(text))
            used.append(n)
            text += clean_page(pages[n]) + "\n"
    return text, starts, used


def _pieces(section_id: str, header: str, text: str, offset: int, starts: list[int], used: list[int],
            metadata: dict, size: int, overlap: int) -> list[ArticleChunk]:
    chunks, search_from = [], 0
    for j, piece in enumerate(_split_text(text, size, overlap)):
        at = text.find(piece, search_from)
        search_from = at + 1
        page = used[bisect_right(starts, offset + at) - 1]
        chunks.append(ArticleChunk(f"{section_id}-c{j}", f"{header}\n{piece}", page, {**metadata, "page": page}))
    return chunks


def _order(number: str) -> tuple[int, str]:
    """"239AA" -> (239, "AA"), so 239 < 239A < 239AA < 239B < 240."""
    digits = re.match(r"\d+", number)[0]
    return int(digits), number[len(digits):]


def find_articles(body: str) -> list[tuple[int, str, str]]:
    """(position, number, title) of each Article heading, in order."""
    found, last = [], (0, "")
    for m in re.finditer(rf"(?m)^[ \t]*{OPEN}({NUMBER})\.\s*(?:\d{{0,2}}\[)*(?=[A-Z“])", body):
        if re.match(FOOTNOTE_START + r"[^—⎯–]{0,80}(?:by|ibid|omitted)", body[m.end():]):
            continue
        # The title ends at a dash. Some footnote marks have lost their bracket: "731D." is mark 7 on 31D.
        title = re.match(rf"(.{{3,420}}?)[\s.\]]*(?:[{DASH}]|\.-)", body[m.end():], re.S)
        if not title:
            continue
        for number in [m[1]] + ([m[1][1:]] if m[1][-1].isalpha() else []):
            if number[0].isdigit() and last < _order(number) and _order(number)[0] - last[0] <= MAX_STEP:
                found.append((m.start(), number, re.sub(r"\s+", " ", title[1]).strip(" .[]")))
                last = _order(number)
                break
    return found


def find_parts(body: str) -> list[tuple[int, str]]:
    return [(m.start(), m[1]) for m in re.finditer(r"(?m)^[ \t]*(?:\d\[)?PART ([IVX]+[A-Z]?)\s*$", body)]


def full_articles(pages: list[Page]) -> dict[str, dict]:
    """Every Article in one piece, by number: {"21A": {"text": ..., "page": ...}}."""
    body, starts, used = _join({p.number: p.text for p in pages}, BODY_PAGES)
    articles = find_articles(body)
    ends = [start for start, _, _ in articles[1:]] + [len(body)]
    return {
        number: {"text": f"Article {number}: {title}\n{body[start:end].strip()}",
                 "page": used[bisect_right(starts, start) - 1]}
        for (start, number, title), end in zip(articles, ends)
    }


def chunk_articles(pages: list[Page], size: int = 1000, overlap: int = 200) -> list[ArticleChunk]:
    by_number = {p.number: p.text for p in pages}
    chunks: list[ArticleChunk] = []

    text, starts, used = _join(by_number, range(PREAMBLE_PAGE, PREAMBLE_PAGE + 1))
    chunks += _pieces("preamble", "Preamble", text, 0, starts, used, {"section": "Preamble"}, size, overlap)

    body, starts, used = _join(by_number, BODY_PAGES)
    articles, parts = find_articles(body), find_parts(body)
    for i, (start, number, title) in enumerate(articles):
        part = [name for position, name in parts if position < start][-1]
        end = articles[i + 1][0] if i + 1 < len(articles) else len(body)
        chunks += _pieces(
            f"art{number}", f"Article {number}: {title} (Part {part})", body[start:end], start, starts, used,
            {"section": f"Article {number}", "article": number, "title": title, "part": part}, size, overlap,
        )

    back, starts, used = _join(by_number, BACK_PAGES)
    heads = list(re.finditer(r"(?m)^[ \t]*(?:\d\[)?((?:[A-Z]+) SCHEDULE|APPENDIX [IVX]+)\b", back))
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(back)
        name = m[1].title() if "SCHEDULE" in m[1] else "Appendix " + m[1].split()[1]
        chunks += _pieces(name.lower().replace(" ", "-"), name, back[m.start():end], m.start(), starts, used,
                          {"section": name}, size, overlap)
    return chunks
