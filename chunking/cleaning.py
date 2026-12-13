import re
from collections import Counter

from chunking.models import Page

_NUMBERS = re.compile(r"\d+")
_LINE_MARKER = re.compile(r"^[>\-*\s]+")  # quote or list marker that the parser puts before a line


def _key(line: str) -> str:
    """The same running header on page 12 and page 14 has the same key."""
    return _NUMBERS.sub("#", _LINE_MARKER.sub("", line).strip().lower())


def _is_structure(line: str) -> bool:
    """Headings and parser markers are content, even when they repeat."""
    return line.strip().startswith(("#", "<!--"))


def _edge_indexes(lines: list[str], count: int) -> set[int]:
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return set(filled[:count] + filled[-count:])


def drop_repeated_lines(pages: list[Page], edge_lines: int = 2, min_pages: int = 5) -> list[Page]:
    """Page furniture (running header, page number, copyright footer) is a line near the top or bottom
    of a page that repeats on many pages. Only those lines go. A title that stands alone stays."""
    lines_of = [page.text.splitlines(keepends=True) for page in pages]

    pages_with: Counter[str] = Counter()
    for lines in lines_of:
        edge = _edge_indexes(lines, edge_lines)
        pages_with.update({_key(lines[i]) for i in edge if not _is_structure(lines[i])})

    cleaned: list[Page] = []
    for page, lines in zip(pages, lines_of):
        edge = _edge_indexes(lines, edge_lines)
        kept = [
            line
            for i, line in enumerate(lines)
            if not (i in edge and not _is_structure(line) and pages_with[_key(line)] >= min_pages)
        ]
        cleaned.append(page.model_copy(update={"text": "".join(kept).strip()}))
    return cleaned
