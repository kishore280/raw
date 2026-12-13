import hashlib
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import pymupdf
import pymupdf4llm
from pydantic import TypeAdapter, ValidationError

from chunking.models import Page

TocEntry = tuple[int, str, int]  # (level, title, page number starting at 1)

CACHE_DIR = Path(".cache")
_page_list = TypeAdapter(list[Page])


def sections_by_page(toc: list[TocEntry], page_count: int) -> dict[int, str | None]:
    """Each page gets the section path of the last table-of-contents entry at or before it."""
    entries_on: dict[int, list[TocEntry]] = defaultdict(list)
    for entry in toc:
        entries_on[entry[2]].append(entry)

    path: list[str] = []
    sections: dict[int, str | None] = {}
    for number in range(1, page_count + 1):
        for level, title, _ in entries_on[number]:
            path[level - 1:] = [title]
        sections[number] = " > ".join(path) or None
    return sections


def load_pdf(path: Path, pages: list[int] | None = None, keep_header_footer: bool = True) -> list[Page]:
    """pages: 0-based page indexes to read. None reads every page.
    keep_header_footer: False asks the layout model to drop them. On our book it missed most footers
    and emptied three pages that held only a title, so the default keeps the raw text."""
    if not path.is_file():
        raise FileNotFoundError(path)

    with pymupdf.open(path) as doc:
        toc = [(int(level), str(title), int(page)) for level, title, page in doc.get_toc()]
        sections = sections_by_page(toc, doc.page_count)
        raw = pymupdf4llm.to_markdown(
            doc,
            pages=pages,
            page_chunks=True,
            header=keep_header_footer,
            footer=keep_header_footer,
        )

    if isinstance(raw, str):  # its type hint says str; with page_chunks=True it is a list of dicts
        raise TypeError("pymupdf4llm returned one string instead of page chunks")

    result: list[Page] = []
    for item in raw:
        number = item["metadata"]["page_number"]
        result.append(Page(number=number, text=item["text"], section=sections[number]))
    return result


def _cache_file(path: Path, cache_dir: Path, keep_header_footer: bool) -> Path:
    """The name holds everything that changes the result: file bytes, parser versions, options."""
    digest = hashlib.sha256(path.read_bytes())
    digest.update(f"{version('pymupdf4llm')}|{version('pymupdf')}|{keep_header_footer}".encode())
    return cache_dir / f"{path.stem}-{digest.hexdigest()[:24]}.json"


def load_pdf_cached(path: Path, cache_dir: Path = CACHE_DIR, keep_header_footer: bool = True) -> list[Page]:
    """The whole PDF, parsed once. A new file, a new parser version, or a new option makes a new cache file."""
    if not path.is_file():
        raise FileNotFoundError(path)

    cache = _cache_file(path, cache_dir, keep_header_footer)
    if cache.is_file():
        try:
            return _page_list.validate_json(cache.read_bytes())
        except ValidationError:
            pass  # the Page type changed or the file is damaged: parse again

    result = load_pdf(path, keep_header_footer=keep_header_footer)
    cache_dir.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".tmp")
    temp.write_bytes(_page_list.dump_json(result))
    temp.replace(cache)  # the cache file is complete or it is not there
    return result
