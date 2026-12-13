from pathlib import Path

import pytest
from pydantic import ValidationError

from chunking.cleaning import drop_repeated_lines
from chunking.configs import StructureConfig
from chunking.loaders import load_pdf_cached
from chunking.models import Page
from chunking.splitters import build_splitter, chunk_page, chunk_pages

TEXT = (
    "tail of the last section.\n\n"
    "#### _2.1 First_ \n\nBody one.\n\n"
    "##### _2.1.1 Sub_ \n\nBody two.\n\n"
    "#### _2.2 Second_ \n##### _2.2.1 Heading right after heading_ \n\nBody three.\n"
)


def pieces(text: str, max_chars: int = 1000):
    return build_splitter(StructureConfig(max_chars=max_chars)).split(text)


def test_cuts_before_each_heading():
    result = pieces(TEXT)
    print(result)
    assert [p.text.split("\n")[0] for p in result] == [
        "tail of the last section.",
        "#### _2.1 First_ ",
        "##### _2.1.1 Sub_ ",
        "#### _2.2 Second_ ",
    ]


def test_heading_without_text_joins_the_next_section():
    last = pieces(TEXT)[-1].text
    assert "#### _2.2 Second_" in last and "##### _2.2.1" in last and "Body three." in last


def test_pieces_are_exact_slices_and_join_back_to_the_page():
    result = pieces(TEXT)
    assert all(TEXT[p.start : p.start + len(p.text)] == p.text for p in result if p.start is not None)
    assert "".join(p.text for p in result) == TEXT


def test_long_section_is_cut_again_with_exact_positions():
    text = "# Title\n\n" + "word " * 100
    result = pieces(text, max_chars=60)
    print(result)
    assert len(result) > 1
    assert all(len(p.text) <= 60 for p in result)
    assert all(p.start is not None and text[p.start : p.start + len(p.text)] == p.text for p in result)


def test_page_without_headings_is_one_piece():
    assert [p.text for p in pieces("just text, no heading")] == ["just text, no heading"]


def test_chunks_keep_page_and_section():
    chunks = chunk_page(Page(number=9, text=TEXT, section="Chapter 2"), build_splitter(StructureConfig(max_chars=1000)))
    assert {(c.page_number, c.section) for c in chunks} == {(9, "Chapter 2")}


def test_max_chars_must_be_positive():
    with pytest.raises(ValidationError):
        StructureConfig(max_chars=0)


@pytest.mark.parametrize("text", ["", "  \n\n "])
def test_empty_page_gives_no_piece(text: str):
    assert pieces(text) == []


BOOK = Path(__file__).parent.parent / "corpus" / "dm.pdf"


@pytest.mark.skipif(not BOOK.exists(), reason="corpus/dm.pdf not found")
def test_whole_book_every_chunk_is_an_exact_slice():
    pages = drop_repeated_lines(load_pdf_cached(BOOK))
    text_of = {p.number: p.text for p in pages}
    chunks = chunk_pages(pages, StructureConfig(max_chars=1000))
    print(len(chunks), "chunks")
    assert chunks
    for c in chunks:
        assert c.start_index is not None
        assert text_of[c.page_number][c.start_index : c.start_index + len(c.text)] == c.text
