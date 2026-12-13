from pathlib import Path

import pytest

from chunking.cleaning import drop_repeated_lines
from chunking.loaders import load_pdf_cached
from chunking.models import Page

BOOK = Path(__file__).parent.parent / "corpus" / "dm.pdf"
FOOTER = "(c) 2022 Some Press, shared under a license. 2026-09-20 16:57:35"
WORDS = ["apple", "river", "stone", "cloud", "tiger", "maple", "quartz", "ember", "lotus", "falcon"]


def body(n: int) -> str:
    """Two body lines that differ on every page, so only furniture can repeat."""
    return f"The {WORDS[n]} is mentioned here.\n\nThe {WORDS[n]} is mentioned again."


def pages_with_footer(count: int, footer: str = FOOTER) -> list[Page]:
    return [Page(number=n + 1, text=f"{body(n)}\n\n{footer}\n") for n in range(count)]


def test_a_footer_that_repeats_on_many_pages_is_dropped():
    result = drop_repeated_lines(pages_with_footer(6))
    print(result[0].text)
    assert all("Some Press" not in p.text for p in result)
    assert result[2].text == body(2)


def test_numbers_do_not_hide_a_repeat():
    pages = [Page(number=n + 1, text=f"{(n + 1) * 2} chapter 3. inference\n\n{body(n)}") for n in range(6)]
    result = drop_repeated_lines(pages)
    assert all("chapter 3" not in p.text for p in result)
    assert [p.text for p in result] == [body(n) for n in range(6)]


def test_a_quote_or_list_marker_does_not_hide_a_repeat():
    markers = ["> ", "- ", "", "> ", "- ", ""]
    pages = [Page(number=n + 1, text=f"{body(n)}\n\n{markers[n]}{FOOTER}") for n in range(6)]
    result = drop_repeated_lines(pages)
    assert all("Some Press" not in p.text for p in result)


def test_a_line_that_repeats_too_few_times_stays():
    result = drop_repeated_lines(pages_with_footer(4))
    assert all("Some Press" in p.text for p in result)


def test_only_the_edges_of_a_page_are_checked():
    middle = "A line in the middle of the page."
    pages = [
        Page(number=n + 1, text=f"Top {WORDS[n]}.\n\nUpper {WORDS[n]}.\n\n{middle}\n\nLower {WORDS[n]}.\n\nBottom {WORDS[n]}.")
        for n in range(7)
    ]
    result = drop_repeated_lines(pages)
    assert all(middle in p.text for p in result)


def test_headings_and_parser_markers_are_never_dropped():
    pages = [
        Page(number=n + 1, text=f"#### _2.8 Exercises_\n\nBody {WORDS[n]}.\n\n<!-- Start of picture text -->")
        for n in range(8)
    ]
    result = drop_repeated_lines(pages)
    assert all("Exercises" in p.text and "<!--" in p.text for p in result)


def test_a_lone_title_page_is_not_emptied():
    pages = [Page(number=1, text="Algorithms for Decision Making\n\n")] + pages_with_footer(9)[1:]
    result = drop_repeated_lines(pages)
    assert result[0].text == "Algorithms for Decision Making"


def test_page_number_and_section_are_kept():
    pages = [p.model_copy(update={"section": "Intro"}) for p in pages_with_footer(6)]
    result = drop_repeated_lines(pages)
    assert [(p.number, p.section) for p in result] == [(n, "Intro") for n in range(1, 7)]


def test_a_short_document_is_left_alone():
    pages = pages_with_footer(2)
    assert drop_repeated_lines(pages) == [p.model_copy(update={"text": p.text.strip()}) for p in pages]


@pytest.mark.skipif(not BOOK.exists(), reason="corpus/dm.pdf not found")
def test_real_book_loses_its_footers_and_no_page_becomes_empty():
    needle = "Massachusetts Institute of Technology"
    raw = load_pdf_cached(BOOK, Path(__file__).parent.parent / ".cache")
    cleaned = drop_repeated_lines(raw)
    left = [c.number for c in cleaned if needle in c.text]
    print("pages that still have the notice:", left, "of", sum(needle in p.text for p in raw))
    # page 4 is the book's own copyright notice (real content). 636 and 682 have the footer in the
    # middle of the page, where an edge-only rule does not look.
    assert left == [4, 636, 682]
    assert all(c.text.strip() for r, c in zip(raw, cleaned) if r.text.strip())
    assert cleaned[0].text == "Algorithms for Decision Making"
    assert cleaned[4].text == "_To our families_"
    assert cleaned[580].text == "appendices"
