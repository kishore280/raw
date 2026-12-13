from pathlib import Path

import pymupdf
import pytest

from chunking import loaders
from chunking.splitters import chunk_pdf
from chunking.configs import CharConfig
from chunking.loaders import load_pdf, load_pdf_cached, sections_by_page

BOOK = Path(__file__).parent.parent / "corpus" / "dm.pdf"


# ---- sections_by_page: no PDF needed ----

def test_sections_follow_the_last_toc_entry():
    toc = [(1, "Chapter A", 1), (2, "Section A1", 2), (1, "Chapter B", 4)]
    result = sections_by_page(toc, page_count=5)
    print(result)
    assert result == {
        1: "Chapter A",
        2: "Chapter A > Section A1",
        3: "Chapter A > Section A1",
        4: "Chapter B",
        5: "Chapter B",
    }


def test_pages_before_the_first_entry_have_no_section():
    result = sections_by_page([(1, "Chapter A", 3)], page_count=3)
    print(result)
    assert result == {1: None, 2: None, 3: "Chapter A"}


def test_two_entries_on_one_page_use_the_later_one():
    toc = [(1, "Chapter A", 1), (2, "Section A1", 1), (2, "Section A2", 1)]
    assert sections_by_page(toc, page_count=1) == {1: "Chapter A > Section A2"}


def test_unresolved_toc_page_is_ignored():
    assert sections_by_page([(1, "Broken", -1)], page_count=2) == {1: None, 2: None}


# ---- load_pdf on a tiny PDF made in the test ----

@pytest.fixture
def tiny_pdf(tmp_path: Path) -> Path:
    doc = pymupdf.open()
    body = " This page has a few plain sentences of body text in the middle of the page." * 3
    for label in ("Hello from page one.", "Hello from page two.", "Hello from page three."):
        doc.new_page().insert_textbox(pymupdf.Rect(72, 250, 540, 500), label + body)
    doc.set_toc([[1, "Chapter A", 1], [2, "Section A1", 2], [1, "Chapter B", 3]])
    path = tmp_path / "tiny.pdf"
    doc.save(path)
    return path


def test_load_pdf_gives_one_page_per_pdf_page_with_section(tiny_pdf: Path):
    result = load_pdf(tiny_pdf)
    print(result)
    assert [p.number for p in result] == [1, 2, 3]
    assert [p.section for p in result] == ["Chapter A", "Chapter A > Section A1", "Chapter B"]
    assert "page two" in result[1].text


def test_load_pdf_can_read_chosen_pages_only(tiny_pdf: Path):
    result = load_pdf(tiny_pdf, pages=[2])
    print(result)
    assert [p.number for p in result] == [3]
    assert result[0].section == "Chapter B"


def test_load_pdf_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "nope.pdf")


def test_chunk_pdf_keeps_page_and_section(tiny_pdf: Path):
    result = chunk_pdf(tiny_pdf, CharConfig(method="Recursive", max_chars=1000), cache_dir=tiny_pdf.parent / "cache")
    print(result)
    assert [(c.page_number, c.section) for c in result] == [
        (1, "Chapter A"),
        (2, "Chapter A > Section A1"),
        (3, "Chapter B"),
    ]


# ---- the real book (skipped if the file is not there) ----

@pytest.mark.skipif(not BOOK.exists(), reason="corpus/dm.pdf not found")
def test_real_book_page_has_text_and_section():
    result = load_pdf(BOOK, pages=[350])
    print(result[0].number, result[0].section)
    assert result[0].number == 351
    assert result[0].section is not None
    assert result[0].section.endswith("Bayes-Adaptive Markov Decision Processes")
    assert "Bayes-Adaptive" in result[0].text


@pytest.mark.skipif(not BOOK.exists(), reason="corpus/dm.pdf not found")
def test_real_book_header_is_kept_by_default_and_the_layout_model_can_drop_it():
    header = "bayes-adaptive markov decision processes 329"
    kept = load_pdf(BOOK, pages=[350])[0]
    dropped = load_pdf(BOOK, pages=[350], keep_header_footer=False)[0]
    print(ascii(dropped.text[:150]))
    assert header in kept.text
    assert header not in dropped.text
    assert "Bayes-Adaptive Markov Decision Processes" in dropped.text  # the real heading stays


@pytest.mark.skipif(not BOOK.exists(), reason="corpus/dm.pdf not found")
def test_real_book_copyright_footer_is_kept_by_default():
    footer = "Massachusetts Institute of Technology"
    kept = load_pdf(BOOK, pages=[300])[0]
    dropped = load_pdf(BOOK, pages=[300], keep_header_footer=False)[0]
    assert footer in kept.text
    assert footer not in dropped.text


@pytest.mark.skipif(not BOOK.exists(), reason="corpus/dm.pdf not found")
def test_real_book_a_page_with_only_a_title_is_not_lost_by_default():
    assert load_pdf(BOOK, pages=[0])[0].text.strip() == "Algorithms for Decision Making"
    assert load_pdf(BOOK, pages=[0], keep_header_footer=False)[0].text.strip() == ""  # why the default changed


# ---- the cache ----

def test_cache_is_used_the_second_time(tiny_pdf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_dir = tmp_path / "cache"
    first = load_pdf_cached(tiny_pdf, cache_dir)
    assert len(list(cache_dir.glob("*.json"))) == 1

    def parse_again(*args, **kwargs):
        raise AssertionError("parsed again")

    monkeypatch.setattr(loaders, "load_pdf", parse_again)
    assert load_pdf_cached(tiny_pdf, cache_dir) == first


def test_cache_has_a_new_file_when_the_pdf_changes(tiny_pdf: Path, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    load_pdf_cached(tiny_pdf, cache_dir)

    doc = pymupdf.open(tiny_pdf)
    doc.new_page().insert_text((72, 72), "A fourth page.")
    changed = tiny_pdf.with_name("tiny.pdf")
    doc.save(changed, incremental=True, encryption=pymupdf.PDF_ENCRYPT_KEEP)
    doc.close()

    assert len(load_pdf_cached(changed, cache_dir)) == 4
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_cache_has_a_new_file_when_an_option_changes(tiny_pdf: Path, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    load_pdf_cached(tiny_pdf, cache_dir)
    load_pdf_cached(tiny_pdf, cache_dir, keep_header_footer=False)
    assert len(list(cache_dir.glob("*.json"))) == 2


def test_damaged_cache_file_is_parsed_again(tiny_pdf: Path, tmp_path: Path):
    cache_dir = tmp_path / "cache"
    first = load_pdf_cached(tiny_pdf, cache_dir)
    (cache_file,) = cache_dir.glob("*.json")
    cache_file.write_text("not json at all")

    assert load_pdf_cached(tiny_pdf, cache_dir) == first
    assert load_pdf_cached(tiny_pdf, cache_dir) == first  # now it is valid again


def test_cached_load_of_a_missing_file_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_pdf_cached(tmp_path / "nope.pdf", tmp_path / "cache")
