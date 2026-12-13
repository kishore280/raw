import pytest
import tiktoken
from pydantic import ValidationError

from chunking.configs import (
    CharConfig,
    ChunkConfig,
    FixedConfig,
    HierarchicalConfig,
    SemanticConfig,
    TokenBasedConfig,
)
from chunking.models import Chunk, Page
from chunking.splitters import (
    LocatingSplitter,
    Piece,
    build_splitter,
    chunk_page,
    chunk_pages,
    leaves,
)


def chunks_of(text: str, config: ChunkConfig) -> list[Chunk]:
    return chunk_page(Page(number=1, text=text), build_splitter(config))


def texts_of(text: str, config: ChunkConfig) -> list[str]:
    return [c.text for c in chunks_of(text, config)]


# ---- Fixed ----

def test_fixed_has_no_overlap():
    result = texts_of("abcdefghij", FixedConfig(max_chars=4))
    print(result)
    assert result == ["abcd", "efgh", "ij"]


def test_fixed_overlap_shares_characters():
    result = texts_of("abcdefghij", CharConfig(method="Fixed-Overlap", max_chars=4, overlap_chars=2))
    print(result)
    assert result == ["abcd", "cdef", "efgh", "ghij"]


# ---- Token-Based ----

def test_token_based_respects_token_limit():
    sample = "The quick brown fox jumps over the lazy dog. " * 3
    result = texts_of(sample, TokenBasedConfig(max_tokens=10, overlap_tokens=2))
    print(result)
    assert len(result) > 1
    assert all(len(c) > 0 for c in result)


def test_token_based_never_cuts_a_character_in_half():
    # U+1D4AE is 4 bytes in UTF-8 and needs more than one token. A byte-level token
    # splitter cuts it in half and gives U+FFFD; this one cuts on characters.
    text = "\U0001d4ae" * 6
    result = chunks_of(text, TokenBasedConfig(max_tokens=1))
    print(result)
    assert all("�" not in c.text for c in result)
    assert "".join(c.text for c in result) == text
    assert all(c.start_index is not None for c in result)


def test_token_based_never_goes_over_the_token_limit():
    encoding = tiktoken.get_encoding("cl100k_base")
    text = "The quick brown fox jumps over the lazy dog. " * 20
    result = texts_of(text, TokenBasedConfig(max_tokens=16, overlap_tokens=4))
    print(result)
    assert all(len(encoding.encode(t)) <= 16 for t in result)


def test_token_overlap_does_not_lose_start_index():
    # the overlap is counted in tokens (about 4 characters each), not characters
    text = "The quick brown fox jumps over the lazy dog. " * 20
    result = chunks_of(text, TokenBasedConfig(max_tokens=16, overlap_tokens=8))
    print(result)
    assert len(result) > 5
    for c in result:
        assert c.start_index is not None
        assert text[c.start_index : c.start_index + len(c.text)] == c.text


# ---- Sentence ----

SENTENCES = [
    "The cat sat on the mat.",
    "The dog barked loudly.",
    "Birds fly south in winter.",
    "It was a cold day.",
]


def test_sentence_never_cuts_a_sentence():
    result = texts_of(" ".join(SENTENCES), CharConfig(method="Sentence", max_chars=50))
    print(result)
    assert len(result) == 2
    for chunk in result:
        assert len(chunk) <= 50
    for sentence in SENTENCES:
        assert any(sentence in chunk for chunk in result)


def test_sentence_keeps_long_sentence_whole():
    long_sentence = "This sentence is much longer than the chunk size limit."
    result = texts_of(long_sentence, CharConfig(method="Sentence", max_chars=10))
    print(result)
    assert result == [long_sentence]


# ---- Paragraph ----

PARAGRAPHS = [
    "Para one line one.\nPara one line two.",
    "Para two is here.",
    "Para three is here.",
]


def test_paragraph_splits_on_blank_lines():
    # 37 = length of paragraph 1; paragraphs 2 + 3 joined are 38, so they stay apart
    result = texts_of("\n\n".join(PARAGRAPHS), CharConfig(method="Paragraph", max_chars=37))
    print(result)
    assert result == PARAGRAPHS


def test_paragraph_joins_short_paragraphs_up_to_chunk_size():
    result = texts_of("\n\n".join(PARAGRAPHS), CharConfig(method="Paragraph", max_chars=100))
    print(result)
    assert len(result) == 1


def test_paragraph_keeps_extra_blank_lines_in_place():
    # pymupdf4llm writes four newlines around equation blocks. The page text must stay as it is
    text = "First paragraph.\n\n\n\n<!-- equation -->\n\nLast paragraph."
    result = chunks_of(text, CharConfig(method="Paragraph", max_chars=20))
    print(result)
    assert len(result) > 1
    for c in result:
        assert c.start_index is not None
        assert text[c.start_index : c.start_index + len(c.text)] == c.text


# ---- Recursive ----

def test_recursive_prefers_paragraph_breaks():
    # each paragraph is ~21 chars; two joined would be ~45, over the limit of 30
    paragraphs = ["First paragraph here.", "Second paragraph here.", "Third paragraph here."]
    result = texts_of("\n\n".join(paragraphs), CharConfig(method="Recursive", max_chars=30))
    print(result)
    assert result == paragraphs


def test_recursive_falls_back_to_sentences():
    # one paragraph with no blank lines: it must split on ". " instead
    text = "The cat sat on the mat. The dog barked loudly. Birds fly south in winter."
    result = texts_of(text, CharConfig(method="Recursive", max_chars=30))
    print(result)
    assert all(len(c) <= 30 for c in result)
    assert result == [
        "The cat sat on the mat.",
        "The dog barked loudly.",
        "Birds fly south in winter.",
    ]


def test_recursive_keeps_period_with_its_sentence():
    result = texts_of("The cat sat on the mat. The dog barked loudly.", CharConfig(method="Recursive", max_chars=30))
    print(result)
    assert all(not c.startswith(".") for c in result)
    assert result[0].endswith("mat.")


def test_recursive_chunk_can_be_shorter_than_chunk_size():
    # "aaaa bbbb cccc" = 14 chars. Two words fit in 10 ("aaaa bbbb" = 9),
    # a third does not, so the first chunk stops at 9 and is shorter than 10.
    result = texts_of("aaaa bbbb cccc", CharConfig(method="Recursive", max_chars=10))
    print(result)
    assert result == ["aaaa bbbb", "cccc"]


def test_recursive_falls_back_to_characters():
    # no separator at all: only the "" separator can split it
    result = texts_of("a" * 25, CharConfig(method="Recursive", max_chars=10))
    print(result)
    assert result == ["a" * 10, "a" * 10, "a" * 5]


# ---- Provenance: every chunk knows where it came from ----

def test_chunk_carries_page_number_and_section():
    page = Page(number=7, text="abcdefghij", section="Intro")
    result = chunk_page(page, build_splitter(FixedConfig(max_chars=4)))
    print(result)
    assert all(c.page_number == 7 and c.section == "Intro" for c in result)


@pytest.mark.parametrize("config", [
    FixedConfig(max_chars=30),
    CharConfig(method="Fixed-Overlap", max_chars=30, overlap_chars=10),
    TokenBasedConfig(max_tokens=8),
    CharConfig(method="Sentence", max_chars=50),
    CharConfig(method="Paragraph", max_chars=30),
    CharConfig(method="Recursive", max_chars=30),
], ids=lambda config: config.method)
def test_start_index_points_at_the_chunk_in_the_page_text(config):
    text = "The cat sat on the mat. The dog barked loudly. Birds fly south in winter."
    result = chunks_of(text, config)
    print(result)
    assert result
    for c in result:
        assert c.start_index is not None
        assert text[c.start_index : c.start_index + len(c.text)] == c.text


def test_identical_chunks_get_their_own_start_index():
    result = chunks_of("ab" * 5, FixedConfig(max_chars=2))
    print(result)
    assert [c.start_index for c in result] == [0, 2, 4, 6, 8]


class _Rewriter:
    """A splitter that changes the text, the way a sloppy one would."""

    def split_text(self, text: str) -> list[str]:
        return ["hello world"]


def test_locating_splitter_says_none_when_the_text_was_rewritten():
    result = LocatingSplitter(_Rewriter()).split("hello  world")
    print(result)
    assert result == [Piece("hello world", None)]


def test_chunk_pages_keeps_each_page_number():
    pages = [Page(number=1, text="abcdefgh"), Page(number=2, text="ijklmnop")]
    result = chunk_pages(pages, FixedConfig(max_chars=4))
    print(result)
    assert [(c.page_number, c.text) for c in result] == [
        (1, "abcd"), (1, "efgh"), (2, "ijkl"), (2, "mnop"),
    ]


# ---- Bad input cannot be written, or fails early ----

def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValidationError):
        CharConfig(method="Fixed-Overlap", max_chars=4, overlap_chars=4)
    with pytest.raises(ValidationError):
        TokenBasedConfig(max_tokens=4, overlap_tokens=4)


def test_fixed_has_no_overlap_setting():
    with pytest.raises(ValidationError):
        FixedConfig(max_chars=4, overlap_chars=2)  # type: ignore[call-arg]


def test_semantic_has_no_overlap_setting():
    with pytest.raises(ValidationError):
        SemanticConfig(max_tokens=512, overlap_tokens=10)  # type: ignore[call-arg]


def test_similarity_threshold_is_only_for_semantic():
    with pytest.raises(ValidationError):
        CharConfig(method="Recursive", max_chars=100, similarity_threshold=0.5)  # type: ignore[call-arg]


@pytest.mark.parametrize("threshold", [0, 1, -0.5, 1.5])
def test_similarity_threshold_must_be_between_zero_and_one(threshold):
    with pytest.raises(ValidationError):
        SemanticConfig(max_tokens=512, similarity_threshold=threshold)


def test_size_must_be_positive():
    with pytest.raises(ValidationError):
        FixedConfig(max_chars=0)
    with pytest.raises(ValidationError):
        TokenBasedConfig(max_tokens=0)


@pytest.mark.parametrize("method", ["Fixed", "Token-Based", "Semantic", "Proposition", "Nonsense"])
def test_char_config_only_takes_the_methods_that_count_characters_and_overlap(method):
    with pytest.raises(ValidationError):
        CharConfig(method=method, max_chars=4)  # type: ignore[arg-type]


def test_page_number_starts_at_one():
    with pytest.raises(ValidationError):
        Page(number=0, text="x")


# ---- Semantic (needs the small embedding model, downloaded on first use) ----

CATS = (
    "The cat sat on the warm mat by the window. The cat purred while the kitten slept nearby. "
    "Our cat likes to chase a small red ball. The kitten drinks milk from a shallow blue bowl. "
    "Both cats curl up on the sofa every evening. A cat grooms its fur with a rough tongue. "
)
MONEY = (
    "The central bank raised interest rates again this quarter. Investors sold bonds as yields climbed higher. "
    "Mortgage rates followed the bond market upward across the country. Inflation data pushed stock prices lower. "
    "Analysts expect another rate decision after the next meeting. Banks reported higher profits on lending margins. "
)
SPACE = (
    "The rocket reached orbit after a flawless launch. Astronauts docked with the station two days later. "
    "The telescope captured images of a distant galaxy cluster. Engineers tested the new heat shield on the capsule. "
    "A probe will land on the icy moon next decade. The crew measured radiation levels during the spacewalk. "
)


def semantic_chunks(text: str, threshold: float) -> list[Chunk]:
    return chunks_of(text, SemanticConfig(max_tokens=512, similarity_threshold=threshold))


def test_semantic_cuts_where_the_topic_changes():
    text = CATS + MONEY + SPACE
    result = semantic_chunks(text, threshold=0.3)
    print([(c.start_index, c.text[:30]) for c in result])
    assert [c.start_index for c in result] == [0, len(CATS), len(CATS) + len(MONEY)]


def test_semantic_chunks_are_exact_slices_of_the_page():
    text = CATS + MONEY + SPACE
    for threshold in (0.3, 0.5, 0.7):
        result = semantic_chunks(text, threshold)
        print(threshold, [c.start_index for c in result])
        assert "".join(c.text for c in result) == text
        for c in result:
            assert c.start_index is not None
            assert text[c.start_index : c.start_index + len(c.text)] == c.text


def test_semantic_higher_threshold_gives_more_chunks():
    text = CATS + MONEY + SPACE
    low = semantic_chunks(text, threshold=0.3)
    high = semantic_chunks(text, threshold=0.7)
    print(len(low), len(high))
    assert len(high) > len(low)


# ---- Hierarchical: big parents, small children inside them ----

def hierarchy_of(text: str, parent: int = 400, child: int = 100) -> list[Chunk]:
    return chunks_of(text, HierarchicalConfig(parent_max_chars=parent, child_max_chars=child))


def test_hierarchical_children_sit_inside_their_parent():
    text = CATS + MONEY + SPACE
    result = hierarchy_of(text)
    by_id = {c.id: c for c in result}
    children = [c for c in result if c.parent_id is not None]
    print(len(result), len(children))
    assert children
    assert len(children) < len(result)
    for child in children:
        assert child.parent_id is not None
        parent = by_id[child.parent_id]
        assert parent.parent_id is None
        assert parent.start_index is not None and child.start_index is not None
        assert parent.start_index <= child.start_index
        assert child.start_index + len(child.text) <= parent.start_index + len(parent.text)
        assert child.text in parent.text


def test_hierarchical_every_chunk_is_an_exact_slice_of_the_page():
    text = CATS + MONEY + SPACE
    for c in hierarchy_of(text):
        assert c.start_index is not None
        assert text[c.start_index : c.start_index + len(c.text)] == c.text


def test_hierarchical_parents_are_bigger_than_children():
    result = hierarchy_of(CATS + MONEY + SPACE)
    parents = [c for c in result if c.parent_id is None]
    children = [c for c in result if c.parent_id is not None]
    assert all(len(p.text) <= 400 for p in parents)
    assert all(len(c.text) <= 100 for c in children)
    assert max(len(p.text) for p in parents) > max(len(c.text) for c in children)


def test_ids_are_unique_and_every_parent_exists():
    result = hierarchy_of(CATS + MONEY + SPACE)
    ids = [c.id for c in result]
    assert len(ids) == len(set(ids))
    assert all(c.parent_id in ids for c in result if c.parent_id is not None)


def test_leaves_of_a_hierarchy_are_the_children():
    result = hierarchy_of(CATS + MONEY + SPACE)
    assert leaves(result) == [c for c in result if c.parent_id is not None]


def test_leaves_of_flat_chunking_are_all_the_chunks():
    result = chunks_of("abcdefghij", FixedConfig(max_chars=4))
    assert all(c.parent_id is None for c in result)
    assert leaves(result) == result


def test_ids_stay_unique_across_pages():
    pages = [Page(number=1, text="abcdefgh"), Page(number=2, text="ijklmnop")]
    result = chunk_pages(pages, FixedConfig(max_chars=4))
    assert [c.id for c in result] == ["p1-0", "p1-1", "p2-0", "p2-1"]


def test_hierarchical_children_must_be_smaller_than_the_parent():
    with pytest.raises(ValidationError):
        HierarchicalConfig(parent_max_chars=100, child_max_chars=100)
    with pytest.raises(ValidationError):
        HierarchicalConfig(parent_max_chars=100, child_max_chars=50, child_overlap_chars=50)


def test_hierarchical_has_no_parent_overlap_setting():
    with pytest.raises(ValidationError):
        HierarchicalConfig(parent_max_chars=100, child_max_chars=50, parent_overlap_chars=10)  # type: ignore[call-arg]
