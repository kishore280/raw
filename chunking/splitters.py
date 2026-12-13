import re
from pathlib import Path
from typing import Callable, NamedTuple, Protocol

from chonkie import SemanticChunker
from langchain_text_splitters import CharacterTextSplitter
from langchain_text_splitters.character import RecursiveCharacterTextSplitter
from langchain_text_splitters.nltk import NLTKTextSplitter

from chunking.cleaning import drop_repeated_lines
from chunking.configs import (
    CharConfig,
    ChunkConfig,
    FixedConfig,
    HierarchicalConfig,
    PropositionConfig,
    SemanticConfig,
    StructureConfig,
    TokenBasedConfig,
)
from chunking.loaders import CACHE_DIR, load_pdf_cached
from chunking.models import Chunk, Page
from chunking.propositions import OpenRouterExtractor


class Piece(NamedTuple):
    text: str
    start: int | None  # where text starts in the page; None when the splitter rewrote it
    parent: int | None = None  # index of the parent piece in the same list


class Splitter(Protocol):
    def split(self, text: str) -> list[Piece]: ...


class _SplitsText(Protocol):
    def split_text(self, text: str) -> list[str]: ...


class LocatingSplitter:
    """LangChain splitters return strings only. This finds where each string starts."""

    def __init__(self, inner: _SplitsText) -> None:
        self._inner = inner

    def split(self, text: str) -> list[Piece]:
        pieces: list[Piece] = []
        cursor = 0  # pieces come in order, so each one starts after the previous one started
        for part in self._inner.split_text(text):
            start = text.find(part, cursor)
            if start >= 0:
                cursor = start + 1
            pieces.append(Piece(part, start if start >= 0 else None))
        return pieces


class SemanticSplitter:
    """chonkie already knows where each chunk starts. Keep it."""

    def __init__(self, chunker: SemanticChunker) -> None:
        self._chunker = chunker

    def split(self, text: str) -> list[Piece]:
        return [Piece(chunk.text, chunk.start_index) for chunk in self._chunker.chunk(text)]


class HierarchicalSplitter:
    """Cuts the page into parents, then cuts each parent into children. A child is inside its parent."""

    def __init__(self, parents: Splitter, children: Splitter) -> None:
        self._parents = parents
        self._children = children

    def split(self, text: str) -> list[Piece]:
        pieces: list[Piece] = []
        for parent in self._parents.split(text):
            parent_index = len(pieces)
            pieces.append(parent)
            for child in self._children.split(parent.text):
                start = None if parent.start is None or child.start is None else parent.start + child.start
                pieces.append(Piece(child.text, start, parent=parent_index))
        return pieces


_HEADING = re.compile(r"^#{1,6} ", re.MULTILINE)


def _has_body(text: str) -> bool:
    return any(line.strip() and not line.startswith("#") for line in text.split(chr(10)))


class StructureSplitter:
    """Cuts the page before each heading. A heading with no text under it joins the next section.
    A section longer than max_chars is cut again, and its parts keep their exact position."""

    def __init__(self, max_chars: int, long_sections: Splitter) -> None:
        self._max_chars = max_chars
        self._long_sections = long_sections

    def split(self, text: str) -> list[Piece]:
        if not text.strip():
            return []
        cuts = [0]
        for heading in _HEADING.finditer(text):
            if heading.start() > 0 and _has_body(text[cuts[-1]:heading.start()]):
                cuts.append(heading.start())
        pieces: list[Piece] = []
        for start, end in zip(cuts, cuts[1:] + [len(text)]):
            section = text[start:end]
            if len(section) <= self._max_chars:
                pieces.append(Piece(section, start))
                continue
            for part in self._long_sections.split(section):
                pieces.append(Piece(part.text, None if part.start is None else start + part.start))
        return pieces


class PropositionSplitter:
    """Cuts the page into passages, then turns each passage into facts.
    The facts are rewritten text, so they have no position. The page and section stay."""

    def __init__(self, passages: Splitter, extract: Callable[[str], list[str]]) -> None:
        self._passages = passages
        self._extract = extract

    def split(self, text: str) -> list[Piece]:
        return [
            Piece(fact, None)
            for passage in self._passages.split(text)
            for fact in self._extract(passage.text)
        ]


def _char_splitter(config: CharConfig) -> _SplitsText:
    size = config.max_chars
    overlap = config.overlap_chars
    match config.method:
        case "Fixed-Overlap":
            return CharacterTextSplitter(
                separator = "",
                chunk_size = size,
                chunk_overlap = overlap,
            )
        case "Sentence":
            # Joins whole sentences up to max_chars.
            # use_span_tokenize keeps the original text between sentences, so chunks are exact slices
            return NLTKTextSplitter(
                separator = "",
                use_span_tokenize = True,
                chunk_size = size,
                chunk_overlap = overlap,
            )
        case "Paragraph":
            # A blank-line run of any length ends a paragraph, and stays with it ("end"),
            # so the pieces join back into the exact page text
            return CharacterTextSplitter(
                separator = r"\n{2,}",
                is_separator_regex = True,
                keep_separator = "end",
                chunk_size = size,
                chunk_overlap = overlap,
            )
        case "Recursive":
            return RecursiveCharacterTextSplitter(
                separators = ["\n\n", "\n", ". ", " ", ""],
                keep_separator = "end",
                chunk_size = size,
                chunk_overlap = overlap,
            )


def build_splitter(config: ChunkConfig) -> Splitter:
    match config:
        case FixedConfig():
            return LocatingSplitter(CharacterTextSplitter(
                separator = "",
                chunk_size = config.max_chars,
                chunk_overlap = 0,
            ))
        case CharConfig():
            return LocatingSplitter(_char_splitter(config))
        case StructureConfig():
            long_sections = CharConfig(method="Recursive", max_chars=config.max_chars)
            return StructureSplitter(config.max_chars, build_splitter(long_sections))
        case HierarchicalConfig():
            parents = CharConfig(method="Recursive", max_chars=config.parent_max_chars)
            children = CharConfig(
                method="Recursive",
                max_chars=config.child_max_chars,
                overlap_chars=config.child_overlap_chars,
            )
            return HierarchicalSplitter(build_splitter(parents), build_splitter(children))
        case TokenBasedConfig():
            # Size and overlap count tokens, but cuts fall on text separators.
            # A plain token splitter cuts bytes and can split one character in half
            return LocatingSplitter(RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                encoding_name = "cl100k_base",
                separators = ["\n\n", "\n", ". ", " ", ""],
                keep_separator = "end",
                chunk_size = config.max_tokens,
                chunk_overlap = config.overlap_tokens,
            ))
        case PropositionConfig():
            passages = CharConfig(method="Recursive", max_chars=config.passage_max_chars)
            return PropositionSplitter(build_splitter(passages), OpenRouterExtractor(config.model))
        case SemanticConfig():
            # A chunk ends where the meaning changes. max_tokens is the largest chunk allowed
            return SemanticSplitter(SemanticChunker(
                embedding_model = config.embedding_model,
                threshold = config.similarity_threshold,
                chunk_size = config.max_tokens,
                min_sentences_per_chunk = config.min_sentences,
            ))


def chunk_page(page: Page, splitter: Splitter) -> list[Chunk]:
    pieces = splitter.split(page.text)
    ids = [f"p{page.number}-{i}" for i in range(len(pieces))]
    return [
        Chunk(
            id = ids[i],
            parent_id = None if piece.parent is None else ids[piece.parent],
            text = piece.text,
            page_number = page.number,
            section = page.section,
            start_index = piece.start,
        )
        for i, piece in enumerate(pieces)
    ]


def leaves(chunks: list[Chunk]) -> list[Chunk]:
    """The chunks that are nobody's parent. These are the ones to index. Flat chunking: all of them."""
    parent_ids = {c.parent_id for c in chunks if c.parent_id is not None}
    return [c for c in chunks if c.id not in parent_ids]


def chunk_pages(pages: list[Page], config: ChunkConfig) -> list[Chunk]:
    splitter = build_splitter(config)
    return [chunk for page in pages for chunk in chunk_page(page, splitter)]


def chunk_pdf(
    path: Path,
    config: ChunkConfig,
    cache_dir: Path = CACHE_DIR,
    drop_page_furniture: bool = True,
) -> list[Chunk]:
    """The cache holds the raw pages. Removing repeated header and footer lines is a cheap step after it."""
    pages = load_pdf_cached(path, cache_dir)
    if drop_page_furniture:
        pages = drop_repeated_lines(pages)
    return chunk_pages(pages, config)
