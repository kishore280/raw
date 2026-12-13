import httpx
import pytest
from pydantic import ValidationError

from chunking.splitters import PropositionSplitter, build_splitter, chunk_page, leaves
from chunking.configs import CharConfig, PropositionConfig
from chunking.models import Page
from chunking.propositions import OpenRouterExtractor


def fake_extract(passage: str) -> list[str]:
    return [f"fact from: {passage[:10]}"]


def test_one_fact_list_per_passage():
    passages = build_splitter(CharConfig(method="Recursive", max_chars=30))
    splitter = PropositionSplitter(passages, fake_extract)
    pieces = splitter.split("First paragraph here.\n\nSecond paragraph here.")
    assert [p.text for p in pieces] == ["fact from: First para", "fact from: Second par"]


def test_facts_have_no_position_but_keep_page_and_section():
    splitter = PropositionSplitter(build_splitter(CharConfig(method="Recursive", max_chars=100)), fake_extract)
    page = Page(number=7, text="Some text about a thing.", section="Chapter 1")
    chunks = chunk_page(page, splitter)
    assert [(c.page_number, c.section, c.start_index, c.parent_id) for c in chunks] == [(7, "Chapter 1", None, None)]
    assert leaves(chunks) == chunks


def test_empty_answer_gives_no_chunk():
    splitter = PropositionSplitter(build_splitter(CharConfig(method="Recursive", max_chars=100)), lambda _: [])
    assert chunk_page(Page(number=1, text="Page furniture."), splitter) == []


def test_config_has_no_overlap_setting():
    with pytest.raises(ValidationError):
        PropositionConfig(overlap_chars=10)  # type: ignore[call-arg]


def test_extractor_needs_a_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("chunking.propositions.load_dotenv", lambda: None)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        OpenRouterExtractor("some/model")


def test_extractor_reads_the_model_answer(monkeypatch: pytest.MonkeyPatch):
    sent: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["auth"] = request.headers["authorization"]
        sent["body"] = request.read().decode()
        content = '{"propositions": [" A is B. ", "", "C is D."]}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    extractor = OpenRouterExtractor("some/model", api_key="k")
    extractor._client = httpx.Client(headers={"Authorization": "Bearer k"}, transport=httpx.MockTransport(handler))
    assert extractor("A passage.") == ["A is B.", "C is D."]
    assert sent["auth"] == "Bearer k"
    assert "A passage." in sent["body"] and "some/model" in sent["body"]
