# raw-prep

Cut a PDF into chunks. Every chunk keeps its page number, its section, and its exact position in the page text.

`story.md` tells how it was built, what went wrong, and why each choice was made.

## Setup

Needs Python 3.13 and pip 25.1 or newer.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e . --group dev
python -c "import nltk; nltk.download('punkt_tab')"   # the Sentence method needs this data
```

The book is at `corpus/dm.pdf`. The tests that use the real book are skipped when it is missing.

The code is the `chunking/` package: `splitters` (chunk a PDF), `configs`, `loaders`, `cleaning`, `models`, `propositions`. The tests are in `tests/`.

## Use

```python
from pathlib import Path
from chunking.configs import CharConfig
from chunking.splitters import chunk_pdf

chunks = chunk_pdf(Path("corpus/dm.pdf"), CharConfig(method="Recursive", max_chars=1000, overlap_chars=100))
chunks[0]  # Chunk(id='p1-0', text=..., page_number=1, section=None, start_index=0)
```

The first run parses the PDF (minutes for a book). The pages are cached in `.cache/`, so the next run takes a fraction of a second.

## Methods

One config type for each kind of method (see `chunking/configs.py`):

- `FixedConfig`: fixed size, no overlap
- `CharConfig(method=...)`: `"Fixed-Overlap"`, `"Sentence"`, `"Paragraph"`, `"Recursive"`
- `StructureConfig`: cuts at the headings of the page; a long section is cut again
- `TokenBasedConfig`: size counted in tokens
- `SemanticConfig`: cuts where the meaning changes (small embedding model)
- `PropositionConfig`: a model on OpenRouter rewrites each passage as short facts (no position). Put `OPENROUTER_API_KEY` in `.env` (see `.env.example`). Slow on free models, about 37 s for each passage
- `HierarchicalConfig`: big parent chunks with small child chunks inside them (`parent_id`)

## Tests

```powershell
pytest
pyright
```

## Book

`corpus/dm.pdf` is the book *Algorithms for Decision Making* (MIT Press), licensed CC BY-NC-ND. It is shared here unchanged, for non-commercial use, with credit to its authors.
