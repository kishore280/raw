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

Put your PDF at `corpus/dm.pdf`. The tests that use the real book are skipped when it is missing. The `corpus/` folder is not in git.

## Use

```python
from pathlib import Path
from chunking import chunk_pdf
from configs import CharConfig

chunks = chunk_pdf(Path("corpus/dm.pdf"), CharConfig(method="Recursive", max_chars=1000, overlap_chars=100))
chunks[0]  # Chunk(id='p1-0', text=..., page_number=1, section=None, start_index=0)
```

The first run parses the PDF (minutes for a book). The pages are cached in `.cache/`, so the next run takes a fraction of a second.

## Methods

One config type for each kind of method (see `configs.py`):

- `FixedConfig`: fixed size, no overlap
- `CharConfig(method=...)`: `"Fixed-Overlap"`, `"Sentence"`, `"Paragraph"`, `"Recursive"`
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
