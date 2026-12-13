# Story: chunks that lost their position

This file tells how we found and fixed a bug in the chunker. It also records what we learned.

## Goal

Read a PDF (`corpus/dm.pdf`, 700 pages) and cut it into chunks. Every chunk must keep its details:

- `page_number`
- `section`
- `start_index`: where the chunk starts inside `Page.text`

`start_index` can be `None`. `None` means "unknown". We chose this on purpose. A type that can say "unknown" is honest. A guessed number is not.

## The first design

```
Page --> build_splitter(config) --> splitter.create_documents(...) --> Chunk
```

We asked LangChain to compute the position (`add_start_index=True`).
All 25 tests passed. They used small texts and an overlap of 0.

## The symptom

We ran the whole book once (700 pages). The load took 455 seconds. Chunking took 0.1 to 1 second.

| Method | Chunks | `start_index` was `None` |
|---|---|---|
| Recursive | 2087 | 0 |
| Paragraph | 2001 | 655 |
| Token-Based | 2175 | 943 |

Paragraph and Token-Based lost the position for about one third to one half of their chunks. The small tests did not show this.

## The investigation

We loaded 30 pages only (about 20 seconds, not 7 minutes) and looked at real failing chunks.

**Step 1. Which chunks fail, and what is different?**
For each failing chunk we found the first character where the chunk and the page text differ.

**Paragraph.** All 28 failures differed at the same place:

```
chunk: ' , _a_ ). \n\n<!-- Start of '
page : ' , _a_ ). \n\n\n\n<!-- Start o'
```

The page text has four newlines before every equation block. `pymupdf4llm` writes an empty paragraph there. The splitter drops the empty piece and joins the rest with two newlines. So the chunk is rebuilt text. It is not an exact slice of the page.

**Token-Based.** The failing chunks matched the page text exactly. The text was fine. Only the position search failed.

**Step 2. Why did LangChain miss them?**
We read `langchain_text_splitters/base.py`:

```python
offset = index + previous_chunk_len - self._chunk_overlap   # line 139
index = text.find(chunk, max(0, offset))
```

The code treats the overlap as characters. Token-Based counts the overlap in tokens. 32 tokens are about 130 characters. LangChain starts its search too late, finds nothing, and stores `-1`. After one `-1`, the next search starts from a wrong place, so the failures spread.

The small tests used an overlap of 0. That is why they passed.

A web search also found a LangChain issue (#41190): `add_start_index` gives the wrong position for duplicate chunks. This is a second reason not to depend on it.

**Step 3. What do other projects do?**
- They clean whitespace before chunking. The offsets then point into the cleaned text.
- One project (IntelliRAG PR #44) normalized the text but kept offsets for the original text. The positions drifted. We avoid this: our offsets point into `Page.text`, and that is the cleaned text.
- LlamaIndex also allows an empty `start_char_idx`.

## The fixes

**Fix 1. We find the position ourselves** (`chunking/splitters.py`, `chunk_page`):

```python
cursor = 0
for text in splitter.split_text(page.text):
    start = page.text.find(text, cursor)
    if start >= 0:
        cursor = start + 1
```

- It works for every method and for any overlap unit.
- Identical chunks get their own position, because the search moves forward.
- `add_start_index` is gone from all splitters.

**Fix 2. We remove the empty paragraphs** (`chunking/loaders.py`, `collapse_blank_lines`):

```python
re.sub(r"\n{3,}", "\n\n", text)
```

Only extra blank lines are removed. No words are removed.

**New tests (3):**
- Token-Based with overlap keeps exact positions.
- Identical chunks (`"ab" * 5`) get positions `[0, 2, 4, 6, 8]`.
- `collapse_blank_lines` keeps normal paragraph breaks.

## The result

Measured on the same 30 pages (pages 301 to 330):

| Method | `None` before | `None` after |
|---|---|---|
| Paragraph | 28 of 87 | 0 of 87 |
| Token-Based | 36 of 85 | 3 of 85 |
| Recursive | 0 | 0 |
| Fixed-Overlap | 0 | 0 |
| Sentence | - | 77 of 80 |

No chunk has a wrong position. A position is exact or `None`. All 37 tests pass, and Pyright shows 0 errors.

## Lessons

1. **Small tests with an overlap of 0 hide bugs.** Run the real data early.
2. **Read the library code when a number looks wrong.** The cause was one line.
3. **Do not depend on a library detail that you can compute yourself.** Finding the position is 4 lines of code.
4. **"Unknown" is a valid answer.** `None` is better than a wrong number.
5. **Measure first.** The load takes 7.6 minutes. Chunking takes seconds. Cache the parsed pages before anything else.

## The two open items, investigated

Measured on the same 30 pages. No code was changed for these two items yet.

### Token-Based: 3 chunks with `None`

All 3 chunks contain the replacement character `U+FFFD`. The page text has a real character in the same place: `\U0001d4ae` (the math letter, script S). It uses 4 bytes in UTF-8.

The tokenizer works on bytes. A token boundary fell inside the 4 bytes. The chunk got half a character, and decoding turned it into `U+FFFD`. So the chunk text is damaged. It is not only the position that is lost. `None` is the honest answer here.

Possible fixes:
- Accept `None` (today).
- Use `RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)`. It counts tokens but cuts on text separators, so it never cuts inside a character. This changes what "Token-Based" means.

### Sentence: 77 of 80 chunks with `None`

`NLTKTextSplitter` has a setting for this: `use_span_tokenize=True` with `separator=""`. It keeps the original text between sentences, so chunks are exact slices of the page.

| Setting | Chunks | `None` |
|---|---|---|
| default (`separator="\n\n"`) | 80 | 77 |
| `separator=" "` | 79 | 63 |
| `use_span_tokenize=True`, `separator=""` | 80 | **0** |

Guessing the separator (`" "`) only helps a little. Using the real spans fixes it.

### Lesson

When a library offers a mode that keeps the original text, use it. Do not try to join the pieces back in a way that looks the same.

## Fix 3: Sentence uses the real sentence spans

One setting changed in `build_splitter`:

```python
NLTKTextSplitter(separator = "", use_span_tokenize = True, chunk_size = size, chunk_overlap = overlap)
```

- Sentence now gives exact positions: `None` went from 77 of 80 to **0 of 80** on the 30 test pages.
- Now no method is a special case. The test that said "Sentence has no positions" is gone.
- New test: a token that cuts a character in half (`"\U0001d4ae" * 6` with `chunk_size=1`) gives `start_index=None`. It is now the only case where `None` is expected, and a test locks it in.
- `Sentence` and `Paragraph` joined the test that checks `text[start : start + len(chunk)] == chunk`.
- 39 tests pass.

## Token-Based: an experiment (not applied yet)

We compared the current splitter with `RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)`. It counts tokens but cuts on text separators (`"\n\n"`, `"\n"`, `". "`, `" "`). Same 30 pages, size 256 tokens, overlap 32:

| | Chunks | `None` | Tokens min / median / max |
|---|---|---|---|
| Token-Based (today) | 85 | 3 | 33 / 256 / 256 |
| `from_tiktoken_encoder` + separators | 94 | **0** | 6 / 199 / 255 |

About the count of chunks with `U+FFFD`: the page text itself has some `U+FFFD`, because `pymupdf4llm` could not map some math glyphs. So that count is not a measure of damage. The honest measure is `None`: a chunk that is not found in the page was damaged by the splitter.

What the numbers say:
- The new splitter damages nothing (`None` = 0) and never goes over the token limit.
- Chunks are shorter on average (median 199, not 256), because they stop at a separator. This is the same effect we saw with Recursive.

Decision: replace the old splitter. We did.

## Fix 4: Token-Based cuts on text, not on bytes

`build_splitter` now uses `RecursiveCharacterTextSplitter.from_tiktoken_encoder(...)` for "Token-Based". `chunk_size` and `chunk_overlap` still count tokens. The cuts fall on `"\n\n"`, `"\n"`, `". "`, `" "`, and last of all, one character.

- The old test (`start_index` is `None` when a token cuts a character) is replaced. The new test says the opposite: `"\U0001d4ae" * 6` with `chunk_size=1` gives no `U+FFFD`, the chunks join back into the original text, and every chunk has a position.
- New test: no chunk goes over the token limit (checked with `tiktoken`).
- The `TokenTextSplitter` import is gone.
- 40 tests pass. Pyright shows 0 errors.

What changed in meaning: before, a chunk was exactly 256 tokens, cut anywhere, even inside a word or a character. Now a chunk is at most 256 tokens and ends at a text boundary. The median is smaller (199 in the 30-page test). This is the normal trade in a recursive splitter.

## The final check: the whole book

After all four fixes we ran the whole book (700 pages) with every method. `wrong` counts chunks whose `start_index` does not point at the chunk text. Load time: 443 seconds.

| Method | Settings | Chunks | `None` | `wrong` | Chunk time |
|---|---|---|---|---|---|
| Fixed | 1000 | 1788 | 0 | 0 | 4.5s |
| Fixed-Overlap | 1000, overlap 100 | 1860 | 0 | 0 | 1.9s |
| Token-Based | 256 tokens, overlap 32 | 2565 | 0 | 0 | 1.1s |
| Sentence | 1000 | 1894 | 0 | 0 | 0.9s |
| Paragraph | 1000 | 2001 | 0 | 0 | 0.0s |
| Recursive | 1000, overlap 100 | 2086 | 0 | 0 | 0.0s |

Compare with the first run:

| Method | `None` at the start | `None` at the end |
|---|---|---|
| Paragraph | 655 of 2001 | **0 of 2001** |
| Token-Based | 943 of 2175 | **0 of 2565** |

Every chunk of every method now points exactly at its text in the page. The Token-Based chunk count went up (2175 to 2565) because chunks now stop at text boundaries and are shorter.

## Semantic chunking, and what the first version got wrong

We added "Semantic" (cut where the meaning changes).

- `nomic-embed-text-v1.5` crashed: its custom code calls a function that `transformers` 5.x removed (`get_extended_attention_mask`).
- LangChain's `SemanticChunker` lives in `langchain-experimental`, and the package printed that it is being sunset. It also joins sentences with one space (so positions are lost) and has no size limit.
- We used `chonkie` instead. We read its source: each chunk has `start_index` and `end_index`, and sentences join with `""`, so chunks are exact slices. Its default model (`minishlab/potion-base-32M`) is small and runs on CPU.
- On 30 pages: `threshold=0.8` gave 219 chunks (median 213 characters, Recursive gave 89 with median 794). Lower thresholds and `min_sentences_per_chunk=3` give bigger chunks. On a text with three topics, `threshold=0.3` cut exactly at both topic changes. A text of only 6 sentences gave one chunk (too short for the window).

The first version of Semantic was a patch, and we said so:
1. An adapter kept only Chonkie's text. `chunk_page` then searched for the text again. We threw away exact positions and guessed them back.
2. `collapse_blank_lines` changed `Page.text` because the Paragraph splitter needed it. That treated a symptom.
3. `similarity_threshold` sat in the general config, and a check rejected it for other methods.
4. The model name and `min_sentences_per_chunk=3` were hard-coded.
5. `chunk_size` meant characters for some methods and tokens for others.

## Fix 5: the core clean-up

1. **Splitters return positions.** A splitter has one method, `split(text) -> list[Piece]`, where `Piece` is `(text, start)`. Chonkie gives its own positions. LangChain splitters return strings only, so `LocatingSplitter` finds the positions, in one place. `chunk_page` is now a plain loop.
2. **Paragraph keeps the original text.** The separator is the regex `\n{2,}` with `keep_separator="end"`, so any run of blank lines stays with its paragraph and the pieces join back into the exact page text. `collapse_blank_lines` is deleted. `Page.text` is exactly what the parser gave.
3. **One config type per method** (`chunking/configs.py`): `FixedConfig`, `FixedOverlapConfig`, `TokenBasedConfig`, `SentenceConfig`, `ParagraphConfig`, `RecursiveConfig`, `SemanticConfig`. All forbid unknown fields, so `FixedConfig(overlap_chars=2)` cannot be written. `parse_config(dict)` picks the type from `"method"` for config that comes from a file.
4. **Hard-coded values are fields.** `SemanticConfig` has `similarity_threshold`, `min_sentences`, and `embedding_model`.
5. **Names carry units.** `max_chars` and `overlap_chars` count characters. `max_tokens` and `overlap_tokens` count tokens.
6. **"Proposition" is not a type.** It is not written, so asking for it is an error when the config is parsed, not a `NotImplementedError` later.

51 tests pass. Pyright shows 0 errors. Because `build_splitter` matches on the config classes, Pyright reports a missing `case` if a new config type is added.

## Fix 6: the config types were over-engineered

Fix 5 made 7 config classes. Four of them (`FixedOverlapConfig`, `SentenceConfig`, `ParagraphConfig`, `RecursiveConfig`) had the same fields and differed only in the name of the method. `parse_config` and a `TypeAdapter` were used only by tests, for "config from a file", which we do not have.

Rule we used: make a new type only when the data is different.

- 7 classes became 4: `FixedConfig` (no overlap), `CharConfig` (`method` is one of `"Fixed-Overlap"`, `"Sentence"`, `"Paragraph"`, `"Recursive"`, with `max_chars` and `overlap_chars`), `TokenBasedConfig`, and `SemanticConfig`.
- `parse_config`, the `TypeAdapter`, and the discriminated union were deleted. `ChunkConfig` is a plain union of the 4 classes.
- `build_splitter` matches on the class. For `CharConfig` it calls `_char_splitter`, which matches on `config.method`. Pyright still reports a missing case, because `method` is a `Literal`.
- Safety is the same: `CharConfig(method="Fixed", ...)`, `"Token-Based"`, `"Semantic"`, `"Proposition"`, and unknown names are all rejected. `FixedConfig(overlap_chars=2)` still cannot be written.
- Lines: `chunking/configs.py` 85 to 56, `chunking/splitters.py` 141 to 140, `tests/test_chunking.py` 347 to 326.
- 60 tests pass. Pyright shows 0 errors.

## The cache and the page header and footer

- `load_pdf_cached(path)` parses the PDF once and saves the pages as JSON in `.cache/`. The file name holds the hash of the PDF, the `pymupdf4llm` and `pymupdf` versions, and the header/footer option, so a change in any of them makes a new file. A damaged cache file is parsed again. Writes go to a temp file first and are then renamed, so a half-written file cannot appear.
- First load of the whole book: 288 seconds. Second load, from the cache: 0.09 seconds.
- `load_pdf` drops the running header and the copyright footer by default (`keep_header_footer=False`). The layout model labels blocks as `page-header` and `page-footer`.
- A test showed the risk: a short line near the top of a tiny test page was labeled a header, and the page came out empty. The layout model decides by position and look, so a page with little text can lose real text.

### Check: does dropping the header and footer lose text?

We parsed the whole book twice (with and without the option) and compared every page.

- Characters: 1,452,595 became 1,397,069. That is 55,526 removed (3.8%).
- Running headers are gone (no header-like first line left, by our patterns).
- **3 pages became empty**, and each held one short line of real content: page 1 (the title, `Algorithms for Decision Making`), page 5 (the dedication, `To our families`), and page 581 (a part title, `appendices`).
- **The footer is mostly still there.** 623 pages carry the copyright line. After dropping, 408 pages still carry it. The model removed it on only 215 pages (34%).
- 14 more removed lines (like `1.4. history`) are running headers that hold only a section title. Removing them is correct.
- Timing: first load 288 s (default) and 322 s (kept). Both are cached.

Conclusion: the layout model decides by position and look. It misses most footers, and it drops a lone line at the top of a page. It is not a reliable rule. Proposed: keep the raw page text by default (nothing is lost, the cache holds raw pages), and remove lines that repeat on many pages in a separate step.

## Fix 7: parent-child (hierarchical) chunking

Idea (called small-to-big, parent document retrieval, or hierarchical chunking): search with small chunks, which are precise, and give the LLM the bigger parent chunk, which has more context. LangChain has `ParentDocumentRetriever` and LlamaIndex has `HierarchicalNodeParser` with `AutoMergingRetriever`. We built it into the chunker, with no LLM.

- `Chunk` has two new fields: `id` (readable and stable, like `p7-3` for page 7, fourth chunk) and `parent_id`.
- `HierarchicalConfig(parent_max_chars, child_max_chars, child_overlap_chars)`. Parents come from a big Recursive split. Children come from a smaller Recursive split of each parent's text.
- A child's position is the parent's start plus its own start. So a child is inside its parent by construction, and every chunk is still an exact slice of the page.
- `Piece` has an optional `parent` (an index in the same list). `HierarchicalSplitter` builds the pieces. `chunk_page` turns them into ids.
- `leaves(chunks)` gives the chunks that are nobody's parent. These are the ones to index. For flat chunking, that is all of them.
- Proposition chunking will use the same `parent_id`: a proposition is a child of the passage it came from.
- Ids are unique inside one run on one document. For many documents we would add a document id.

Whole book (700 pages), checked for nesting, exact slices, and missing parents:

- parent 2000 chars, child 500: 1043 parents, 4235 children (4.1 per parent). Children median 364 chars, max 500.
- parent 1500 chars, child 300: 1300 parents, 7070 children (5.4 per parent). Children median 202, max 300.
- parent 1000 chars, child 250: 1968 parents, 8493 children (4.3 per parent). Children median 167, max 250.
- In all three: `None` 0, `wrong` 0, `outside_parent` 0, `missing_parent` 0.

69 tests pass. Pyright shows 0 errors.

## Fix 8: keep the raw page, remove repeated lines in a separate step

The check above showed that the layout model's header/footer switch is not reliable. So:

- `load_pdf` and `load_pdf_cached` now keep the raw text by default (`keep_header_footer=True`). The cache holds raw pages. The layout switch is still available (`False`).
- `chunking/cleaning.py` has `drop_repeated_lines(pages, edge_lines=2, min_pages=5)`. A line in the first or last two lines of a page, whose text (digits turned into `#`, and a leading `>` or `-` ignored) repeats on at least 5 pages, is page furniture. Only those lines go. Headings (`#...`) and parser markers (`<!--...`) are never dropped, because they are content even when they repeat. `chunk_pdf` runs this step after loading (`drop_page_furniture=True`).
- Why it is safer: the cache is never changed, and the rule can change in a moment, with no new parse. A page that holds one lone title stays, because that line repeats nowhere.
- Measured on the whole book: the copyright line was on 623 pages. After the step it is left on 3: page 4 (the book's own copyright notice, which is real content), and pages 636 and 682 (the footer sits in the middle of the page, where an edge-only rule does not look). No page became empty. The title, the dedication, and `appendices` are intact.
- What we learned while writing it:
  - The parser puts `> ` or `- ` before the same footer on different pages. Without ignoring that marker, the footer on page 239 had its own key and was never dropped.
  - A body line at a page edge that repeats on 5 or more pages (apart from digits) looks like furniture. That is the limit of the rule. It is why the tests use body lines that differ on every page.
  - Section headers on odd pages (like `16.5. bayes-adaptive markov decision processes 329`) mostly stay. Each section spans only a few pages, so the line does not repeat 5 times.
- 80 tests pass. Pyright shows 0 errors.

## Fix 9: Proposition chunking, built on OpenRouter

The local model did not fit on the disk (see above), and the user has no Anthropic key. So the model call goes to OpenRouter, which speaks the OpenAI format. We use plain `httpx`: no new SDK.

- `PropositionConfig(passage_max_chars=1500, model=...)`. The page is cut into passages (Recursive), and the model turns each passage into facts. One call for each passage.
- The model answers with a strict JSON schema, so there is no text to parse. The prompt says: one fact each, replace pronouns, keep numbers and names, add nothing.
- A fact is rewritten text, so `start_index` is `None`. The page and the section stay. This is the same rule as for any rewritten text.
- The key is in `.env` (ignored by git). `.env.example` shows the name. A real environment variable wins over the file.
- Tests use a fake model and a fake HTTP transport. They need no network and no key.

### The real test: 5 passages (pages 60, 200, 250, 351, 450)

- `anthropic/claude-haiku-5.5` returned **403** on all 5 calls: the account has no credits. Nothing was charged.
- `meta/muse-ember-1.1:free` worked on all 5: 30, 13, 17, 11, and 19 facts.
- The facts name their subject ("in Exercise 8.3 ...") and keep numbers (100 x 5 = 500). They make sense alone.
- Flaws: some facts hold formula fragments, and a few are worded oddly. We did not measure retrieval quality.
- **Speed: 19 to 46 s for each passage, 37 s on average.** The book has about 4,000 passages, so a full run takes many hours. Fast enough for one chapter, not for the book.
- Open choices: add about $5 of credit (Haiku would take minutes), try a faster free model such as Gemma, or run it on chosen chapters only.

We also put `corpus/dm.pdf` in the repo. The book is CC BY-NC-ND: sharing it unchanged, with credit, for non-commercial use is allowed.

## Proposition chunking: what we know so far

- Source: the Dense X Retrieval paper (arXiv 2312.06648). An LLM rewrites a passage into small, self-contained facts. The paper reports that retrieving by proposition beats retrieving by passage or sentence for the same word budget.
- We chose the local model from the paper. We checked the Hugging Face API: `chentong00/propositionizer-wiki-flan-t5-large` exists, license Apache 2.0, one file of 3.13 GB, T5 (flan-t5-large). There are also quantized GGUF copies by other people (not checked).
- Open points: the name says "wiki". It was trained on Wikipedia, and our book is a math textbook with equations, so quality is untested. Speed on CPU is untested.

### What happened when we tried (not built)

- The model card gives the exact input: `Title: {title}. Section: {section}. Content: {content}`. The output is a JSON list of strings.
- First attempt failed: the tokenizer needs the `sentencepiece` package. We installed it.
- Second attempt failed: **the disk is full.** The machine has one drive (C:) with 0.50 GB free. The model file is 3.13 GB. The download stopped with "Not enough free disk space".
- Smaller copies exist, but none is easy to run here: GGUF files (644 MB for Q6_K and 834 MB for Q8_0) need `llama.cpp` with T5 support and a compiler on Windows. The ONNX copies are 1 to 2 GB per part. Even if we deleted every cache that we created (pip cache 1.47 GB, Hugging Face cache about 0.65 GB), free space would be about 2.6 GB, which is still below 3.13 GB. We did not delete anything of yours, and we did not push the disk to zero.
- Because we never saw one real output on the book, **Proposition is not built.** Code written without a real run would be a guess about quality on equation-heavy text, and about speed on CPU.

What is ready for when space is available:
- The data model needs no change. A proposition is a child chunk of its passage: `parent_id` is the passage, `start_index` is `None` (the text is new), and `page_number` and `section` come from the passage. `HierarchicalSplitter` and `Piece.parent` already carry this.
- The passages would come from a Recursive split of about 600 to 900 characters (the paper uses passages of up to about 256 words).
- Choices when the user is back:
  1. Free about 5 GB on C:, or point `HF_HOME` at another drive, and run the local Propositionizer as planned.
  2. Use the Claude API (Haiku) instead. It needs an API key, and it costs money for every passage, so estimate the cost first.
  3. Use a local LLM through Ollama (the model is stored by Ollama, so the disk problem comes back).
- Whatever we choose, test five real passages first: faithful facts, each one self-contained, valid JSON, and the time for one passage.

### Check after Fix 5: the whole book again

Same book (700 pages), all 7 methods, `Page.text` exactly as the parser gave it (no cleaning). `wrong` counts chunks whose `start_index` does not point at the chunk text. Load time this time: 311 seconds (443 before; we did not find out why it varies).

- Fixed (1000 chars): 1789 chunks. `None` 0, `wrong` 0. Chars min/median/max 9 / 999 / 1000.
- Fixed-Overlap (1000 chars, overlap 100): 1862 chunks. `None` 0, `wrong` 0. Chars 10 / 999 / 1000.
- Token-Based (256 tokens, overlap 32): 2569 chunks. `None` 0, `wrong` 0. Chars 9 / 585 / 1409.
- Sentence (1000 chars): 1895 chunks. `None` 0, `wrong` 0. Chars 4 / 868 / 3543.
- Paragraph (1000 chars): 2007 chunks. `None` 0, `wrong` 0. Chars 9 / 809 / 1999.
- Recursive (1000 chars, overlap 100): 2087 chunks. `None` 0, `wrong` 0. Chars 9 / 801 / 999.
- Semantic (512 tokens, threshold 0.5): 2660 chunks. `None` 0, `wrong` 0. Chars 13 / 464 / 2568.

What the numbers say:
- Paragraph is exact without removing any blank lines. This was the point of Fix 5, item 2.
- Sentence and Paragraph go over their limit (3543 and 1999 characters) when one sentence or paragraph is longer than the limit. They never cut inside one. This is by design.
- Semantic makes smaller chunks than Recursive (median 464 against 801). This matches what the search said about semantic chunking.
- Chunking takes seconds. Loading takes minutes.

## What is still open

- **Proposition speed.** About 37 s for each passage on a free model. A whole-book run needs credit (Haiku) or a faster model.
- **Retrieval quality.** We never measured Semantic or Proposition on real questions. We only checked that the chunks are exact and the facts read well.
- **Mid-page footers** on pages 636 and 682 stay, because the cleaner only looks at the page edges.
- **Equations** lose some symbols (`pymupdf4llm` writes them as "picture text").
- Closed since the first version: the page cache, header and footer cleaning, Semantic, hierarchy, and Proposition.

## Fix 10: the code moved into a package

The six modules now live in the `chunking/` package, and the tests live in `tests/`. `chunking.py` became `chunking/splitters.py`. The old names in the text above (`chunking.py`, `loaders.py`, ...) were updated to the new paths.

One trap: the tests found the book with `Path(__file__).parent`. After the move, that points at `tests/`, so the real-book tests would have been skipped with no error. We changed it to `.parent.parent` and checked that 0 tests are skipped.

## Fix 11: structure chunking (cut at headings)

`pymupdf4llm` writes the book headings as `#` lines (chapter `##`, section `####`, subsection `#####`). `StructureConfig(max_chars)` cuts the page before each heading.

- A heading with no text under it joins the next section. This is one rule, not a special case: a cut is made only when the text since the last cut has a body line.
- A section longer than `max_chars` is cut again with Recursive, and its parts keep their exact position. A page with no headings is one piece (or Recursive pieces when long). An empty page gives no piece, like the other methods (the first run crashed on one: an empty `Chunk` is not allowed).
- Whole book, exact: `None = 0`, `wrong = 0`. Max 1000: 2,034 chunks, median 737 chars, 89 chunks under 100 chars. Max 2000: 1,213 chunks, median 1,098, 36 under 100.
- A chunk's `section` is still the page-level section from the PDF outline. The heading inside the text can be deeper. We did not change that.

## Check: tables and equations

We compared the extracted text with the rendered page.

- **Data tables are good.** 32 pages have real pipe tables with 3 or more columns. Page 47 holds the table X, Y, Z, P(X,Y,Z): the numbers are correct.
- **Numbered equations look like tables.** Page 41 turns equations (2.1) to (2.4) into a two-column table. The words are kept, but spaces around the italic symbols are lost ("if and only ifB").
- **Fractions and matrices are broken.** The page 179 formula `beta(s) = [1/(1+1), 1/(1+1)] = [1/2, 1/2]` came out as `beta ( s ) = <U+FFFD> 1+1 , 1+1 <U+FFFD> <U+FFFD> 2 , 1 2 <U+FFFD>`. The tool puts these formulas in "picture text" blocks.
- **How much:** 439 of 700 pages have picture-text blocks. They hold 13.8% of the text (183,798 of 1,334,774 characters). 1,458 broken characters (U+FFFD) sit on 162 pages.
- **We did not fix this.** It is a limit of the PDF text layer, not of the chunker. A fix needs a formula-reading model (such as marker or nougat), which is heavy and does not fit on this disk. We keep the text as it is, because dropping it would lose detail. Search for words will work. Search for a formula will not.
