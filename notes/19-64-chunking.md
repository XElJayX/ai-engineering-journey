# 19/64 Chunking Strategies, Compared

> Chunking decides what the retriever can find and what the prompt can hold. I wrote five chunkers that keep exact character offsets, then compared them on 30 golden questions over five real 10-Ks. Recall@k alone crowned the worst chunker (structural, 1.00). Measuring recall **within a character budget** exposed it (0.13).

**Done:** 2026-12-17 · Quiz 1/1 · Route row 20 of 109 (Project 1, first build-up lesson)
**Lesson:** [phases/19-capstone-projects/64-chunking-strategies-advanced](../phases/19-capstone-projects/64-chunking-strategies-advanced/)
**My code:**
- [`labs/19-64-chunking/my_chunkers.py`](../labs/19-64-chunking/my_chunkers.py), 23/23 checks: `fixed_window`, `split_sentences`, `pack`, `sentence_chunks`, `recursive_split`, `structural_chunks`, `semantic_chunks`, `overlaps`, `recall_at_k`.
- In the project repo `~/sec-filings-rag` (Project 1):
  - `src/secrag/chunking.py`: the same chunkers, plus `TENK_HEADING`.
  - `src/secrag/golden.py`: `locate_alts`, `evidence_hit`.
  - `src/secrag/retrieval_eval.py`: `hit_at_k`, `hit_within_budget`, `summarize`.
  - `eval/golden.jsonl`: 30 questions.

**Run it:**
- `python3 labs/19-64-chunking/check_chunkers.py`
- In `~/sec-filings-rag`: `venv/bin/python -m pytest -q` (80 tests), then `python eval/chunk_experiment.py` (~1.5 min, BGE-small).

---

## Remember these 3 things

1. **Every chunk keeps exact offsets.** A chunk is `(start, end, text, strategy)` with `text == doc[start:end]`, and the text is never rebuilt (no `" ".join(sentences)`).
   - Later, citation verification checks a quoted span against `doc[start:end]`, and the golden set's hit test is offset overlap.
   - Rebuilt text shifts the offsets silently.
2. **Recall@k rewards giant chunks, so also measure recall within a character budget.**
   - With one chunk per 10-K Item (~24 per filing, ~16K characters each), the top 5 cover about 20% of the filing, so recall@5 = **1.00**.
   - The embedder only sees the first 512 tokens (~2,000 characters) of each chunk, and a prompt can't hold 80K characters either.
   - Within the first 2,500 characters of ranked context it scored **0.13**, the worst of the five.
   - Report retrieval quality together with how many characters you had to read to get it.
3. **On 30 questions, differences under about 3 questions are noise.**
   - One question = 0.033, and the 95% Wilson interval for 16/30 is about [0.36, 0.70].
   - The four small-chunk strategies all landed inside it.
   - I broke the tie on the metric the real system uses (recall within 10,000 characters, recursive 500 = **0.80**) and on boundary quality: recursive cuts at paragraph and line breaks first, while fixed windows cut table rows mid-number.

## In plain English

A filing is far too long to show the model, so you cut it into pieces (chunks), embed each piece, and at question time fetch the pieces nearest the question. The cutting rule matters:
- **too small**, and a table row loses its column headers, or an answer gets split across two pieces;
- **too big**, and the embedding only reflects the first ~2,000 characters, and you can't fit many pieces in the prompt.

Analogy: **indexing a textbook for an open-book exam**.
- Structural chunking is a table of contents. "Chapter 7" is definitely where the answer lives, but you're allowed to bring only 2 pages into the exam.
- Fixed windows are tearing the book into equal 2-page strips, sometimes mid-sentence.
- Recursive split is cutting at section breaks, then paragraph breaks, and only then mid-sentence, so each strip is a clean, self-contained bit.

The way you grade the index must match the exam: "was the right chapter in my top 5?" is the wrong test when you can only carry 2 pages.

---

## Worked example

**Setup (2026-12-17):**
- Data: 5 pinned 10-Ks (AAPL, KO, MSFT, NVDA, TSLA) and 30 golden questions, 6 per filing.
- Question kinds: 10 numeric, 10 table, 5 narrative, 5 multi-hop.
- Retrieval: BGE-small with its query prefix, cosine similarity, each question searched only inside its own filing.
- Hit test: the chunk overlaps the quote or one of its alt quotes.

| Strategy | Chunks | Avg chars | r@1 | r@5 | r@10 | within 2.5k | within 10k | r@5 table | r@5 multi-hop |
|---|---|---|---|---|---|---|---|---|---|
| fixed 500/100 | 4785 | 500 | 0.30 | 0.53 | 0.63 | 0.53 | 0.70 | 0.30 | 0.40 |
| sentence 500 | 4683 | 407 | 0.23 | 0.50 | 0.63 | 0.53 | 0.67 | 0.20 | 0.20 |
| **recursive 500** | 4824 | 395 | 0.27 | 0.50 | **0.70** | 0.50 | **0.80** | 0.30 | 0.40 |
| recursive 1500 | 1562 | 1223 | 0.27 | 0.53 | 0.63 | 0.40 | 0.60 | 0.50 | 0.20 |
| structural (Items) | 119 | 16078 | 0.53 | 1.00 | 1.00 | **0.13** | 0.40 | 1.00 | 1.00 |

**My predictions vs reality:**

| Number | My prediction | Actual |
|---|---|---|
| fixed, recall@5 | 0.67 | 0.53 |
| recursive 500, recall@5 | 0.50 | 0.50 |
| structural, recall@5 | 0.40 | 1.00 |
| structural, within 2.5k | 0.20 | 0.13 |
| fixed, within 2.5k | 0.60 | 0.53 |

I predicted the "looks better than it is" effect correctly, but guessed structural's recall@5 in the wrong direction.

**Redo the budget walk by hand.** The budget is 2,500 characters.
- **Fixed:** 5 windows × 500 characters = 2,500, so recall within 2,500 characters is exactly recall@5 (0.53 = 0.53).
- **Structural:** the top chunk is ~16,000 characters, so it gets cut to its first 2,500 characters. The walk stops there and the other 4 chunks are never read. A quote 9,000 characters into Item 7 counts as a recall@5 hit but a budget miss.
- **Mixed sizes:** say the chunks are 400, 400, 3,000 characters. That's 400 → 2,100 left, 400 → 1,700 left, then the third chunk is cut to `[start, start + 1700)`.

**Wilson 95% interval for 16/30 (p = 0.533, n = 30, z = 1.96):**
- z²/n = 3.84 / 30 = 0.128
- centre = (0.533 + 0.064) / 1.128 = 0.529
- margin = 1.96 × √(0.533 × 0.467 / 30 + 3.84 / 3600) / 1.128 = 1.96 × 0.0968 / 1.128 = 0.168
- interval ≈ **[0.36, 0.70]**. 0.50 vs 0.53 is one question.

**Heading counts:**
- I predicted 36 `Item N.` lines per filing for the case-sensitive pattern. The real counts were 46 / 45 for AAPL / NVDA and **23** for KO, MSFT and TSLA.
- Every Item appears twice: once as a table-of-contents row (`Item 7. | MD&A | 35`) and once as a body heading.
- KO, MSFT and TSLA write `ITEM` in capitals in the body, so the case-sensitive pattern matched only their table of contents and left the whole body (~600K characters for KO) as one chunk.
- `TENK_HEADING` finds exactly 23 headings in every filing.

---

## Formulas / cheat sheet

| Thing | Definition |
|---|---|
| overlap of half-open spans `[a, b)` and `[c, d)` | `a < d and c < b`; touching (`b == c`) is not overlap |
| `hit_at_k` | 1 if any of the top-k ranked chunks overlaps any evidence span (quote or alt quote) |
| `hit_within_budget(B)` | walk the ranking, best first, with `left = B`; each chunk contributes `[start, min(end, start + left))`, then `left -= contributed`; stop at `left <= 0`; 1 if any contributed span overlaps evidence |
| recall@k / recall within budget | mean of the per-question hits over the golden set |
| Wilson centre | `(p + z²/2n) / (1 + z²/n)` |
| Wilson margin | `z √(p(1−p)/n + z²/4n²) / (1 + z²/n)`, with z = 1.96 for 95% |
| fixed-window stride | `size − overlap` (500 − 100 = 400) |
| BGE-small input limit | 512 tokens ≈ 2,000 characters; anything after that is silently dropped |

**Chunkers, one line each:**
- **fixed:** equal windows. The dumb baseline, and it cuts mid-word and mid-row.
- **sentence:** split at sentence ends, then greedily pack to the target size.
- **recursive:** split at `\n\n`, then `\n`, then `. `, then ` `, recursing only on pieces still too big, then pack.
- **structural:** one chunk per heading (10-K Items).
- **semantic:** start a new chunk when a sentence's embedding drifts from the running centroid.

---

## My code

**`fixed_window`:**
- Validates `size > 0 and 0 <= overlap < size`.
- Steps through `range(0, len(doc), stride)`.
- Breaks once a window reaches the end, so no tiny window ends up nested inside the last one.

**`split_sentences` + `pack`:**
- `split_sentences` takes the text between `SENTENCE_END` matches and trims it.
- `pack` measures size from the first span's start to the last span's end, gaps included.
- A span that's too long on its own becomes its own chunk; `pack` never splits it.

**`recursive_split._pieces`:**
- Trims, returns the piece if it fits or no separators are left, otherwise cuts at each occurrence of the strongest separator.
- For `". "` it keeps the `.` on the left (`next_sep + 1`).

**`structural_chunks`:**
- Boundaries are `[0] + heading starts + [len(doc)]`.
- A chunk that is only a heading line (`re.fullmatch`) is held in `pending_start` and merged into the next chunk.

**`TENK_HEADING = r"(?i)^Item \d+[A-C]?\.[^|\n]*$"`:**
- `(?i)` turns on ignore-case *inside* the string, because `structural_chunks` only takes a pattern string and adds `re.MULTILINE` itself.
- `[^|\n]*` rejects table-of-contents rows (which have cells) and can't run past the end of the line.
- Tested: lowercase match, `ITEM 7A.` match, table-of-contents rows rejected, and a doc with a table of contents plus 2 body headings gives exactly 3 chunks.

**`retrieval_eval.py`:**
- `hit_at_k` returns early with `k <= 0 → 0`.
- `hit_within_budget` cuts the last chunk to fit.
- `summarize` averages every metric key except `kind` and gives recall@5 per kind.

**Fixes still to make:**
- `hit_within_budget`: rename `contributed_length` to `contributed_end`. It holds an end position, not a length.
- `labs/19-64-chunking/my_chunkers.py` line 9 has a stray `from pydoc import doc` (an auto-import). Delete it.
- Optional: add a "middle of a line" case (`"see Item 7. for details"`) to the `TENK_HEADING` test.

---

## Where this shows up in AI engineering

- **Project 1 (`sec-filings-rag`):** D-004 picks recursive 500 as the default chunker, and the Item heading becomes chunk metadata for citations ("Item 7, MD&A"). The decision gets re-run with BM25 hybrid search in 19/65.
- **Interviews:** "How did you choose your chunk size?" The answer is a table and a tie-break rule, not "512 is standard".
- **Any retrieval eval:** check that the metric matches the consumer. A reranker, or an LLM with a context budget, consumes characters and tokens, not "k".
- **Re-indexing:** semantic chunk boundaries depend on the embedding model, so swapping the model means rebuilding the chunks too. The other four strategies only need re-embedding.

## Mistakes to avoid

- **Judging chunkers on recall@k alone.** Structural scored 1.00 and was the worst in practice. Always add a context-budget metric or average chunk size.
- **Trusting a heading regex without counting matches per filing.** Case varies by filer, and table-of-contents rows duplicate every heading.
- **Calling a 1-question difference a win on 30 questions.** Work out the interval first.
- **Fixing a table-specific weakness with a global knob** (bigger chunks). Recursive 1500 helped tables (0.50) but hurt narrative (0.40). Fix tables directly, for example by repeating the column-header row in every table chunk.
- **Copying the filing's wording into golden questions.** It inflates BM25 later. Paraphrase.

## Self-test

1. Structural chunking scored recall@5 = 1.00. Why is that not good news?
   <details><summary>Answer</summary>~24 chunks per filing averaging 16K characters, so 5 chunks are ~20% of the filing: nearly anything "hits". The embedder only saw each chunk's first ~2,000 characters, and a prompt can't hold 80K characters. Within 2,500 characters it was 0.13.</details>
2. Why are recall@5 and recall within 2,500 characters identical for fixed 500/100?
   <details><summary>Answer</summary>Every window is exactly 500 characters, so 5 windows = 2,500 characters. The two metrics only split apart when chunk sizes vary.</details>
3. Fixed scored 0.53 and recursive 0.50 on recall@5 with 30 questions. Is fixed better?
   <details><summary>Answer</summary>No. That's one question (0.033), well inside the ~[0.36, 0.70] Wilson interval. Break the tie on the metric the system uses (within 10K: 0.70 vs 0.80) and on boundary quality, or grow the golden set.</details>
4. What two things are wrong with `^Item \d+[A-C]?\..*$` on real 10-Ks?
   <details><summary>Answer</summary>(1) It's case-sensitive, and KO, MSFT and TSLA write `ITEM` in the body, so only their table of contents matched. (2) `.*` also matches table-of-contents rows (`Item 7. | MD&A | 35`), so every heading gets cut twice. Fix: `(?i)` plus `[^|\n]*`.</details>
5. You swap BGE-small for a bigger embedding model. Which chunkers need their chunks rebuilt, not just re-embedded?
   <details><summary>Answer</summary>Only semantic. Its boundaries come from sentence embeddings, so new model → new boundaries → new offsets. The other four cut on characters and patterns.</details>
6. What would make you revisit D-004?
   <details><summary>Answer</summary>With BM25 hybrid search (19/65), another chunker beats recursive 500 by 3+ questions; or 150+ golden questions separate the intervals; or table recall@5 is still under 0.5 after hybrid search → table-aware chunking.</details>
