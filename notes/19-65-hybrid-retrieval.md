# 19/65 Hybrid Retrieval with BM25 and Dense Embeddings

> Run a keyword retriever (BM25) and an embedding retriever (dense) over the same chunks and fuse their ranked lists with Reciprocal Rank Fusion. On my SEC golden set, hybrid beat dense for the first time (recall@5 0.50 → 0.57, table questions 0.30 → 0.50). I also learned that 30 questions can't prove a 2-question win.

**Done:** 2026-12-19 · Quiz 1/1 · Route row 21 of 109 (Project 1, second build-up lesson)
**Lesson:** [phases/19-capstone-projects/65-hybrid-retrieval-bm25-dense](../phases/19-capstone-projects/65-hybrid-retrieval-bm25-dense/)
**My code (in the project repo `~/sec-filings-rag`):**
- `src/secrag/bm25.py`: `BM25.fit` (inverted index) and `BM25.search` (scores only the postings of the query's terms).
- `src/secrag/fusion.py`: `rrf(rankings, k, weights)`, weighted RRF that keeps each chunk's rank in every retriever.
- Tests and experiment (given): `tests/test_hybrid.py` (16 checks, including a brute-force formula comparison) and `eval/hybrid_experiment.py`.

**Run it:** in `~/sec-filings-rag`, `venv/bin/python -m pytest -q` (96 tests), then `python eval/hybrid_experiment.py` (~2 min).

**Earlier versions:** BM25 + RRF from scratch in 05/22 ([sheet](05-22-embedding-models.md)) and 11/07 ([sheet](11-07-advanced-rag.md)). In both, hybrid **lost** to dense.

---

## Remember these 3 things

1. **RRF rewards agreement, so fusion only helps when the two retrievers are comparably strong and miss *different* questions.**
   - A chunk at dense rank 1 that BM25 doesn't return gets 1/61 = 0.0164.
   - A chunk at dense rank 3 and BM25 rank 2 gets 1/63 + 1/62 = 0.0320, so it wins.
   - When one retriever is much weaker, its wrong-but-overlapping results outvote the right answer. That happened in 11/07: BM25 32/48 vs vector 39/48, and hybrid got 32/48.
   - On SEC filings, BM25 alone tied dense (0.50 vs 0.50) but on different questions (+4 / −4), and hybrid won (0.57).
2. **Fuse ranks, not scores.**
   - BM25 scores are unbounded and shift with the corpus, while cosine lives in [−1, 1].
   - `alpha·bm25 + (1−alpha)·cosine` needs re-tuning on every re-index.
   - RRF: `score(d) = Σ_r w_r / (k + rank_r(d))`, with k = 60. Small k means the top rank dominates; large k lets deep ranks vote.
3. **30 questions catch big effects, not 2-question wins.**
   - Hybrid vs dense was +4 / −2: 6 questions where they disagree, two-sided sign test p = **0.69**.
   - Detecting a true 10-point gap needs about **155** questions.
   - Grow the golden set to ~150 and split it into dev / locked test. Until then, keep the current or simpler option on ties.

## In plain English

BM25 is a **librarian who matches exact words**. Ask about "Vendor non-trade receivables" or "Global Ventures" and they go straight to the page with those words, but "how much cash did Apple keep" leaves them guessing among hundreds of pages that say "cash".

Dense retrieval is a **librarian who understands meaning**. Paraphrases are fine, but they blur rare names and exact row labels together.

RRF is asking both for their top 50 and **voting by rank**. A page both put fairly high beats a page only one of them put first. That's great when they're equally good and make different mistakes, and bad when one of them is mostly guessing.

---

## Worked example

**RRF by hand** (k = 60):

| Chunk | Dense rank | BM25 rank | RRF score |
|---|---|---|---|
| A (correct) | 1 | not returned | 1/61 = 0.01639 |
| B | 3 | 2 | 1/63 + 1/62 = 0.01587 + 0.01613 = **0.03200** |
| C | 2 | 40 | 1/62 + 1/100 = 0.02613 |

B wins, then C, then A, even though dense put A first. With weights dense = 3: A = 3/61 = 0.0492, B = 3/63 + 1/62 = 0.0637, so B *still* wins. Agreement is powerful.

**BM25 by hand** (k1 = 1.2, b = 0.75, a chunk of 20 tokens where avgdl = 80, term tf = 1, N = 4,800, df = 3):
- idf = ln((4800 − 3 + 0.5) / (3 + 0.5) + 1) = ln(1371.6) ≈ **7.22**
- length term = 1 − 0.75 + 0.75 × 20/80 = 0.4375
- tf part = 1 × 2.2 / (1 + 1.2 × 0.4375) = 2.2 / 1.525 = 1.443
- score ≈ 7.22 × 1.443 ≈ **10.4**. A short table row containing a rare label gets a big score, which is why "LinkedIn | 19,817 | …"-style rows can surface.

**My experiment (2026-12-19).** Recursive 500 chunks, 30 golden questions, each searched only inside its own filing, top 50 from each retriever.

| Retriever | r@1 | r@5 | r@10 | within 10k | Fixed / broke vs dense | r@5 table |
|---|---|---|---|---|---|---|
| dense | 0.27 | 0.50 | 0.70 | 0.80 | - | 0.30 |
| bm25 | 0.13 | 0.50 | 0.63 | 0.77 | +4 / −4 | 0.30 |
| **hybrid 1:1** | 0.30 | **0.57** | 0.70 | 0.80 | **+4 / −2** | **0.50** |
| hybrid dense ×2 | 0.37 | 0.57 | 0.67 | 0.80 | +4 / −2 | 0.50 |
| hybrid bm25 ×2 | 0.27 | 0.57 | 0.67 | 0.70 | +4 / −2 | 0.50 |

My predictions: BM25 0.45, hybrid 0.60, table 0.50, +4 / −2. The last two were exact.

**Two things surprised me:**
- BM25 alone also scored 0.80 on narrative, because rare names match exactly.
- Table questions only improved in the **fused** list. BM25 alone was 0.30, the same as dense.

**Still missed at r@10 (9):** 6 of them are table rows (ko-002, ko-004, ko-005, msft-002, msft-005, nvda-005).

**Chunker revisit under hybrid 1:1:**

| Chunker | r@5 | within 2.5k | within 5k | within 10k |
|---|---|---|---|---|
| fixed 500/100 | 0.67 | **0.67** | **0.77** | 0.80 |
| recursive 500 | 0.57 | 0.57 | 0.70 | 0.80 |
| recursive 1500 | **0.73** | 0.47 | 0.70 | 0.80 |

- Recursive 1500's recall@5 "win" is 7,500 characters vs 2,500. At equal budget it's the worst.
- Fixed vs recursive 500 is 3 questions, which is noise at n = 30.
- Decision **D:** keep recursive 500 and re-decide under the reranker (19/66).

**Sign test for +4 / −2.** Only the 6 questions where the two systems disagree count. Under "no difference", P(4 or more of 6) = (15 + 6 + 1) / 64 = 0.344, so the two-sided p is **0.69**.

**How many questions you'd need** (paired, disagreement rate d = 0.2, gap Δ = 0.1, 95% confidence, 80% power):
- n ≈ (1.96·√d + 0.84·√(d − Δ²))² / Δ²
- = (0.877 + 0.366)² / 0.01 ≈ **155**

---

## Formulas / cheat sheet

| Thing | Formula / meaning |
|---|---|
| BM25 | `Σ_{t ∈ unique(q), t ∈ d} idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))` |
| idf (smoothed) | `ln((N − df + 0.5)/(df + 0.5) + 1)`: never negative |
| k1 | tf saturation (1.2 here, 1.5 in the lesson): how fast repeats stop adding score |
| b | length normalization: 0 = ignore length, 1 = full; 0.75 default |
| inverted index | `postings[term] = [(doc, tf), ...]`; df = `len(postings[term])`; a query touches only those docs |
| RRF | `score(d) = Σ_r w_r / (k + rank_r(d))`, rank starts at 1, k = 60 |
| field weighting | repeat a field's tokens w times at index time → tf × w, still one BM25 sum. Side effect: dl grows, so b partly undoes it (BM25F normalizes per field) |
| sign test | discordant pairs only; Binomial(n_disc, 0.5) |

---

## My code

**`BM25.fit`:**
- `tokenize` each text, `dl.append(len(tokens))`, then `Counter(tokens)` and `postings.setdefault(term, []).append((i, tf))`.
- Postings come out in ascending index order because the texts go in order.
- avgdl falls back to 1.0 when the corpus is empty or every text is empty.

**`BM25.search`:**
- `set(tokenize(query))` makes a repeated query word count once.
- Walks `self.postings.get(term, ())`, so an unknown word adds nothing and doesn't crash.
- Accumulates in a dict, keeps scores > 0, sorts by `(-score, index)`, then takes `[:n]`.

**`rrf`:**
- Validates k > 0 and that every weight name is a retriever (a typo would otherwise be silently ignored).
- `ranks.setdefault(doc, {})[name] = rank` keeps the provenance, even with weight 0.
- Sorts by `(-score, doc_id)`.

**Fixes still to make:**
- `search`: delete the leftover `sorted(scores.items(), ...)` line. Its result is thrown away.
- `rrf`: put back a short docstring (the formula and the return shape).

---

## Where this shows up in AI engineering

- **Project 1:** D-007 sets hybrid 1:1 with k = 60 as the retriever. The per-retriever ranks will go to the reranker (19/66) and into debugging traces ("this chunk came only from BM25").
- **Interviews:** "Why hybrid?" Not "it's always better", but "BM25 tied dense on my data and missed different questions; fusion fixed 4, broke 2, and helped tables most; not yet significant at n = 30."
- **Vector DBs:** Weaviate's and Vespa's hybrid modes and Elasticsearch's RRF retriever do exactly this fusion. Knowing the arithmetic tells you when to change the weights or turn it off.

## Mistakes to avoid

- **Assuming hybrid always wins.** Check that BM25 alone is in the same range as dense, and count fixed vs broke questions, not just the average.
- **Adding raw BM25 and cosine scores.** Different scales; fuse ranks.
- **Comparing chunkers at equal k.** Bigger chunks get more characters. Compare within an equal character budget.
- **Calling a 2-question gain on 30 questions a result.** Run the sign test or paired bootstrap first.
- **Guessing BM25's strength by question kind.** It's about shared *rare* tokens: "Global Ventures" (narrative) is easy for BM25; "fiscal 2026 revenue increase" is hard.

## Self-test

1. Dense puts the right chunk at rank 1, and BM25 doesn't return it. Another chunk is at dense rank 3 and BM25 rank 2. Which wins under RRF with k = 60, and by how much?
   <details><summary>Answer</summary>The other chunk: 1/63 + 1/62 = 0.0320 vs 1/61 = 0.0164, almost double. RRF rewards agreement over a single list's confidence.</details>
2. Why did hybrid lose to vector in 11/07 but win on the SEC set?
   <details><summary>Answer</summary>In 11/07, BM25 was clearly weaker (32 vs 39 of 48), so its wrong results outvoted vector. On SEC, BM25 tied dense (0.50 vs 0.50) and missed different questions (+4 / −4): complementary failures are what fusion needs.</details>
3. Why fuse ranks instead of `alpha·bm25 + (1−alpha)·cosine`?
   <details><summary>Answer</summary>BM25 scores are unbounded and depend on the corpus (N, df, avgdl), while cosine is bounded. alpha would need re-tuning on every re-index. Ranks are comparable by construction.</details>
4. Hybrid fixed 4 and broke 2 questions compared with dense. Is hybrid better?
   <details><summary>Answer</summary>Not shown yet. 6 discordant questions, two-sided sign test p = 0.69. Kept because it never did worse and helps tables, logged as unproven until about 150 questions.</details>
5. Recursive 1500 + hybrid had recall@5 0.73 vs recursive 500's 0.57. Why didn't I switch?
   <details><summary>Answer</summary>5 × 1500 = 7,500 characters vs 2,500. Within an equal 2,500-character budget, recursive 1500 scored 0.47, the worst. It ties at 10,000.</details>
6. What does field weighting by token repetition avoid, and what does it break slightly?
   <details><summary>Answer</summary>It avoids a separate per-field score-combination step: still one BM25 sum. But the repeated tokens make dl longer, so length normalization partly cancels the boost. BM25F normalizes each field separately.</details>
7. How many golden questions do you need to detect a true 10-point gap when systems disagree on 20% of questions?
   <details><summary>Answer</summary>About 155: (1.96·√0.2 + 0.84·√0.19)² / 0.1².</details>
