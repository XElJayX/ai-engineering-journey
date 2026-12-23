# 19/66 Cross-Encoder Reranker

> Add a second stage that reads each (question, chunk) pair together and reorders the retriever's top N. On my SEC golden set it lifted recall@5 from 0.57 to 0.67. Giving it more candidates did nothing, though: at N = 100 the evidence was in the pool for 29 of 30 questions, but only 20 reached the top 5. The bottleneck moved from the retriever to the reranker.

**Done:** 2026-12-20 · Quiz 2/2 · Route row 22 of 109 (Project 1, third build-up lesson)
**Lesson:** [phases/19-capstone-projects/66-reranker-cross-encoder](../phases/19-capstone-projects/66-reranker-cross-encoder/)
**My code (in the project repo `~/sec-filings-rag`):**
- `src/secrag/rerank.py`: `rerank(query, candidates, texts, score_pairs, top_k)` and `two_stage(...)`.
- Given: `CrossEncoderScorer` (wraps `cross-encoder/ms-marco-MiniLM-L-6-v2`), `tests/test_rerank.py` (13 checks), `eval/rerank_experiment.py`.
- Decision record: D-008 in `DECISIONS.md` (I drafted it; it was rewritten with me, see "Mistakes to avoid").

**Run it:** in `~/sec-filings-rag`, `venv/bin/python -m pytest -q` (109 tests), then `py eval/rerank_experiment.py` (~2 min).

**Earlier version:** reranking in 11/07 Advanced RAG ([sheet](11-07-advanced-rag.md)), where the same MiniLM model took hybrid from 32/48 to **44/48**.

---

## Remember these 3 things

1. **The reranker only reorders what it's given.**
   - Reranked recall@K ≤ retriever recall@N.
   - With N = 10 the ceiling was 0.73. With N = 100 it was 0.97.
   - Raise the ceiling with a bigger N, or with better candidates (chunking, retrieval). Reweighting the retrievers only reshuffles the same lists.
2. **Check the gap between ceiling and result.** It tells you which stage is the bottleneck.
   - Ceiling ≫ result: the reranker is failing. That's what I found: 0.97 vs 0.67, flat from N = 10 to 100.
   - Ceiling ≈ result: the retriever is failing.
   - Here the likely cause is **domain**: MS MARCO is web search queries over prose, and my misses are pipe-delimited table rows. Narrative and numeric improved; tables didn't (0.50 → 0.50).
3. **A cross-encoder costs one forward pass per pair, so pick N from the curve plus a latency budget.**
   - The input is `[CLS] question [SEP] chunk [SEP]`, cut from the end at 512 tokens (~2,000 characters). **The question goes first** so only the chunk ever gets cut.
   - Huge chunks are read only from their start.
   - Rule: N ≥ 3K. I chose N = 20, K = 5: 49 ms per query, ceiling 0.83.

## In plain English

The retriever is a **recruiter**: fast, skims thousands of CVs, sends a shortlist of N. The reranker is the **hiring manager**: reads each shortlisted CV *with the job description in hand*, slowly, and picks the best K.

A brilliant hiring manager can't hire someone who isn't on the shortlist (the ceiling). Mine had nearly everyone on the shortlist and still picked wrong for tables. It had spent its career hiring for web jobs and couldn't read a spreadsheet CV.

---

## Worked example

**The ceiling, by hand.** Hybrid 1:1 on recursive 500 has the evidence in its top 10 for 22 of 30 questions (0.73). Rerank the top 10:
- best case: all 22 move into the top 5, so r@5 = 22/30 = **0.73**;
- the other 8 can't be fixed by any reranker, because their evidence chunk isn't among the 10.

**Rerank by hand** (fake scorer = shared words). Question: "net revenue grew billion". Stage 1 order: [0, 3, 1, 2].

| Chunk | Text | Stage-1 rank | Score |
|---|---|---|---|
| 2 | net revenue grew to 12 billion dollars | 4 | **4** (net, revenue, grew, billion) |
| 1 | revenue was 10 billion dollars | 3 | 2 |
| 0 | the board met in March | 1 | 0 |
| 3 | employees number 160000 | 2 | 0 |

With top_k = 2 the result is `[Reranked(2, 4.0, first_rank=4), Reranked(1, 2.0, first_rank=3)]`. Chunks 0 and 3 tie at 0, and stage 1's order breaks the tie (0 before 3).

**My experiment (2026-12-20).** Hybrid 1:1 → MiniLM, recursive 500, 30 questions, per filing, CPU.

| N | Ceiling | r@1 | r@5 | Within 2.5k | vs N=0 | ms/q |
|---|---|---|---|---|---|---|
| 0 (no rerank) | 0.73 (r@10) | 0.30 | 0.57 | 0.60 | - | 0 |
| 10 | 0.73 | 0.33 | 0.67 | 0.70 | +3 / −0 | 26 |
| **20** | 0.83 | 0.33 | **0.67** | 0.70 | +4 / −1 | **49** |
| 50 | 0.87 | 0.33 | 0.67 | 0.70 | +4 / −1 | 129 |
| 100 | 0.97 | 0.33 | 0.67 | 0.70 | +4 / −1 | 238 |

My predictions:
- ceiling 0.85 (real 0.87);
- r@5 0.75 (real 0.67, too optimistic);
- flattens with N (right);
- fixed beats recursive by 2 (real: by 1).

**Sign test for +4 / −1:** 5 questions where the two disagree; P(4 or more of 5) = (5 + 1)/32 = 0.1875, so the two-sided p is **0.375**. Not yet significant.

**Chunkers under the reranker (N = 20)** (D-004 kept recursive 500):

| Chunker | Avg chars | r@5 | Within 2.5k | ms/q | Stage-1 r@5 table |
|---|---|---|---|---|---|
| fixed 500/100 | 500 | 0.67 | 0.67 | 50 | 0.50 |
| **recursive 500** | 395 | 0.67 | **0.70** | **49** | 0.50 |
| semantic 0.6 | 587 (p90 1,452) | 0.67 | 0.57 | 138 | **0.80** |

- **Semantic glues whole tables into one chunk.** The header stays with the rows, which gives the best table retrieval, but those chunks use up the prompt budget and triple the reranker's time.
- **The lesson from it:** keep table rows with their header. Fix tables directly, not with an expensive chunker.

**BM25 still needed?** Reranking dense top-50 alone gave r@5 0.63 vs hybrid's 0.67. One question apart, and BM25 costs milliseconds, so it stays.

---

## Formulas / cheat sheet

| Thing | Formula / meaning |
|---|---|
| bi-encoder | `score = cos(E(q), E(d))`, d embedded once at index time. Fast, blind to the query when embedding d |
| cross-encoder | `score = head(Transformer([CLS] q [SEP] d [SEP]))`, one pass per pair. Accurate, slow |
| ceiling | reranked recall@K ≤ stage-1 recall@N |
| cost | N forward passes per query (batched); here ~2.4 ms per pair on CPU |
| pooling head | transformer gives one vector per token -> mean over non-pad tokens (lesson's toy model) or the [CLS] vector (real MiniLM) -> Linear(d -> 1) = score. Padding is excluded or every score drifts together |
| N rule | N ≥ 3K; at N = K it can only shuffle, not choose |
| truncation | pair cut from the end at 512 tokens: question first, so only the chunk loses tokens |
| rank-1 score | below a corpus threshold → probably out-of-domain → tell the LLM "not confident" |

---

## My code

**`rerank`:**
- Checks `top_k <= 0 or not candidates` first, so the model is never called for nothing.
- Rejects duplicate IDs with `len(set(...)) != len(...)`.
- Builds `pairs = [(query, texts[i]) for i in candidates]`, with the query first.
- One `score_pairs(pairs)` call.
- `enumerate(zip(candidates, scores), start=1)` gives `first_rank`.
- Sorts by `(-score, first_rank)`, then takes `[:top_k]`.

**`two_stage`:** raises `ValueError` if `top_n < top_k`, then `rerank(query, retrieve(query, top_n), ...)`.

**Fixes still to make:**
- Typo in the error message: "Dupicate".
- From earlier: restore the `rrf` docstring; rename `contributed_length` → `contributed_end`.

---

## Where this shows up in AI engineering

- **Project 1:** D-008 sets the pipeline as hybrid top 20 → MiniLM → top 5 → LLM. Revisit with a finance-tuned reranker, alongside `bge-reranker-base` as a control.
- **Interviews:** "Did the reranker help?" Not "yes, +10 points", but: "+4 / −1, p = 0.38. More interesting, the ceiling at N = 100 was 0.97 but r@5 stayed at 0.67, so the reranker, not retrieval, is now the bottleneck, probably domain mismatch on tables."
- **Production:** Cohere Rerank, Voyage rerankers and `bge-reranker` are drop-in second stages; the ceiling-vs-result check tells you whether paying for a bigger one can help.

## Mistakes to avoid

- **Thinking a reranker can find what the retriever missed.** I first guessed 25/30 with N = 10; the cap was 22/30.
- **Raising N for a model that isn't using the extra candidates.** r@5 was flat from 10 to 100 while latency went 26 → 238 ms.
- **Setting N to fit today's weak model.** N = 10 would cap any better reranker at 0.73.
- **Breaking a tie on noise.** I picked recursive because of ms/q (133 vs 129): that's 3%, and it was 149 vs 149 in another run. Use real tie-breakers: no overlap, clean boundaries, incumbent.
- **Decision records with adjectives.** My D-008 draft said "slightly improved" and "revisit if a financial reranker gave better results". Use counts and p-values, the observation before the explanation, and testable revisit conditions with thresholds.

## Self-test

1. Hybrid's recall@10 is 0.73. You rerank the top 10. What is the best possible recall@5?
   <details><summary>Answer</summary>0.73. The reranker only reorders those 10; questions with no evidence in them can't be fixed.</details>
2. At N = 100 the ceiling was 0.97 but reranked r@5 was 0.67. Which stage is the bottleneck, and what's the likely cause?
   <details><summary>Answer</summary>The reranker. MS MARCO was trained on web queries over prose; the misses are table rows. Narrative and numeric improved, tables stayed at 0.50.</details>
3. How would you test that domain mismatch is the cause?
   <details><summary>Answer</summary>Same candidates, swap only the reranker: a finance-tuned one plus a stronger general one (bge-reranker-base) as a control. If only the finance model fixes tables, it's domain; if both do, it's capacity. Also check where the reranker placed the missed evidence (rank 6–8 vs 40+).</details>
4. Why does the question go first in `[CLS] q [SEP] d [SEP]`?
   <details><summary>Answer</summary>Truncation cuts from the end, so only the chunk loses tokens; the question is always read whole. The model is also trained in that order, so it isn't symmetric.</details>
5. Why N = 20 rather than 10 if r@5 was the same?
   <details><summary>Answer</summary>Ceiling 0.83 vs 0.73 for a future better reranker, N ≥ 3K with K = 5, and 49 ms is small next to a 1–2 s LLM call.</details>
6. Semantic chunking had the best stage-1 table recall (0.80). Why wasn't it chosen?
   <details><summary>Answer</summary>It keeps whole tables together (p90 1,452 chars), which helps retrieval but uses up the 2,500-char budget (0.57 vs 0.70) and triples reranker time. Take the lesson instead: keep table rows with their header.</details>
7. How does a cross-encoder turn a whole (question, chunk) sequence into one score?
   <details><summary>Answer</summary>After the transformer, each token has a vector that has attended to both parts. Pool them into one vector (mean over non-pad tokens in the lesson's toy model, or the [CLS] vector in MiniLM), then a linear head maps it to one number.</details>
8. What does logging the rank-1 reranker score catch?
   <details><summary>Answer</summary>Out-of-domain queries: a low top score means nothing in the pool answers the question, so the LLM should say it isn't confident.</details>
