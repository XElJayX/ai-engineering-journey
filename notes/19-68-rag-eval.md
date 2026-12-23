# 19/68 RAG Evaluation: Precision, Recall, MRR, nDCG, Faithfulness, Answer Relevance

> Use one metric per stage, so a wrong answer points at the part to fix. What I'd been calling "recall@5" since 19/64 was really a **hit rate**, and it only checked the first fact. With real evidence recall, the reranker's +0.20 on multi-hop questions shrank to +0.03. I grew the golden set to 150 and split it 100 dev / 50 locked test. D-010: ev-rec@5 is now the headline.

**Done:** 2026-12-22 · Quiz 1/1 · Route row 24 of 109 (Project 1, fifth build-up lesson)
**Lesson:** [phases/19-capstone-projects/68-rag-eval-precision-recall](../phases/19-capstone-projects/68-rag-eval-precision-recall/)
**My code and data (in the project repo `~/sec-filings-rag`):**
- `src/secrag/retrieval_eval.py` TODOs 4–8: `gain`, `evidence_recall_at_k`, `precision_at_k`, `reciprocal_rank`, `ndcg_at_k`.
- `eval/golden.jsonl`: grown from 30 to 150 questions (LLM-drafted, 10 checked by hand), with `also_needs` for all 25 multi-hop questions. Split into dev (100) and `eval/golden_test.jsonl` (50).
- Given: the `also_needs` loader in `golden.py`, `tests/test_metrics.py` (22 checks), `eval/metrics_experiment.py`, `eval/make_split.py`.
- Decision records: D-010 and a D-009 update, written from my answers question by question.

**Run it:** in `~/sec-filings-rag`, `venv/bin/python -m pytest -q` (153 tests), then `py eval/metrics_experiment.py` (~2–3 min, dev split only).

---

## Remember these 3 things

1. **Use one metric per stage.**
   - Low recall → chunker or retriever.
   - Recall fine but MRR low → reranker.
   - Retrieval fine but low faithfulness → generator.
   - Faithful but off-topic → prompt or rewriter.
2. **A hit rate isn't recall.**
   - Hit@k asks "did *any* evidence show up?" Recall asks "what *fraction* of the evidence showed up?"
   - Mine also only checked the first fact, so it was wrong in both directions on multi-hop questions: it overstated a half-retrieved question and understated one that found only the second fact.
   - On single-fact questions they're identical.
3. **Some metrics measure your labels, not your system.**
   - P@5 can't exceed 0.34 here, because most questions have evidence in one chunk.
   - Word-overlap faithfulness judges can't tell which year a number belongs to.
   - Frozen qrels rot as the corpus changes.
   - A test set you've looked at is no longer a test set.

## In plain English

Grading a student's open-book exam answer: did they **find** the right pages (recall)? Was the right page **on top** of the pile, or buried (MRR, nDCG)? Did they **copy correctly** from the pages they found (faithfulness)? Did they **answer the question** that was asked (relevance)?

My old grade was "did the pile contain *a* right page?" A two-part question with only one part's page in the pile still got full marks.

---

## Worked example

**aapl-006:** "How fast did R&D grow, **and** what happens if Apple's AI falls behind?" It has two evidence groups: g0 is the R&D table row, g1 is the risk-factor passage.

| Top 5 contains | hit@5 (g0 only) | ev-rec@5 |
|---|---|---|
| g0 only | 1 | 0.5 ← hit overstates |
| g1 only | 0 | 0.5 ← hit understates |
| both | 1 | 1.0 |
| neither | 0 | 0.0 |

**nDCG by hand.** The chunk with gain 2 (both facts) is at rank 2, and a chunk with gain 1 is at rank 1:
- DCG = (2¹−1)/log₂2 + (2²−1)/log₂3 = 1 + 1.89 = 2.89
- IDCG = 3/1 + 1/1.585 = 3.63
- nDCG = **0.80**

**My experiment (2026-12-22).** Dev split (100), recursive 500, top 5:

| Pipeline | hit | ev-rec | P | MRR | nDCG |
|---|---|---|---|---|---|
| bm25 | 0.59 | 0.61 | 0.17 | 0.46 | 0.44 |
| dense | 0.54 | 0.55 | 0.14 | 0.41 | 0.38 |
| hybrid | 0.65 | 0.67 | 0.18 | 0.53 | 0.50 |
| **+rerank** | **0.70** | **0.69** | 0.18 | **0.57** | **0.54** |

- **Multi-hop (15), hybrid → +rerank:** hit **+0.20**, ev-rec **+0.03**.
  - tsla-006 was a *swap*: the reranker brought in the revenue row and pushed out the Autobidder passage, and hit counted it as a fix.
  - aapl-006 lost its only fact (0.5 → 0.0); hit was 0 on both sides, so it saw nothing.
  - Only **3 of 15** multi-hop questions get both facts into the top 5.
- **Diagnosis of +rerank:**
  - 26 questions have no evidence in the top 5; **17 of those are tables** (tables are 35% of dev, 65% of the misses).
  - 28 have evidence below rank 1.
  - 46 have it at rank 1.

**My predictions:**
- ev-rec ≈ hit overall ✅ (my reason was wrong; see Mistakes).
- Multi-hop ev-rec gain less than +0.20 ✅.
- P@5 < 0.5 ✅, but I blamed "vague questions"; the real cap is P-max 0.34.
- "No evidence" bucket bigger ❌ (26 vs 28).
- Tables dominate the misses ✅.

**Faithfulness trap.** The claim "R&D spending grew 10%" checked against `Research and development | $45,765 | 32% | $34,550 | 10% | …`:
- content words {research, development, spending, grew, 10};
- 3 of 5 are in the row, 0.6 ≥ 0.4, so it's marked **supported**;
- but 10% was the prior year.

---

## Formulas / cheat sheet

| Metric | Formula | Grades |
|---|---|---|
| hit@k (success@k) | 1 if any gold span in the top k | coarse; my old "recall@5" |
| recall@k (ev-rec) | groups found in top k / groups needed | chunker + retriever |
| precision@k | slots with evidence / k (divide by k, not by number returned) | prompt waste; capped by P-max |
| reciprocal rank | 1 / rank of the first relevant item; MRR = the mean | reranker |
| DCG@k | Σ (2^gain − 1) / log₂(rank + 1) | order + graded credit |
| nDCG@k | DCG / IDCG, IDCG from the best ordering of **all** chunks | ranking quality, 0–1 |
| faithfulness | supported claims / total claims (LLM judge, different family) | generator |
| answer relevance | does the answer address the question | generator / prompt |
| answerable@k | 1 only if **every** group is found (AND) | what the generator needs |

Evidence groups: OR *within* a group (quote or any alt quote), AND/fraction *across* groups.

---

## My code

**`gain`:** loops over `item.groups`, and counts a group if `any(max(chunk.start, s) < min(chunk.end, e))` (same as `s < chunk.end and chunk.start < e`).

**`evidence_recall_at_k`:** for each group, scans `order[:k]` and `break`s at the first chunk that covers it, so a group found twice counts once. Divides by `len(item.groups)`.

**`precision_at_k`:** counts slots with `gain > 0` and divides by `k`.

**`reciprocal_rank`:** `enumerate(order[:k], start=1)`, returning `1 / rank` at the first chunk with gain.

**`ndcg_at_k`:** DCG over `order[:k]`; IDCG from `sorted(all gains, reverse=True)[:k]`; returns 0.0 if IDCG is 0.

**Fixes still to make:**
- Pull the overlap check into a `covers(group, chunk)` helper (it's duplicated in `gain` and `evidence_recall_at_k`).
- Add a `_dcg(gains)` helper, so the 150-character IDCG line becomes `_dcg(...)`.
- From earlier lessons:
  - the "Dupicate" typo in `rerank.py`;
  - restore the `rrf` docstring;
  - rename `contributed_length` → `contributed_end`;
  - in `rewrite.py`, use `if hypothetical:` and strip again after removing quotes.

---

## Where this shows up in AI engineering

- **Project 1:**
  - D-010 makes ev-rec@5 the headline, with hit, MRR and nDCG as secondary columns and P@5 dropped.
  - Tune on dev (100); run test (50) once per decision.
  - The D-009 update says decomposition was never fairly judged on multi-hop questions (hit was blind to the second fact). Re-test: route multi-hop questions only, graded with ev-rec.
  - Table-aware chunking is the fix for the 17 table misses.
- **19/69:** build faithfulness with an LLM judge plus an exact-match number check, and print answerable@5 next to ev-rec.
- **Interviews:** "How do you evaluate RAG?" Not "Ragas", but: "One metric per stage. My recall turned out to be a hit rate that overstated multi-hop questions: the reranker's +0.20 was +0.03 in real evidence recall. Precision was capped at 0.34 by my labels, so I dropped it. 100 dev / 50 locked test, with the split made before any results were seen."
- **Production:** Ragas, TruLens and DeepEval package faithfulness, relevance and context recall. Check what their "context recall" actually computes, and re-verify qrels when the corpus changes.

## Mistakes to avoid

- **Assuming one metric bounds another.** I said ev-rec can't exceed hit. It can: hit only checks group 0.
- **Blaming the questions for low precision.** Check the ceiling (P-max) first: a metric capped at 0.34 is measuring the labels.
- **Grading a technique with a metric blind to its benefit.** Decomposition exists to fetch the second fact, and I judged it with hit@5.
- **Editing files open in VS Code while a tool changes them.** A stale VS Code tab overwrote `retrieval_eval.py`. Reload from disk, never save a stale tab, and commit often.
- **LLM-written qrels.** The LLM first copied the filing's wording, then over-corrected into "the standard American corporate levy". Aim for how a user would ask, and spot-check answers yourself.
- **Decision record:** better than D-009. The first answers were short but direct; I still needed fill-ins for numbers and the reasons for the secondary metrics.

## Self-test

1. What's the difference between hit@5 and recall@5?
   <details><summary>Answer</summary>Hit@5 = 1 if any evidence is in the top 5. Recall@5 = the fraction of needed evidence in the top 5. They're identical for single-fact questions and differ on multi-hop ones.</details>
2. Can ev-rec@5 be higher than hit@5 for a question? When?
   <details><summary>Answer</summary>Yes. My hit only checks group 0 (the stored quote). If the top 5 has only the also_needs fact, hit = 0 and ev-rec = 0.5.</details>
3. Why is P@5 a poor metric for my golden set?
   <details><summary>Answer</summary>Most questions have evidence in one chunk, so even a perfect ranking gets P-max = 0.34. It measures the labels, not the retriever. b2.5k measures wasted prompt space more directly.</details>
4. Recall is decent but MRR is low. Which stage do you check?
   <details><summary>Answer</summary>The reranker: the evidence is in the top k but not near the top.</details>
5. Why did the reranker's +0.20 multi-hop gain become +0.03?
   <details><summary>Answer</summary>It swapped facts (tsla-006: gained the revenue row, lost the Autobidder passage) and lost one outright (aapl-006). Hit only sees group 0, so it counted swaps as fixes and couldn't see losses on the second fact.</details>
6. Why does a word-overlap faithfulness judge fail on 10-Ks?
   <details><summary>Answer</summary>Rows hold several years' numbers side by side. "Grew 10%" overlaps 3/5 with a row whose 10% is the prior year, so it's marked supported. It needs an LLM judge plus an exact-match number check.</details>
7. Why do the original 30 questions always go in dev, and why do evidence-sharing pairs stay in dev?
   <details><summary>Answer</summary>We've tuned on the 30 since 19/64. If one of a pair sharing evidence were in test, tuning on its partner would leak into it.</details>
8. Name two ways a golden set goes stale.
   <details><summary>Answer</summary>Qrels rot: new filings change which passage is the right answer. And test-set reuse: after ~5 decisions you've effectively tuned on it.</details>
