# 19/67 Query Rewriting: HyDE, Multi-Query, and Decomposition

> Rewrite the question before retrieval, so the search text looks more like the passage that answers it. On my SEC golden set nothing beat plain retrieval beyond noise. The best rewrites were answer-shaped statements in 10-K wording without made-up numbers (+2 / −0, p = 0.5). Real paraphrases did nothing, HyDE's invented facts hurt, and decomposition with a 3B model hurt most. D-009: no rewriting for now (2 s per query).

**Done:** 2026-12-20 · Quiz 2/2 · Route row 23 of 109 (Project 1, fourth build-up lesson)
**Lesson:** [phases/19-capstone-projects/67-query-rewriting-hyde](../phases/19-capstone-projects/67-query-rewriting-hyde/)
**My code (in the project repo `~/sec-filings-rag`):**
- `src/secrag/rewrite.py`: `parse_list` (chatty LLM reply → items), `dedupe` (Jaccard near-copies), `searches_for` (which text goes to which retriever).
- Given: `src/secrag/llm.py` (Ollama client with an on-disk cache), the prompt functions, `tests/test_rewrite.py` (18 checks), `eval/rewrite_experiment.py`, `eval/rewrite_cache.json` (120 cached rewrites).
- Decision record: D-009, written from my answers question by question.

**Run it:** in `~/sec-filings-rag`, `venv/bin/python -m pytest -q` (127 tests), then `py eval/rewrite_experiment.py`. It takes ~1 min and needs no LLM, because every rewrite is cached.

---

## Remember these 3 things

1. **Rewriting changes *what you search with*. The reranker should still score against the *original* question.**
   - HyDE: an LLM writes a fake answer passage, and dense search uses its embedding.
   - Multi-query: N paraphrases, each searched, then fused with RRF.
   - Decomposition: sub-questions for multi-topic questions, each searched, then fused.
2. **Made-up specifics barely hurt dense search and actively mislead BM25.**
   - So HyDE's passage goes to **dense only**, and BM25 keeps the question. Rare invented tokens ("2.5", "Xbox") get high IDF and point at the wrong chunks.
   - "Factually wrong is fine" holds only while the passage stays **on topic**. "R&D rose 15%" on a gross-margin question pulled dense search off-topic.
3. **What helped was answer-shaped wording, not rewording.**
   - Real paraphrases: +0 / −0. 10-K-style statements with `$X` placeholders: +2 / −0, p = 0.5.
   - With a 3B model, decomposition over-split, lost context, and sometimes *answered* instead of splitting.
   - Fusing every rewrite (9 lists) diluted the original question to 1 vote in 9.
   - A rewrite costs one LLM call per query (~1.9 s here), more than the rest of the pipeline combined.

## In plain English

You're searching a library catalogue that was written by accountants. Asking "what made Apple's products more profitable?" finds little, because the catalogue says "Products gross margin increased … partially offset by …".

- **HyDE:** you write the catalogue entry you *expect* to find and search with that. It works if you sound like an accountant, and it backfires if you make up the wrong details.
- **Multi-query:** you ask three friends to rephrase your question. That only helps if one of them happens to talk like an accountant.
- **Decomposition:** you split a two-part question into two searches. That only helps if the question really had two parts and each part keeps its "who" and "when".

---

## Worked example

**Which text goes where** (my `searches_for`), for "What was Microsoft's inventory balance as of June 30, 2026?":

| Strategy | Searches: (name, dense text, BM25 text, is passage) |
|---|---|
| none | (q, question, question, no) |
| hyde | (q, …) + (hyde, *"As of June 30, 2026, our consolidated inventory balance was $X billion …"*, **question**, **yes**: no query prefix) |
| multi | (q, …) + (mq1, r1, r1, no) + (mq2, …) + (mq3, …) |
| decompose | (q, …) + (sub1, s1, s1, no) + … |

**Dedupe by Jaccard.** The question has 11 tokens. The rewrite "Microsoft inventories at fiscal year end" shares only "microsoft", out of 16 distinct tokens in total, so 1/16 = 0.06 < 0.8 and it's kept. "What was Microsoft's inventory balance as of June 30 2026" has the same token set (1.0), so it's dropped.

**My experiment (2026-12-20).** Recursive 500 chunks, rewrite → hybrid → top 20 → rerank against the original question → top 5. llama3.2 (3B), 30 questions.

| Strategy | Searches | Ceiling@20 | r@5 | vs none | r@5 table |
|---|---|---|---|---|---|
| **none** | 1.0 | 0.77 | **0.67** | - | 0.50 |
| hyde | 2.0 | 0.83 | 0.63 | +0 / −1 | 0.40 |
| multi-ans (10-K statements) | 4.0 | 0.87 | 0.73 | +2 / −0 | 0.70 |
| multi-q (true paraphrases) | 3.6 | 0.80 | 0.67 | +0 / −0 | 0.50 |
| decompose | 2.4 | 0.77 | 0.57 | +0 / −3 | 0.40 |
| all | 9.0 | 0.87 | 0.67 | +0 / −0 | 0.50 |

My predictions:
- HyDE best → wrong, multi-ans won.
- HyDE ceiling and r@5 both up → ceiling up, r@5 down.
- 5 wrong splits → 3 (and 3 of 5 narrative).
- "all" beats the best single → wrong, it equalled none.

**Sign test for +2 / −0.** 2 discordant questions; P(both the same way) = 2 × (1/2)² = **0.5**.

**Bug I caught.** The first "multi" prompt asked for "the wording a 10-K uses", so llama3.2 wrote statements (0% ended in "?"). It was really multi-HyDE without facts. The true multi-query row was added after I noticed.

---

## Formulas / cheat sheet

| Thing | Meaning |
|---|---|
| HyDE | embed(LLM's fake answer passage) → dense search; BM25 keeps the question |
| multi-query | N paraphrases → N hybrid searches → RRF |
| decomposition | sub-questions (each keeps company + year) → searches → RRF; atomic → unchanged |
| Jaccard | \|A ∩ B\| / \|A ∪ B\| on token sets; drop a rewrite at ≥ 0.8 vs the question or a kept rewrite |
| latency floor | one LLM call (rewrites and retrievals run in parallel) |
| rerank target | always the original question |
| cache | key = hash(model, prompt), temperature 0 → reproducible rewrites |

---

## My code

**`parse_list`:**
- `has_marker = any(MARKER.match(line) ...)`. When it's true, unmarked chatter lines are skipped and the marker is removed with `MARKER.sub`.
- Strips whitespace and one pair of quotes, drops empty items, then `[:max_items]`.

**`dedupe`:** `all(jaccard(q, t) < threshold ...)` against `against`, then against `kept`, and keeps the query if both pass.

**`searches_for`:** a `match` statement. The original question always comes first, and an unknown strategy raises `ValueError`.

**Fixes still to make:**
- Use `if hypothetical:` instead of `is not None`, so an empty passage is skipped too.
- Strip again after removing quotes.
- From earlier lessons: the "Dupicate" typo in `rerank.py`; restore the `rrf` docstring; rename `contributed_length` → `contributed_end`.

---

## Where this shows up in AI engineering

- **Project 1:** D-009 keeps rewriting off. Switch multi-ans on if it shows p < 0.05 on the grown dev split, or if rewrites drop under ~200 ms and the gain holds. Re-test if the reranker is swapped (D-008).
- **Interviews:** "Did HyDE help?" Not "yes, it's state of the art", but: "It raised candidate recall (0.77 → 0.83) and lowered final recall. Invented facts moved the dense vector off-topic, and my reranker couldn't use the new candidates. Answer-shaped rewrites without numbers did best, +2, inside the noise, and cost 2 s per query, so I left it off."
- **Production:** LlamaIndex and LangChain offer HyDE and multi-query retrievers. Before switching one on, measure it on your own golden set, with the reranker scoring the original question.

## Mistakes to avoid

- **Assuming more fused lists means better results.** RRF rewards agreement, bad lists included. 9 lists equalled no rewriting.
- **Assuming the paper's technique wins on your data.** I predicted HyDE would be best; it was second worst.
- **Not reading the rewrites.** The "multi-query" row wasn't multi-query until I read the examples. Always print a few.
- **Letting HyDE's passage into BM25.** Invented numbers are rare tokens with high IDF.
- **Trusting a 3B model to decompose.** It split single-topic questions, dropped the company and year, and answered with a made-up "$13.4 billion".
- **Decision record:** I got there question by question. Next time, use the 5 questions without prompts.

## Self-test

1. Why does HyDE's passage go to dense search but not BM25?
   <details><summary>Answer</summary>Made-up specifics ("$2.5 billion", "Xbox") are rare tokens with high IDF, so in BM25 they point at the wrong chunks and drown out the real keyword. Dense search averages meaning, so a wrong number barely moves the vector.</details>
2. HyDE raised ceiling@20 from 0.77 to 0.83 but lowered r@5. How?
   <details><summary>Answer</summary>Its made-up facts pulled dense search toward off-topic chunks, and the new candidates only help if the reranker can pick them. From 19/66, it can't (ceiling 0.97, r@5 0.67).</details>
3. True paraphrases gave +0 and answer-shaped 10-K statements gave +2. What does that suggest?
   <details><summary>Answer</summary>The gap is between question wording and document wording. Rewording the question keeps it in question-space, while text that sounds like the answer lands near the passage. (Only a lead: p = 0.5.)</details>
4. Why did "all" (9 lists) do no better than no rewriting?
   <details><summary>Answer</summary>RRF rewards agreement. The original question became 1 vote in 9, and the bad decomposition lists voted too, so noise diluted the good lists.</details>
5. Which question should the reranker score candidates against, and why?
   <details><summary>Answer</summary>The original. Rewrites can carry made-up facts or lost context; relevance is defined by what the user asked.</details>
6. What's the latency floor for running HyDE, multi-query and decomposition in parallel?
   <details><summary>Answer</summary>One LLM call, ~1.9 s with llama3.2 here, which is 40× the reranker's 49 ms.</details>
7. Name two ways a 3B decomposer failed.
   <details><summary>Answer</summary>It over-split single-topic questions (6 of 25), dropped context ("What held that improvement back?"), and answered instead of splitting ("… was $13.4 billion").</details>
