# 11/10 Evaluation & Testing LLM Applications

> Reading 10 outputs is hope, not evaluation. Grade every change on a fixed, categorized suite, compare **paired** against a baseline, and put a confidence interval on the difference. On llama3.2, the prompt change "only the final figure, no working" took subtraction from 11/12 to 7/12, yet a 30-case paired gate said **NO_SIGNAL**. Running every case 5 times at T=0.8 gave **REGRESSION** (12 cases worse, 0 better). ROUGE-L scored 24/60 against known labels (worse than a coin), and a llama3.2 judge passed **11/24 wrong numbers**. A plain exact check got 60/60.

**Done:** 2026-11-13 · Quiz 3/3 · Route row 12 of 109
**Lesson:** [phases/11-llm-engineering/10-evaluation](../phases/11-llm-engineering/10-evaluation/)
**My code:**
- [`labs/11-10-evaluation/my_evals.py`](../labs/11-10-evaluation/my_evals.py): `wilson_ci`, `bootstrap_ci`, `paired_compare` (the regression gate: REGRESSION / IMPROVED / NO_SIGNAL), `rouge_l` (LCS F1), `parse_judge` (last `SCORE:`, 1–5, else `None`). 25/25 checks.
- [`experiment.py`](../labs/11-10-evaluation/experiment.py): llama3.2 on 30 questions about 6 fictional filings (distractor figures, subtraction, not-in-excerpt): regression gate, variance across seeds, grader calibration on 60 labelled answers, pairwise position bias.

**Run it:** `python labs/11-10-evaluation/my_evals.py`, then `python labs/11-10-evaluation/experiment.py` (needs `ollama serve` + llama3.2, ~3.5 min)

---

## Remember these 3 things

1. **Compare paired, and "no signal" isn't "no regression".**
   - Same cases under both versions → per-case differences → bootstrap CI → the verdict comes from where the CI sits relative to 0.
   - "The two CIs overlap" is the wrong test: two CIs can overlap while the paired difference is clearly real.
   - 30 cases: 5 losses, 1 win → CI [−0.30, +0.03] → NO_SIGNAL, for a real regression. Small suites miss real damage.
2. **Repeat cases at your production temperature and aggregate.**
   - The same 30 cases × 5 seeds at T=0.8 → per-case pass rates → **REGRESSION**, CI [−0.31, −0.11].
   - v1 ranged 29–30/30 with 2 flaky cases; v2 ranged **20–26** with **11 flaky**. A single T=0 run hides consistency entirely (T=0 re-run: identical 30/30).
3. **Calibrate graders before trusting them. Use rules where rules work.**
   - Exact figure check: **60/60** agreement with the truth.
   - ROUGE-L ≥ 0.5: **24/60**. It passed every wrong-digit and wrong-year answer that copied the reference wording, and failed every correct rewording.
   - llama3.2 judge: 49/60. It passed 11/24 wrong numbers ("a small error in the units"). Pairwise: the same verdict in both orders on only **6/12** pairs, and it picked slot B 18/24 times.

---

## In plain English

An eval is a unit test suite for a model whose answers wobble. You keep a fixed set of questions with known right answers, sorted into types, and run the old and new prompt on all of them. Then you don't ask "is the new score lower?" but "on the *same* questions, did it get worse by more than luck explains?" With few questions, luck explains a lot, so you need more questions or more runs per question. The thing doing the grading also needs testing: a word-overlap score rewards copying, and a small judge model can't spot `1,248` vs `1,284`.

---

## Worked example

**Wilson CI by hand, 45/50:** p = 0.9, z² = 3.84
- D = 1 + 3.84/50 = 1.077; center = (0.9 + 3.84/100) / 1.077 = **0.871**
- spread = 1.96 · √(0.9·0.1/50 + 3.84/10,000) / 1.077 = **0.085**
- → **[0.786, 0.957]**. At 10/10 the naive formula says [1.0, 1.0]; Wilson says [0.72, 1.0].

**Why "lost 3 of 50, won 0" is NO_SIGNAL:** a resample avoids all 3 losses with probability (47/50)⁵⁰ ≈ **4.5%**, and those resamples have mean diff exactly 0. The upper bound is the 97.5th percentile, so it lands in that top 4.5%: hi = 0, and `hi < 0` is false. With 4 losses, (46/50)⁵⁰ ≈ 1.5% < 2.5% → REGRESSION.

**My experiment** (llama3.2 3B; 30 cases: 6 lookups, 6 prior-year lookups, 12 subtractions, 6 not in the excerpt; v2 = v1 + "Keep it short: reply with only the final figure, no explanation or working"):

| run | score | subtraction | verdict |
|---|---|---|---|
| v1, T=0 | 29/30 [83%, 99%] | 11/12 | baseline |
| v2, T=0 | 25/30 [66%, 93%] | **7/12** | paired, 30 cases: diff −0.13, CI [−0.30, +0.03] → **NO_SIGNAL** |
| v2 vs v1, first 10 only | n/a | n/a | 1 win, 1 loss → NO_SIGNAL |
| v1, T=0.8 × 5 seeds | 30, 29, 29, 29, 30 | n/a | 2 flaky cases |
| v2, T=0.8 × 5 seeds | 20, 24, 26, 24, 22 | n/a | 11 flaky; paired on per-case rates: diff −0.21, CI [−0.31, −0.11] → **REGRESSION** |

v2 failures looked clean and confident: `$123 million` (true 223), `$1,065 million` (true −165).

| answer type (12 each) | truth | exact check | ROUGE-L ≥ 0.5 | llama3.2 judge ≥ 4 |
|---|---|---|---|---|
| correct, verbatim | correct | 12 | 12 | 12 |
| correct, reworded (`About $1.284 billion`) | correct | 12 | **0** | 12 |
| wrong digits (`$1,248` for 1,284) | wrong | 0 | **12** | **6** |
| wrong year | wrong | 0 | **12** | **5** |
| refusal | wrong | 0 | 0 | 0 |
| **agreement with truth** | | **60/60** | **24/60** | **49/60** |

**My predictions:**
- v1 29 ✓, v2 22 (25), subtraction is what moves ✓
- 30-case and 10-case gates: NO_SIGNAL ✓ ✓
- T=0 re-run identical 30/30 ✓; v2 hot range 18–26 (20–26) ✓
- 5 seeds pooled → NO_SIGNAL ✗ (REGRESSION)
- ROUGE passes 6 rewordings ✗ (0); wrong digits: ROUGE 10 (12), judge 8 (6)
- pairwise consistent 4/12 (6)

---

## Formulas / cheat sheet

- **Wilson:** `center = (p + z²/2n) / (1 + z²/n)`, `spread = z·√(p(1−p)/n + z²/4n²) / (1 + z²/n)`. Use it for pass rates; it never says "certain" from small n.
- **Bootstrap:** resample n with replacement, B = 2,000 times, then take the 2.5th and 97.5th percentiles of the means. Works for any score (1–5, 0/1, latency).
- **Paired gate:** diffs = new − base per case → bootstrap → `hi < 0` REGRESSION, `lo > 0` IMPROVED, else NO_SIGNAL. Unequal lengths = a bug.
- **CI width ≈ 1/√n:** at 90% observed, n=10 → 39 points, 30 → 22, 100 → 12, 300 → 7, 1000 → 4. 10× the cases ≈ 1/3 the width.
- **ROUGE-L:** LCS-based F1 over words. BLEU = n-gram precision. Both measure **overlap**, not truth.
- **Judge prompt:** question + reference + candidate + **anchored rubric** (each score tied to observable behaviour) + a fixed output line (`SCORE: n`). Parse strictly, and count the unparsed replies.
- **Pairwise:** ask both orders. A verdict counts only if it agrees with itself when the order is swapped.
- **Suite mix:** golden (core cases), edge and adversarial, and production samples, each tagged by category. Report per category.

---

## My code (what I wrote and why)

```python
diffs = [new[i] - base[i] for i in range(len(base))]          # SAME case, both versions
lo, mean, hi = bootstrap_ci(values=diffs, n_boot=n_boot, conf=conf, seed=seed)
verdict = "REGRESSION" if hi < 0 else "IMPROVED" if lo > 0 else "NO_SIGNAL"
```

```python
rng = random.Random(seed)                                      # reproducible CI
for _ in range(n_boot):
    sample = rng.choices(values, k=len(values))                # WITH replacement
    boot_means.append(sum(sample) / len(sample))
```

```python
matches = re.findall(r"score\s*:\s*(\d+)", text, flags=re.IGNORECASE)
if matches and 1 <= int(matches[-1]) <= 5:                     # last SCORE wins; never guess
    return int(matches[-1])
return None
```

**Review notes to fix:** `parse_judge("SCORE: 4.5")` returns 4 (use `(\d+)(?![\d.])`); `SCORE: **4**` → None (safe, but count it); clamp `wilson_ci` to [0, 1].

---

## Where this shows up in AI engineering

- **All 3 portfolio projects:** a categorized golden set (lookups / arithmetic / not-in-context / adversarial), exact checks where possible, a calibrated judge for the rest, and a paired gate in CI on every prompt or model change.
- **CI cost:** eval runs only when `prompts/**` or `src/llm/**` change. Cache model outputs per (prompt version, case, seed). Track cost per run.
- **Tools:** promptfoo (YAML asserts: `contains`, `llm-rubric`, `similar`), DeepEval (pytest-style metrics), Braintrust/LangSmith (datasets, experiments, diffs), RAGAS for RAG metrics.
- **Interviews:** "How do you know a prompt change is safe?", "How many test cases?", "LLM-as-judge pitfalls?", "BLEU/ROUGE: when are they useful?", "How do you handle non-determinism?", "What's in your golden set?"

---

## Mistakes to avoid

- **"The CIs overlap, so no difference":** compare paired differences instead.
- **Treating NO_SIGNAL as "safe to ship":** on 30 cases a real −4/12 subtraction regression passed.
- **One T=0 run per case:** it hides inconsistency (v2: 11 flaky cases). Repeat at the production temperature.
- **ROUGE/BLEU as a correctness metric for facts:** 24/60, passing every wrong number that copied the wording.
- **A weak or self-judge with no calibration set:** the 3B passed 11/24 wrong numbers.
- **Pairwise in one order only:** the 3B picked the slot, not the answer (6/12 consistent).
- **Parsing a judge loosely** (first digit, rounding 4.5): count unparsed replies as a bug.
- **Only reporting the average:** the regression was entirely inside one category.
- **Eval cases that overlap with prompt examples or fine-tune data:** that measures memorization.

---

## Words

- **Golden set:** curated cases with expected outputs; the regression suite.
- **Regression test / gate:** a before/after eval on every change that blocks the merge on a significant drop.
- **Paired comparison:** both versions on the same cases; analyse the per-case differences.
- **Wilson interval:** a CI for a proportion that behaves at small n and near 0% / 100%.
- **Bootstrap:** resampling with replacement to get a CI for any statistic.
- **ROUGE-L / BLEU:** reference-overlap metrics (LCS / n-gram precision).
- **LLM-as-judge:** a model scoring outputs against an anchored rubric; pointwise or pairwise.
- **Position bias / self-preference / verbosity bias:** the judge favours a slot, its own outputs, or longer answers.
- **Flaky case:** passes on some seeds and fails on others.

## Connects to

- [02-09 Model Evaluation](02-09-model-evaluation.md): precision/recall/thresholds; the judge is a classifier with its own confusion matrix (here 11 false passes).
- [11-02 Few-shot, CoT](11-02-few-shot-cot.md): the regression *was* removing the working (CoT), and arithmetic dropped again.
- [11-06 RAG](11-06-rag.md): my 2×2 buckets and exact `grade` were already an eval; not-in-context cases test abstention.
- [11-09 Function Calling](11-09-function-calling.md): the counters I read by hand become reusable graders here.
- Next: 11/11 Caching, Rate Limiting & Cost Optimization.

---

## Self-test

1. **v1 45/50, v2 42/50. Block?**
   <details><summary>Answer</summary>Not on that evidence, but don't ship blindly either: run the paired test. 3 losses and 0 wins on 50 is NO_SIGNAL. Look at the flipped cases and add cases or repeats.</details>
2. **Why is "the CIs overlap" the wrong test?**
   <details><summary>Answer</summary>It ignores the pairing. Two CIs can overlap while every per-case difference points the same way; test the differences.</details>
3. **Lost 3 of 50, won 0: why is the upper bound exactly 0?**
   <details><summary>Answer</summary>(47/50)^50 ≈ 4.5% of resamples contain none of the losses (diff 0). That's more than the top 2.5%, so the 97.5th percentile is 0.</details>
4. **How did the same 30 cases go from NO_SIGNAL to REGRESSION?**
   <details><summary>Answer</summary>Five seeds per case at T=0.8 → per-case pass rates instead of 0/1, which means less noise per case: 12 worse, 0 better, CI [−0.31, −0.11].</details>
5. **Which grader agreed with the truth best, and which worst?**
   <details><summary>Answer</summary>Exact figure check 60/60; ROUGE-L 24/60 (passes copied wrong numbers, fails correct rewordings); llama3.2 judge 49/60.</details>
6. **How do you detect judge position bias?**
   <details><summary>Answer</summary>Ask each pair in both orders. Mine agreed with itself on 6/12 and picked slot B 18/24.</details>
7. **When is ROUGE/BLEU still useful?**
   <details><summary>Answer</summary>Cheap screening where the wording should match (translation, templated text, near-duplicate detection). Not for facts or numbers.</details>
8. **About how many cases for a deploy decision near 90%?**
   <details><summary>Answer</summary>200+ (CI width ~9 points); 500+ to separate close systems. n=30 gives a 22-point-wide CI.</details>
