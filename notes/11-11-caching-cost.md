# 11/11 Caching, Rate Limiting & Cost Optimization

> Input tokens are the bill. On a measured request (2,601 tokens in, 18 out), prefix caching alone cut a frontier bill to **14.3%**, and with a scoped semantic cache and routing 60% of the traffic to a mini model it fell to **4.5%**. The caches are also where the dangerous bugs live. A cache key on the user message alone made a regressed prompt report **29/30 instead of 25/30**. Without a scope key, a semantic cache served a **wrong figure to 36/36 near-miss questions** at threshold 0.85. A runaway agent loop cost **$57.80 in one hour** against a $5 daily budget. My token bucket plus budget breaker held it to $4.40.

**Done:** 2026-11-14 · Quiz 3/3 · Route row 13 of 109
**Lesson:** [phases/11-llm-engineering/11-caching-cost](../phases/11-llm-engineering/11-caching-cost/)
**My code:**
- [`labs/11-11-caching-cost/my_cache.py`](../labs/11-11-caching-cost/my_cache.py): `cost_usd` (uncached / cached / output prices per 1M), `ExactCache` (sha256 of the whole request, TTL, LRU via `OrderedDict`), `SemanticCache` (unit vectors, best match above the threshold, **scope** must match exactly), `TokenBucket` (continuous refill, capped, a rejected request spends nothing), `budget_action` (ok / warn 70% / throttle 85% / stop 95%). 21/21 checks.
- [`experiment.py`](../labs/11-11-caching-cost/experiment.py): Ollama prefix cache in 3 prompt layouts, my exact cache in front of the 11/10 eval, the semantic-cache threshold sweep with BGE-small, a runaway agent through my limiter, and the monthly bill one layer at a time.

**Run it:** `python labs/11-11-caching-cost/my_cache.py`, then `python labs/11-11-caching-cost/experiment.py` (needs `ollama serve` + llama3.2 and sentence-transformers, ~2 min)

---

## Remember these 3 things

1. **Prefix caching: keep the start of the prompt identical, and order it from least to most volatile.**
   - The provider reuses the KV cache (07/12) for tokens up to the **first differing token**. A timestamp at the start means 0/10 reuse; at the end, 10/10.
   - My run: prefill dropped from **6,035 ms to 83 ms**; frontier-style billing went from **$8.07 to $1.85 per 1K requests**.
   - Order: system and rules → tool definitions → few-shot examples → retrieved chunks → history → user question. RAG chunks change every query, so measure what share of *your* prompt is actually static.
2. **A cache key must cover everything that changes the answer, and a semantic cache needs an exact scope.**
   - Exact key = sha256 of model + **all** messages + all params. A key on the user message alone served v1's answers for v2: **29/30 reported, 0 model calls**, and the real 25/30 regression vanished.
   - Embeddings can't tell 2023 from 2024: the near-misses (0.883–0.961) were **more** similar than the correct paraphrases (0.802–0.952). No threshold works. A scope of (company, year, metric) gave **12/12 right, 0/36 wrong**.
3. **Cap spend in layers: per-request size, rate, and budget.**
   - Token bucket: capacity = the allowed burst, refill = the sustained rate. A request costing more than the capacity can **never** pass, so reject it up front with a non-retryable "too large" error (400/413), not a 429.
   - Budget breaker: warn at 70%, cheap model only at 85%, stop at 95%. A runaway loop with no protection cost **$57.80/hour**; with the bucket and breaker, **$4.40**.

---

## In plain English

An LLM bill is (tokens in × input price) + (tokens out × output price), paid on every call. In RAG and agents most of those tokens are input: the same long instructions and documents sent again and again. There are four ways to pay less:

- **Prefix caching:** don't redo work the provider already did. If the prompt starts the same way, its internal state is reused and billed at about 10%.
- **Response caching:** don't call the model at all for a question you've already answered, either exactly the same (hash) or meaning the same (embedding).
- **Routing:** send easy questions to a cheap model.
- **Limits:** cap runaway usage before it lands on the bill.

The analogy is a restaurant kitchen. Prefix caching is prepping the sauce once for every order. Response caching is the dish already under the heat lamp, but you must make sure it's the dish the customer actually ordered: "salmon, no sauce" looks almost the same on the ticket as "salmon". The rate limiter is the maître d' who seats a burst of guests but not a bus every minute, and the budget breaker closes the kitchen when the ingredient money runs out.

---

## Worked example

**Cost of one call** (frontier: $3 in, $0.30 cached in, $15 out per 1M):
- 1,700 in + 300 out: 1,700 × 3/1M + 300 × 15/1M = 0.0051 + 0.0045 = **$0.0096**
- with 1,500 of the input cached: 200 × 3/1M + 1,500 × 0.3/1M + 0.0045 = 0.0006 + 0.00045 + 0.0045 = **$0.00555** (42% less)
- on mini ($0.25 / $1.25): exactly **12×** cheaper.

**The measured request** (2,601 in, 18 out, 2,561 of it shared prefix):
- uncached: 2,601 × 3/1M + 18 × 15/1M = 0.007803 + 0.00027 = **$8.07 per 1K**
- prefix reused on 9 of 10 calls (≈2,305 cached on average): 296 × 3/1M + 2,305 × 0.3/1M + 0.00027 = **$1.85 per 1K**
- output was only 3% of the cost, which is why caching *input* is the big lever.

**Runaway agent:** one call every 2 s for an hour = 1,800 calls. Context is 2,000 + 400·i tokens, capped at 10,000 from call 20.
- input = 20 × 2,000 + 400 × (0 + … + 19) + 1,780 × 10,000 = 40,000 + 76,000 + 17,800,000 = 17.9M tokens → **$53.75**
- output = 1,800 × 150 = 270K → $4.05. Total **$57.80**, 11.6× the daily budget.
- bucket: capacity 60K, refill 500/s = 1,000 tokens per 2-s step against 10,150 per call → about one call per 20 s → **191 calls, $4.40**. Breaker: warn at 34 min ($3.52), throttle at 42 min ($4.26).

**My experiment** (llama3.2 on Ollama, BGE-small):

| test | result |
|---|---|
| A. timestamp at START | prefill 5,809 ms → 5,923 ms on calls 2–10, **0/10** reused, $8.07 / 1K |
| A. stable prefix | 6,035 ms → **83 ms**, 9/10, $1.85 / 1K |
| A. timestamp at END | 168 → 120 ms, 10/10, $1.16 / 1K (looked cheaper only because it inherited the stable run's warm cache) |
| B. full-request key, v1 ×2 then v2 | 29/30 (30 calls), 29/30 (**0 calls**), 25/30 (30 calls) |
| B. user-message-only key, v1 then v2 | 29/30, then v2 reports **29/30 with 0 calls**: the regression is hidden |
| C. no scope, threshold 0.80 / 0.85 / 0.90 / 0.95 / 0.98 | paraphrases right 6 / 0 / 0 / 0 / 0; near-misses wrong 36 / 36 / 34 / 9 / **0** of 36 |
| C. 0.80 + scope (company, year, metric) | **12/12 right, 0/36 wrong** |
| D. runaway hour | unprotected $57.80; bucket + breaker $4.40 (191 calls, 1,609 denied); a normal burst of 8 × 2,500 tokens: 8/8 allowed |
| E. monthly bill at 100K req/day | $24,219 → prefix cache $3,475 (14.3%) → semantic cache $2,432 (10.0%) → route 60% to mini **$1,095 (4.5%)** |

(At 0.80 with no scope, the 6 "right" paraphrase hits are matched by **6 wrong** ones: the paraphrase landed closer to a different cached question than to its own.)

**My predictions:**
- stable prefill on calls 2–10: 3 ms (83) ~; START reuse 0/10 ✓
- second v1 run: 15 model calls ✗ (**0**: at T=0 the requests are identical, so every one hits)
- v2 score through the bad key: 1/30 ✗ (**29/30**: right idea, stale v1 answers, but v1's score comes with them)
- near-misses wrong at 0.90: 36 (34) ✓
- lowest safe threshold 0.85 with 12/12 paraphrases ✗ (**0.98, and 0/12**: the distributions overlap)
- unprotected hour ~$40 ($57.80) ~; remaining bill 40% ✗ (**4.5%**)

---

## Formulas / cheat sheet

- **Cost:** `((in − cached) × P_in + cached × P_cached + out × P_out) / 1e6`. Unknown model → raise; cached > in → raise. Never bill $0 silently.
- **Prefix cache:** the cached share = tokens up to the first differing token. Anthropic: explicit `cache_control` breakpoints, minimum length, short TTL, a write premium, reads at ~10%. OpenAI: automatic above ~1K tokens, discounted cached input. Ollama/vLLM: KV reuse of recent prompts (prefill time drops; no price).
- **Exact key:** `sha256(json.dumps({model, messages, params}, sort_keys=True))`. Cache only deterministic calls (T=0 or a fixed seed), and add a TTL so stale facts expire.
- **LRU:** `OrderedDict`; a hit → `move_to_end`; over size → `popitem(last=False)`.
- **Semantic cache:** cosine of unit vectors = a dot product. Serve the best match only if `scope(query) == scope(entry)` **and** sim ≥ threshold. Tune the threshold on labelled pairs (paraphrase vs near-miss), not by feel.
- **Token bucket:** `tokens = min(cap, tokens + (now − last) × rate)`; allow if `tokens ≥ cost`, then spend. Burst = cap; long-run rate = refill. `cost > cap` → reject as too large.
- **Budget breaker:** `spent / budget`: < 0.70 ok, ≥ 0.70 warn, ≥ 0.85 throttle (cheap model), ≥ 0.95 stop (cache only). Budget ≤ 0 → stop.
- **Order of levers** (biggest first, for input-heavy traffic): prefix caching → routing → trimming the context (compression, fewer chunks) → response cache → batch API (~50% off for non-urgent jobs).

---

## My code (what I wrote and why)

```python
request = {"model": model, "messages": messages, "params": params}
cache_key = hashlib.sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()
# sort_keys: the same request in any dict order gives the same key; ANY change gives a different key
```

```python
if now - self.data[key][1] >= self.ttl:      # expired: delete it and count a miss
    self.misses += 1; del self.data[key]; return None
self.hits += 1
self.data.move_to_end(key)                   # a hit makes the entry most recently used
```

```python
for scope, cached_vector, cached_query, response in self.entries:
    if scope != query_scope:                 # an exact match on (company, year, metric) comes BEFORE the similarity
        continue
    similarity = sum(a * b for a, b in zip(normalized_vector, cached_vector))
```

```python
self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)   # refill, capped
if self.tokens >= cost:
    self.tokens -= cost; return True
return False                                                         # rejected: spend nothing
```

**Review notes to fix:**
- `SemanticCache.get` starts with `best_similarity = 0, best_match = ()`. With threshold ≤ 0 and no positive match it returns `()`, which is not `None`, and `r[0]` crashes. Use `float("-inf")` and `None`.
- Bare `raise KeyError` / `ValueError`: add a message (`f"unknown model {model!r}"`).
- The linear Python scan is O(N·d) per lookup (100K × 384 ≈ 38M multiply-adds): use one matrix and `M @ q`, as in 11/04's `exact_topk`.
- Callers should check `cost > capacity` before `allow()` and fail fast.

---

## Where this shows up in AI engineering

- **Project 1 (SEC RAG):** rules first and chunks after, with a stable prefix. Log `cached_tokens` from the API response to verify the hit rate. Response cache keyed on the full request, plus a semantic cache with a (ticker, fiscal year, metric) scope, or none at all.
- **Project 2 (agents):** a per-request token cap, a per-user token bucket, a per-tenant daily budget breaker, and `max_iters` (11/09). Runaway loops are the classic surprise bill.
- **Evals (11/10):** cache outputs per (prompt version, case, seed) so CI re-runs are free. The cache key must include the prompt version, or the gate grades stale answers.
- **Interviews:** "Your LLM bill tripled overnight: how do you debug it?", "How does prompt caching work and how do you maximise hits?", "Semantic caching risks?", "Design rate limiting for an LLM API", "How would you cut cost 10× without losing quality?" (prefix caching + routing, verified by a paired eval).

---

## Mistakes to avoid

- **Anything volatile at the top of the prompt** (timestamp, request id, user name, shuffled tools): 0% prefix reuse.
- **Quoting the 86% saving for RAG:** only the static share of the prompt caches. Measure it.
- **A cache key that leaves out the system prompt, model or params:** stale answers, and eval regressions hidden as passes.
- **A semantic cache with no scope:** one-token differences (year, company, metric) are *closer* than real paraphrases. A wrong cached answer is worse than a slow fresh one.
- **Tuning a threshold by feel:** at 0.85 every near-miss got a wrong answer.
- **Caching T > 0 responses as if they were deterministic,** or caching without a TTL for facts that change.
- **Returning 429 for a request that can never fit:** clients retry forever. Use a non-retryable "too large" error.
- **Routing to a cheap model without a paired eval** on the routed traffic.
- **No budget breaker, no `max_iters`:** $57.80/hour from one loop.

---

## Words

- **Prefix (prompt) caching:** reusing the KV cache of an identical prompt prefix across requests; cheaper and faster prefill.
- **Prefill / decode:** processing the input prompt / generating output tokens one by one (07/12).
- **Exact (response) cache:** a hash of the full request mapped to a stored response.
- **Semantic cache:** serving a stored response when a new query's embedding is similar enough.
- **Scope key:** exact-match fields (entity, date, metric, tenant) a semantic hit must share.
- **TTL / LRU:** time-to-live expiry / evicting the least recently used entry.
- **Token bucket:** a rate limiter allowing bursts up to the capacity and a sustained refill rate.
- **Circuit breaker (budget):** staged responses to spend: warn → throttle → stop.
- **Model routing:** cheap model for easy queries, expensive for hard ones.
- **Prompt compression:** removing low-value input tokens (boilerplate, low-relevance chunks, old history).

## Connects to

- [07-12 KV Cache](07-12-kv-cache.md): prefix caching *is* the KV cache, kept across requests (128 KiB/token on an 8B model is why providers limit it).
- [11-04 Vector search](11-04-embeddings.md): the semantic-cache lookup is exact top-1 search; reuse `exact_topk`.
- [11-06 RAG](11-06-rag.md): same lesson as the `[Company 10-K FY]` header. Embeddings don't separate entities and years; exact fields do.
- [11-09 Function Calling](11-09-function-calling.md): `max_iters` and the budget breaker are two layers of the same runaway guard.
- [11-10 Evaluation](11-10-evaluation.md): a bad cache key made the regressed v2 report 29/30; routing to mini needs a paired gate.
- Next: 11/12 Guardrails, Safety & Content Filtering.

---

## Self-test

1. **Cost of 1,700 in + 300 out on frontier, with and without 1,500 cached?**
   <details><summary>Answer</summary>$0.0096 without; $0.00555 with (200 × $3 + 1,500 × $0.30 + 300 × $15, per 1M).</details>
2. **Why did "timestamp at START" get 0/10 prefix reuse?**
   <details><summary>Answer</summary>Reuse stops at the first differing token; the timestamp differs at the start, so nothing after it can be reused.</details>
3. **How do you order a RAG prompt for caching?**
   <details><summary>Answer</summary>Least to most volatile: system/rules → tools → few-shot → retrieved chunks → history → question. And measure the static share; the chunks never cache.</details>
4. **What went wrong with the user-message-only key?**
   <details><summary>Answer</summary>v1 and v2 differ only in the system prompt, so v2 got v1's cached answers: 29/30 with 0 model calls, hiding the real 25/30 regression.</details>
5. **Why can't a threshold make the semantic cache safe?**
   <details><summary>Answer</summary>The near-misses (other year/company/metric, 0.883–0.961) were more similar than the true paraphrases (0.802–0.952). A scope key on (company, year, metric) fixed it: 12/12 right, 0/36 wrong.</details>
6. **Bucket capacity 60K, refill 500/s, a 70K request. What happens and what do you return?**
   <details><summary>Answer</summary>Denied forever (the refill is capped at 60K). Reject before `allow()` with a non-retryable "too large" (400/413), not a 429.</details>
7. **Which layer cut the bill most, and why?**
   <details><summary>Answer</summary>Prefix caching (100% → 14.3%): 2,601 tokens in vs 18 out, so input dominated and 98% of it was a shared prefix.</details>
8. **Your bill tripled overnight. First three things to check?**
   <details><summary>Answer</summary>Per-feature/per-user spend (one runaway loop or tenant?), the cached-token ratio (did a deploy add something volatile to the prefix?), and the tokens per request (did retrieval or history grow?).</details>
