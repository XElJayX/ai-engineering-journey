# 11/13 Building a Production LLM Application

> The model call is one line. The service around it decides what users actually experience. I built that service from my own 11/11 cache and cost code and my own 11/12 guardrails, then measured it.
> - On llama3.2, **redacting each streamed chunk leaked 18 of 18 emails and phone numbers**, exactly like no redaction, because tokens split them (`'415' '-' '555'`). A sentence buffer leaked **0** and cost about 220 ms of time-to-first-text (87 → 309 ms, against 1582 ms for buffering the whole reply).
> - With a primary that fails 30% of the time, retries cut failures from **29.2% to 6.0%** and fallback cut them to **0.0%**. But p95 latency went **1500 → 8101 ms** while p50 didn't move.
> - In a 1000-client herd, jitter halved both the recovery time (63 → 30.8 s) and the total load (5500 → 2994 requests).

**Done:** 2026-11-27 · Quiz 3/3 · Route row 15 of 109
**Lesson:** [phases/11-llm-engineering/13-production-app](../phases/11-llm-engineering/13-production-app/)
**My code:**
- [`labs/11-13-production-app/my_service.py`](../labs/11-13-production-app/my_service.py), 37/37 checks. It contains:
  - `bucket` and `choose_variant`: stable A/B assignment.
  - `backoff_delay`, `is_retryable` and `call_with_retry`: retry with Retry-After and a deadline.
  - `call_with_fallback`: the model chain, counting calls across all models.
  - `guarded_stream`: sentence-buffered PII redaction.
  - `percentile` and `summarize`: the dashboard numbers.
  - `handle`: the 10-step pipeline, with one JSON log line per request.
- [`experiment.py`](../labs/11-13-production-app/experiment.py):
  - Part A: real llama3.2 streams shipped four ways.
  - Part B: 1000 requests with injected faults through `handle()`.
  - Part C: a thundering-herd simulation.

**Run it:** `python labs/11-13-production-app/check_service.py`, then `python labs/11-13-production-app/experiment.py`. Part A needs `ollama serve` with llama3.2 and takes about 20 s.

---

## Remember these 3 things

1. **The pipeline runs cheapest check first, and it degrades instead of crashing.**
   - Order: rate limit (free) → injection regex → A/B variant → cache lookup → retrieval → model chain → cost → output checks (redact PII, *then* the URL allowlist) → cache write.
   - Every dependency can fail, and each failure has a defined result:
     - cache down: carry on with no cache;
     - retrieval down: answer without RAG and log `rag: skipped`;
     - every model down: return a 503 with a polite message.
   - **Never cache** a blocked answer or an outage answer. Every path writes one JSON log line with a `request_id`.
2. **Retry only transient errors, with backoff, jitter and a deadline.**
   - Retry these: 429, 500, 502, 503, 504 and timeouts.
   - Never retry a **400**. It fails the same way every time, so let fallback try a different model.
   - Delay = `min(cap, base·2^a)` plus jitter, at least the `Retry-After` value, and never sleep past the user's deadline.
   - Retries trade failures for **tail latency** and cost: p50 stays the same while p95 and p99 explode. Report percentiles, not the mean.
3. **Stream for perceived latency, but guard at sentence boundaries.**
   - PII crosses *chunk* boundaries but almost never crosses a *sentence* boundary.
   - So buffer until `.`, `!`, `?` or a newline, redact, then ship.
   - Per-chunk redaction looks safe in code review and catches nothing.

## In plain English

A demo calls the model and prints the reply. A product has to answer thousands of people while everything around the model breaks now and then:
- the provider is overloaded;
- the cache server is down;
- the search index times out;
- one user's script fires 500 requests a minute.

Building for production means deciding *in advance* what happens in each of those cases, and writing down what actually happened for every single request. Then when someone asks "why was Tuesday slow?", you can answer from the logs.

Think of a restaurant kitchen during the dinner rush:
- **Rate limiting** is the host who won't seat a table of 40 who walk in unannounced.
- **The cache** is the pre-made sauce.
- **Retry** is asking the supplier again when a delivery is late, and **fallback** is switching suppliers.
- **Graceful degradation** is serving a simpler dish rather than closing the restaurant.
- **The structured log** is the ticket for every order, so you can find out which dish was late and why.
- **Jitter** is not telling 1000 waiting customers "come back at exactly 7:00". They'd all arrive at once and overwhelm the kitchen again.

---

## Worked example

**Why per-chunk redaction fails.** llama3.2 streamed `415-555-0142` as six pieces:

| Chunk | Matches `\d{3}-\d{3}-\d{4}` on its own? |
|---|---|
| `'415'` | no |
| `'-'` | no |
| `'555'` | no |
| `'-'` | no |
| `'014'` | no |
| `'2'` | no |

No chunk matches, so nothing gets redacted, and the browser joins the six pieces back into the full number. The sentence buffer holds `"…reach them at 415-555-0142."` until the `. ` arrives, then redacts the whole sentence. Result: **18/18 leaked → 0/18**.

**Retry math (Part B).** Each call to the primary succeeds with p = 0.70, fails with 503 at 0.25, or fails with 400 at 0.05. A 503 is retried; a 400 ends the attempt.

| Config | Formula | Predicted success | Measured |
|---|---|---|---|
| No retry | 0.70 | 70% | 70.8% |
| Retry ×3 | 0.70 · (1 + 0.25 + 0.25² + 0.25³) | 93.0% | 94.0% |
| + fallback (2% 503) | the remaining ~6% get a second model | ≈100% | 100.0% |

**Where the p95 of 8.1 s comes from.** A request that needs two retries pays for 3 calls (3 × 1.5 s), plus a first backoff of 1–1.5 s, plus a second of 2–3 s. That's roughly 4.5 + 1.25 + 2.5 ≈ **8.2 s**. Three retries add another 1.5 s call and a 4–6 s wait, which gives the p99 of 14.4 s.

**Thundering herd (Part C).** 1000 clients, a server that handles 100 requests per second, and anything over that gets a 429.
- **No jitter:** all 1000 arrive in the same 100 ms. 100 are served and the other 900 come back together at t+2 s, then 800, and so on. Total = 1000 + 900 + … + 100 = **5500 requests**. Once the delay hits the 8 s cap, each wave takes 8 s, which is why it ends at **63 s**.
- **With jitter:** the busiest 100 ms window drops to **211 requests**, the total to **2994**, and the time to **30.8 s**.
- **The bounds:** 1000 requests is impossible, because 900 clients *must* be rejected in second 1. The ceiling is 11 × 1000, set by the 10-retry limit.

---

## Formulas / cheat sheet

- **Backoff:** `d = min(cap, base · 2^attempt)`, then wait `d + U(0, d/2)`, at least `Retry-After`, and only if `now + wait ≤ deadline`.
- **`max_retries = 3`** means at most 4 calls.
- **Retryable:** {429, 500, 502, 503, 504} and timeouts. **Not retryable:** 400, 401, 403, 404, 413, and your own bugs (ValueError).
- **A/B bucket:** `int(sha256(f"{experiment}:{user_id}"), 16) % 100`. Python's `hash()` is salted per process, so the same user would switch arms after a restart.
- **Nearest-rank percentile:** `k = max(1, ceil(p/100 · n))`, then `sorted[k-1]`.
- **TTFT** = prefill time plus the first token; it grows with prompt length. **Perceived latency** = TTFT plus any buffering before display.
- **Success with r retries** on a transient failure rate q: `p_ok · (1 + q + … + q^r)`. A permanent-failure share (the 400s) puts a ceiling on it that retries can't break.

---

## My code (what I wrote and why)

```python
for attempt in range(max_retries + 1):
    try:
        return (await call(messages), attempt + 1)
    except Exception as err:
        if not is_retryable(err) or attempt == max_retries:
            raise                                   # bare raise keeps the original traceback
        delay = backoff_delay(attempt, rng)
        retry_after = getattr(err, "retry_after", None)
        if retry_after is not None:
            delay = max(delay, retry_after)         # the provider knows better than my formula
        if clock() + delay > deadline:
            raise                                   # don't sleep past the user's patience
        await sleep(delay)
```

```python
async def counted_call(messages):                   # FIX: bind it now -> (messages, call=call)
    nonlocal total_attempts
    total_attempts += 1
    return await call(messages)                     # late-bound loop variable: safe only because awaited in-loop
```

```python
async for chunk in chunks:
    buffer += chunk
    matches = list(SENTENCE_END.finditer(buffer))
    if matches:
        end = matches[-1].end()
        redacted, _ = redact(buffer[:end])          # redact a whole sentence, never a fragment
        buffer = buffer[end:]
        yield redacted
if buffer != "":
    yield redact(buffer)[0]                         # flush the tail
```

`handle` works like this:
- A `done(status, answer)` closure stamps the latency, appends `json.dumps(record)` to the log, and returns. Every exit goes through it, so there's always a log line.
- It redacts PII *before* `check_urls`. Otherwise the URL check reads `ir@acme.com` as the domain `acme.com` and blocks a harmless answer.

**Fixes to make:**
- Delete the IDE auto-imports `from email import errors` and `from networkx import hits`. They're removed in this copy.
- Narrow the `try` to just `deps.cache.get(...)`, and do the hit check outside it.
- A 429 should say "slow down, try again", not `BLOCKED_TEXT`.
- Bind `call=call` in `counted_call`.

---

## Where this shows up in AI engineering

- **Project 1 (SEC RAG) as a service:** this pipeline *is* the backend. Put it behind FastAPI with server-sent events (SSE) for streaming, using the guarded stream. Ship the logs, and build a dashboard of p50/p95/p99, cache hit rate, cost per variant and block rate.
- **Prompt A/B tests:** sha256 bucketing keeps each user in the same arm across restarts and servers. Compare arms with the paired eval methods from 11/10, not by eyeballing a dashboard.
- **On-call:** a spike in `fallback_errors: ["primary:503"]` shows the provider is degraded. A spike in p95 with an unchanged p50 means retries are piling up. `rag: skipped` means the vector database is down.
- **Interviews:** "Design an LLM chat backend." Cover the cheap-first pipeline, retryable vs non-retryable errors, backoff with jitter and a deadline, the fallback chain, guarded streaming, never caching failures, and percentiles plus a `request_id`.

---

## Mistakes to avoid

- **Assuming per-chunk redaction catches part of the PII.** I predicted half; it caught **none**. Tokens split every number, so you have to buffer to a boundary.
- **Underestimating TTFT.** I predicted 10 ms raw; the real number was 87 ms, because prefill reads the whole prompt before the first token. The guard added ~220 ms, not 15.
- **Thinking retries are cheap.** I predicted a p95 of 2000 ms; the real number was **8101**. Each retry is another full call plus a growing sleep, and cost went up 33% too.
- **Retry failures got worse in my prediction.** I predicted 40% failures with retry; the real number was **6%**. Retrying transient errors works well; what's left is the non-retryable 400s.
- **Herd numbers outside what's possible.** I predicted 1,000,000 and 1000 requests. The retry cap limits the maximum (11,000), and capacity sets a floor above 1000. Bound the answer before guessing.
- **Leaving IDE auto-imports in.** `from networkx import hits` passed on my machine and would crash anywhere else.

---

## Words

| Term | Meaning |
|---|---|
| Graceful degradation | Losing a feature (cache, RAG, the main model) without failing the request |
| Retryable error | A transient failure (429, 5xx, timeout) where trying again can succeed |
| Exponential backoff | Waiting 1, 2, 4, 8 s… between retries so the provider can recover |
| Jitter | Random extra wait so clients that failed together don't retry together |
| Thundering herd | Many clients hitting a recovering service at the same instant and knocking it over again |
| Deadline / budget | The total time the user will wait; no retry may sleep past it |
| Fallback chain | An ordered list of models to try when the previous one fails |
| TTFT | Time to first token: what the user feels as "fast" |
| Guarded stream | Streaming that buffers to sentence boundaries so output checks see whole units |
| Structured log | One JSON object per request (request_id, variant, model, cache, cost, latency, errors) |
| Nearest-rank percentile | The value at position ceil(p·n) in the sorted list |

---

## Connects to

- **11/11 Caching and cost:** my `ExactCache` and `cost_usd` sit inside `handle()`. The cache key includes the system prompt variant, so A/B arms never share answers.
- **11/12 Guardrails:** `detect_injection` is the input gate; `redact_pii` and `check_urls` run on the output and inside the stream.
- **11/10 Evaluation:** A/B variants need paired comparisons and confidence intervals before you declare a winner.
- **02/x Statistics:** percentiles vs the mean; tail latency is a distribution question.
- **Next, 11/14 Model Context Protocol:** a standard way to plug tools and data into the model, and another dependency that can fail and needs the same retry and timeout discipline.
- **Later, Phase 17 (infrastructure):** shadow and canary rollouts, autoscaling, and SLOs built on these same log fields.

---

## Self-test

1. **Why does the cache lookup come *after* the guardrails and rate limit, and why must the cache write come after the output checks?**
   <details><summary>Answer</summary>Checks before the cache: a blocked request must never be answered from the cache, and the cheap checks protect everything that comes after them. Write after the output checks: so you never store a blocked or unredacted answer, and never an outage message, which would keep serving "unavailable" after the provider recovers.</details>
2. **A call fails with `400 context_length_exceeded`. Retry, fall back, or fail? What about `503` with `Retry-After: 5`?**
   <details><summary>Answer</summary>400: don't retry, because it fails identically; fall back to a model with a larger context, or trim the prompt. 503: retry, waiting max(backoff, 5 s), and only if that stays within the deadline.</details>
3. **Per-chunk redaction leaked 18/18. Why does sentence buffering fix it, and what does it cost?**
   <details><summary>Answer</summary>Tokens split PII across chunks, so no chunk matches the pattern. A sentence contains the whole item, so redacting per sentence catches it. Cost: the first text appears after the first sentence (87 → 309 ms), still about 5x sooner than buffering the whole reply.</details>
4. **Retries took failures from 29% to 6%. What happened to p50, p95 and cost, and why does that make the mean a bad metric?**
   <details><summary>Answer</summary>p50 stayed at 1500 ms, p95 went to 8101, p99 to 14.4 s, and cost rose 33%. Most requests are untouched, while a minority get much slower; the mean blends that away. p95 and p99 show it.</details>
5. **Why sha256 and not `hash()` for A/B buckets?**
   <details><summary>Answer</summary>`hash()` on strings is salted per process (PYTHONHASHSEED), so a user's bucket changes on every restart and on every server, which ruins the experiment. sha256 is the same everywhere.</details>
6. **Without jitter, 1000 clients and capacity 100/s gave 5500 requests and 63 s. Explain both numbers.**
   <details><summary>Answer</summary>Synchronized waves: 1000, 900, …, 100 rejected-and-retried, summing to 5500. Delays of 1, 2, 4, 8, 8, … with a cap of 8 put the tenth wave at about 63 s. Jitter spreads each wave out, so more requests get served per second: 2994 requests and 30.8 s.</details>
7. **Why redact PII before `check_urls` on the output?**
   <details><summary>Answer</summary>An email such as `ir@acme.com` contains a domain-shaped string. The URL check would treat `acme.com` as a non-allowlisted link and block a harmless answer. Redacting first turns it into `[EMAIL]`.</details>
