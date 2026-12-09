# 11/15 Prompt Caching and Context Caching

> The provider keeps the computed KV of a prompt prefix you mark with a breakpoint, and the next request that starts with the **exact same tokens** skips that prefill. You pay a premium to write it (1.25× input for 5 minutes, 2× for 1 hour) and a tiny price to read it (0.05× on Sonnet/Opus 5.5, 0.1× on Haiku 5.5). I built a model of Anthropic's cache, then checked it against a real server (Ollama, llama3.2) and priced it on Sonnet 5.5:
> - Moving **one line**, a timestamp, from the top of the system prompt to the end of the user message took prefill from **~16 s to 108 ms** (150×) and the bill from **$123 to $8.64/day** (14× cheaper).
> - With the timestamp left at the top, turning caching on cost **more** than having none: **$153.78 vs $123.48/day**. Every request pays the write premium and none of them ever reads.
> - A retriever that returns the same chunks **in a different order** missed every time too, and my volatile-pattern lint didn't catch it. Diffing two real consecutive prompts (`first_divergence`) did.
> - `", ".join(set(names))` gave a different order in each Python process (hash randomization). Local tests pass, and in production every worker writes its own cache entry. Fix: `sorted(...)`.

**Done:** 2026-12-06 · Quiz 4/5 · Route row 17 of 109
**Lesson:** [phases/11-llm-engineering/15-prompt-caching](../phases/11-llm-engineering/15-prompt-caching/)
**My code:**
- [`labs/11-15-prompt-caching/my_prompt_cache.py`](../labs/11-15-prompt-caching/my_prompt_cache.py), 35/35 checks. It contains:
  - `request_cost`: dollars for one request from the three usage fields plus output tokens.
  - `break_even_n`: the first N requests where caching is strictly cheaper.
  - `prefix_index`: a chained sha256 key per block plus cumulative tokens.
  - `PromptCache.send`: expiry, 20-position lookback read, refresh on read, writes at breakpoints ≥ 512 tokens, usage dict.
  - `first_divergence`: (block, char) where two consecutive prompts first differ.
  - `lint_prefix`: timestamps/UUIDs above the last breakpoint, and prefixes under the minimum.
- [`experiment.py`](../labs/11-15-prompt-caching/experiment.py): my `blocks_for`, `simulate`, `daily_bill`, `company_header` fix; layouts A/B/C on llama3.2, and the set-order bug in 3 processes.

**Run it:** `python labs/11-15-prompt-caching/check_prompt_cache.py` (stdlib), then `python labs/11-15-prompt-caching/experiment.py --check` and `--live` (needs tiktoken and `ollama serve` with llama3.2, ~5 min).

---

## Remember these 3 things

1. **The cache is a prefix match: the first changed token ends it.**
   - Everything after the first difference is recomputed and billed in full, even if it's identical.
   - So order the prompt from **least to most volatile**: tools → system rules → stable docs → history → the user message, with timestamps, user names and request IDs at the very end.
   - Watch for invisible volatility as well as obvious volatility: chunk order, `set`/dict order, a reworded sentence.
2. **Caching only pays if a write gets read before it expires.**
   - The write costs 1.25× (5m) or 2× (1h). With no reads you pay *more* than without caching (A: +$30/day).
   - Breakeven is tiny: 5m pays back on the **2nd** request (1.25 + 0.1 = 1.35 < 2), 1h on the **3rd** (2.0 + 0.1 + 0.1 = 2.2 < 3).
   - Reads refresh the TTL, so steady traffic (one request every ≤ 5 min) keeps a 5m cache warm forever. Gaps longer than 5 min need the 1h TTL.
3. **Verify the hit; never assume it.**
   - The response tells you: `cache_read_input_tokens > 0` on the second identical request. Put that assertion in CI.
   - Dashboards should split input into uncached / written / read, or a traffic drop looks like a cache win.
   - A failed cache is **silent**: same answers, just slower and dearer. Prefixes under 512 tokens are silently not cached.

## In plain English

The model has to "read" your whole prompt before it can write anything. That reading (prefill) is most of the input bill and most of the wait for a long prompt. If 6,000 of your 6,075 tokens are the same filings every time, the provider can keep the result of reading them and let you skip straight to the new part.

But the provider keys that saved reading on the **exact text from the very start**. It's like a bookmark in a book that only works if every page before it is identical. Change one word on page 1 (a timestamp) and the bookmark is useless, even though pages 2–300 didn't change.

Analogy: a **coffee shop that preps your usual order**. If you always say "large oat latte, extra shot" first, they start it the moment they see you. If you start every order with today's time ("at 14:03, large oat latte…"), they can't recognize the order, so they start from scratch every time, and you also paid the "prep my usual" fee for nothing.

---

## Worked example

**Setup (my live run, 2026-12-06):** RAG over 12 fictional 10-K chunks. Prompt = [system 43–60 tokens, docs 6,001 tokens, question 13–30 tokens], breakpoint on the docs block. 5 requests 30 s apart. Sonnet 5.5: input $2/M, output $10/M, 5m write 1.25×, read 0.05×. 10,000 requests/day, 20 output tokens each.

| Layout | What changes each request | My model: read on req 2 | Ollama prefill, req 2–5 | $/day with cache_control |
|---|---|---|---|---|
| A | Timestamp at the top of system | 0 | ~15.8 s | **$153.78** |
| B | Timestamp at the end of the question | 6,044 | **~108 ms** | **$8.64** |
| C | Like B, chunks shuffled | 0 | ~16.4 s | $153.70 |
| none | (no cache_control) | — | — | $123.48 |

**Bill arithmetic per request (multiply by 10,000):**
- No caching: 6,074 input × $2/M + 20 × $10/M = $0.012148 + $0.0002 = $0.012348 → **$123.48/day**.
- B, steady state: 6,044 read × $2/M × 0.05 = $0.0006044; 30 uncached × $2/M = $0.00006; output $0.0002 → $0.0008644 → **$8.64/day**.
- A: 6,061 written × $2/M × 1.25 = $0.0151525; 13 input × $2/M = $0.000026; output $0.0002 → $0.0153785 → **$153.78/day**. The extra over no-cache ≈ 6,061 × 0.25 × $2/M × 10,000 = **$30.31**.

**Where it broke (`first_divergence(req1, req2)`):**
- A → `(0, 46)`: block 0 (system), character 46, which is the seconds of the timestamp.
- B → `(2, 31)`: block 2 (question). That's below the breakpoint, so it doesn't matter.
- C → `(1, 1861)`: block 1 (docs), character 1,861, where the first shuffled chunk starts.

**Why C reads 0, not ~43:** a read can only land on a position that has a stored entry. Only the breakpoint (docs) got an entry. The system block had no breakpoint, and at 43 tokens it's under the 512 minimum anyway.

**Breakeven, `break_even_n(write, read)`:** cost with caching for N requests = write + read × (N − 1), vs N without.
- (1.25, 0.1): N=2 → 1.35 < 2 → **2**.
- (2.0, 0.1): N=2 → 2.1 ≥ 2; N=3 → 2.2 < 3 → **3**.
- (1.25, 0.9): N=3 → 3.05 ≥ 3; N=4 → 3.95 < 4 → **4**.
- (1.25, 1.0): 1.25 + (N − 1) is always > N → **None**.

---

## Formulas / cheat sheet

- **Usage fields** (Anthropic): `input_tokens` (uncached remainder only), `cache_creation_input_tokens` (written), `cache_read_input_tokens` (read). Whole prompt = the sum of all three.
- **Cost** = (in × input + in × w × written + in × r × read + out × output) / 1,000,000, where `in`/`out` = $/M token prices, `w` = 1.25 (5m) or 2.0 (1h), `r` = 0.05 (Sonnet/Opus 5.5) or 0.1 (Haiku 5.5).
- **Breakeven:** smallest N with w + r(N − 1) < N.
- **Lookback:** a breakpoint at block b checks b, b−1, …, b−19 for an existing entry. An entry 20+ positions back is not found, so put another breakpoint closer.
- **Max 4 breakpoints** per request. Minimum cacheable prefix 512 tokens on the newest models (the lesson file's 1,024/2,048 is older).
- **TTL:** 5 min or 1 h, measured from the **last** read (reads refresh).
- **Providers:** Anthropic = explicit `cache_control` breakpoints. OpenAI = automatic prefix matching, no config. Gemini = explicit `CachedContent` object (create, reference, pay storage). Ollama/vLLM = automatic KV prefix reuse on your own GPU.
- **Prefill on this laptop:** ~6,075 tokens ≈ 16 s cold (≈ 380 tokens/s), 108 ms cached.

---

## My code (what I wrote and why)

- **`request_cost`** reads the three usage fields by their exact API names (a typo, `cached_creation_…`, was my first bug: KeyError on every check).
- **`break_even_n`** loops N from 1 and uses a strict `<`, so the boundary case (3.0, 0.1) returns 4, not 3.
- **`prefix_index`** chains the hashes: `key_i = sha256(key_{i-1} + "|" + text_i)`. Because the previous *hash* is in the input, `["ab","c"]` and `["a","bc"]` differ, and a `|` inside a block can't collide.
- **`PromptCache.send`**:
  - drops expired entries first (`expires > now` keeps them, so 300 s on a 5m TTL is a miss);
  - scans each breakpoint backward `range(b, max(-1, b - lookback), -1)` and breaks at the first hit (the furthest for that breakpoint), then takes the max over breakpoints;
  - refreshes the hit with its own stored TTL;
  - writes only breakpoints past the read point with cumulative tokens ≥ 512; written = furthest written cumulative − read.
- **`first_divergence`** zips blocks, then characters. If one text extends the other, the offset is the shorter **text's** length (second bug: I first took `len()` of the block dict, which is always 2).
- **`lint_prefix`** scans blocks 0..last breakpoint with each VOLATILE regex, plus a below-minimum check.
- **`company_header`** (TODO 10): `sorted(set(companies))` makes the bytes identical in every process.

**Small cleanups:**
- `/1000000` is repeated 4 times in `request_cost`. Use one `1_000_000` constant, or divide the sum once.
- Call `cache.send(request, breakpoints, now=time)` with the keyword, so the time argument is obvious.

---

## Where this shows up in AI engineering

- **Project 1 (SEC RAG):** system rules + tool list are stable → breakpoint there. Retrieved chunks change per question, so they only cache well in a multi-turn chat about the *same* filing, and only if retrieval order is deterministic (sort ties).
- **Project 2 (SRE agent):** an agent loop resends the whole growing transcript every turn. A moving breakpoint on the newest message means each turn reads everything before it and writes only the new part. That's the biggest cost lever for agents.
- **Claude Code and other coding agents** live on prompt caching: a huge stable system prompt + tool list, reused every turn.
- **Interviews:** "Your LLM bill doubled after a deploy, with the same traffic. What do you check?" → `cache_read_input_tokens` fell; diff two consecutive prompts to find the first changed byte (a timestamp, tool order, a reworded system prompt, set/dict order).

---

## Mistakes to avoid

- **Thinking a broken cache just costs the same as no cache.** Predicted A = $123; real **$153.78**. Every request pays the write premium.
- **Expecting a partial read from blocks with no breakpoint.** Predicted C reads 20 tokens; real **0**. Only positions with stored entries can be read, and only breakpoints ≥ 512 tokens store one.
- **Underestimating how fast a hit is.** Predicted 1 s; real **108 ms** for a 6K-token prompt (cold ~16 s).
- **Trusting a regex lint to find all cache breakers.** It only knows the patterns you wrote. Shuffled chunks and set order passed it. Diff consecutive real prompts.
- **Building prompt text from a `set` or an unsorted dict.** The order changes per process. Sort it, and use `json.dumps(..., sort_keys=True)`.
- **Counting break-even in reuses vs requests.** 5m caching pays back on the 1st reuse = the 2nd request.

---

## Words

- **Breakpoint (`cache_control`)**: a marker on a content block that says "cache the prompt up to here".
- **Cache write / read**: storing a prefix (premium) / reusing it (discount).
- **TTL**: how long an unused entry lives: 5 min or 1 h, refreshed by each read.
- **Lookback window**: the 20 positions before a breakpoint that are checked for an existing entry.
- **Prefill**: the forward pass over the prompt before the first output token; the part caching skips.
- **Hash randomization (`PYTHONHASHSEED`)**: Python seeds string hashes per process, so `set` order differs between processes.

## Connects to

- **07/12 KV Cache:** prompt caching *is* stored KV for a prefix. The causal mask is why it's valid: earlier tokens never see later ones.
- **11/05 Context Engineering:** the assembly order I chose there (fixed parts first, query last) is also the cache-friendly order.
- **11/11 Caching & Cost:** the exact-key and semantic caches cache *answers*; prompt caching caches *input work*. Use both.
- **11/14 MCP:** sorted `tools/list` → the tool block stays byte-identical, so it stays cached (shuffled 2,696 ms vs 27 ms).
- **Next, 11/16 Agent State Machines:** checkpointed agent graphs, where each turn grows the transcript the cache has to follow.

---

## Self-test

1. **The timestamp is at the top of the system prompt, `cache_control` is on the docs, and traffic is steady. Is the bill lower, the same, or higher than with no caching? By how much on 6,061 cached tokens, Sonnet 5.5, 10k requests/day?**
   <details><summary>Answer</summary>Higher. Every request writes (1.25×) and none reads, so you pay an extra 0.25 × 6,061 × $2/M × 10,000 ≈ **$30/day** ($153.78 vs $123.48).</details>
2. **Why did Layout C (shuffled chunks) read 0 tokens and not the 43-token system prompt?**
   <details><summary>Answer</summary>Reads only land on positions with stored entries. The only breakpoint was on the docs, which changed. The system block had no breakpoint, and at 43 tokens it's below the 512 minimum anyway.</details>
3. **`break_even_n(2.0, 0.1)`: compute it and say what it means for choosing the 1-hour TTL.**
   <details><summary>Answer</summary>N=2: 2.0 + 0.1 = 2.1 ≥ 2. N=3: 2.2 < 3, so **3**. A 1h write needs at least 2 reads within the hour to pay off. Use it when gaps between requests exceed 5 minutes but reuse is still likely.</details>
4. **Requests arrive every 7 minutes. Which TTL, and what would the 5-minute TTL do?**
   <details><summary>Answer</summary>1 hour. With 5m, each entry expires before the next request, so every request writes and none reads (worse than no caching). My check: 5m → reads [0, 0, 0, 0], 1h → [0, 5000, 5000, 5000].</details>
5. **Your header uses `", ".join(set(companies))`. Tests pass locally. What happens in production, and why?**
   <details><summary>Answer</summary>Each process seeds string hashes differently (`PYTHONHASHSEED`), so each worker builds a different order, writes its own cache entry and rarely gets a read. 3 processes gave 3 orders; `first_divergence` → (0, 19). Fix: `sorted(set(...))`.</details>
6. **Name two ways to tell, in production, that the cache stopped hitting.**
   <details><summary>Answer</summary>(1) `cache_read_input_tokens` falls to 0 on a dashboard that splits uncached / written / read input. (2) Time-to-first-token rises (16 s vs 108 ms here). Then diff two consecutive prompts to find the first changed byte.</details>
