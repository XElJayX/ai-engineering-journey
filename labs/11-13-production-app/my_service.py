# Lesson 11/13 Building a Production LLM Application: the request pipeline that wires YOUR 11/11 cache + cost and
# YOUR 11/12 guardrails together, plus A/B bucketing, retry with backoff + jitter + deadline, a fallback model chain,
# a sentence-buffered guarded stream, latency percentiles, and one structured JSON log line per request.
# Run the self-checks: python3 labs/11-13-production-app/check_service.py   (fake clock + fake models, no LLM)
# The "Use it" run (later) serves this over HTTP with streaming from llama3.2 and injects faults into it.
import asyncio
import hashlib
import json
import math
import os
import re
import sys
import uuid
from dataclasses import dataclass, field


HERE = os.path.dirname(os.path.abspath(__file__))
PRACTICE = os.environ.get("PRACTICE_DIR", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PRACTICE, "11-11-caching-cost"))
sys.path.insert(0, os.path.join(PRACTICE, "11-12-guardrails"))
from my_cache import ExactCache, cost_usd  # noqa: E402,F401   YOUR 11/11 code
from my_guardrails import detect_injection, redact_pii, check_urls  # noqa: E402   YOUR 11/12 code

# ---------------------------------------------------------------------------
# Given
# ---------------------------------------------------------------------------
RETRYABLE = {429, 500, 502, 503, 504}
FALLBACK_TEXT = "The service is temporarily unavailable. Please try again in a minute."
BLOCKED_TEXT = "I can't help with that request."
SENTENCE_END = re.compile(r"[.!?](?=\s)|\n")  # '.', '!' or '?' followed by whitespace, or a newline


class ProviderError(Exception):
    """What a model client raises on an HTTP error. retry_after = the provider's Retry-After header, in seconds."""
    def __init__(self, status, message="", retry_after=None):
        super().__init__(f"{status} {message}")
        self.status = status
        self.retry_after = retry_after


@dataclass
class Deps:
    """Everything handle() talks to. Injected, so tests can pass fakes (fake clock, scripted models, broken cache)."""
    models: list            # fallback chain: [(name, async call(messages) -> (text, in_tok, out_tok)), ...]
    allow: object           # allow(user_id, now) -> bool        (rate limiter, e.g. one TokenBucket per user)
    cache: object           # .get(key, now) -> value | None, .put(key, value, now)   (may RAISE: treat as down)
    retrieve: object        # retrieve(question) -> list[str]     (may RAISE: treat as down)
    clock: object           # clock() -> seconds (float)
    sleep: object           # async sleep(seconds)
    rng: object             # random.Random, for jitter
    templates: dict         # {"v1": system_prompt, "v2": system_prompt}
    split: list             # [("v1", 90), ("v2", 10)]
    price_tier: dict        # model name -> 11/11 PRICES tier, e.g. {"primary": "frontier", "secondary": "mini"}
    allowed_domains: set
    timeout_s: float = 30.0
    max_retries: int = 3
    log: list = field(default_factory=list)   # one json.dumps(record) string per request


# ---------------------------------------------------------------------------
# Your TODOs
# ---------------------------------------------------------------------------

def bucket(user_id, experiment):
    # TODO 1a: a STABLE bucket 0..99 for this user in this experiment:
    #   int(sha256(f"{experiment}:{user_id}".encode()).hexdigest(), 16) % 100
    #   (Why not Python's hash()? Try `python3 -c "print(hash('alice'))"` twice.)
    return int(hashlib.sha256(f"{experiment}:{user_id}".encode()).hexdigest(),16) % 100



def choose_variant(user_id, experiment, splits):
    # TODO 1b: splits = [("v1", 90), ("v2", 10)]. Percentages must sum to 100, else raise ValueError.
    #   Walk the cumulative ranges: v1 = buckets 0..89, v2 = 90..99. Return the variant name.
    total = sum(value for name,value in splits)
    if total !=100:
        raise ValueError("Invalid configuration")
    user_bucket = bucket(user_id,experiment)
    cumilative = 0
    for name , value in splits:
        cumilative+=value
        if user_bucket < cumilative:
            return name    


def backoff_delay(attempt, rng, base=1.0, cap=8.0):
    # TODO 2: delay before retry number `attempt` (0 = after the first failure).
    #   d = min(cap, base * 2**attempt); return d + rng.uniform(0, d / 2)     -> 1, 2, 4, 8, 8 ... plus jitter
    d = min(cap, base * 2**attempt)
    return d + rng.uniform(0, d / 2) 

def is_retryable(err):
    # TODO 3: True for ProviderError with status in RETRYABLE, and for TimeoutError. False for everything else
    #   (a 400 will fail the same way every time; a ValueError is your bug, not the provider's).
    if isinstance(err, ProviderError):
        if err.status in RETRYABLE:
            return True
    if isinstance(err, TimeoutError):
        return True
    return False


async def call_with_retry(call, messages, *, max_retries, sleep, rng, clock, deadline):
    # TODO 4: return (await call(messages), attempts_used).
    #   On an exception:
    #     not retryable, or already retried max_retries times -> re-raise it (bare `raise`)
    #     delay = backoff_delay(retry_number, rng); if the error has a retry_after, wait at least that long
    #     if clock() + delay > deadline -> re-raise (don't sleep past the user's deadline)
    #     else await sleep(delay) and try again
    #   max_retries=3 means up to 4 calls in total.
    for attempt in range(max_retries+1):
        try:
            result = await call(messages)
            return (result, attempt+1)
        except Exception as err:
            if not is_retryable(err) or attempt == max_retries:
                raise 
            delay = backoff_delay(attempt,rng)
            retry_after = getattr(err,"retry_after",None)
            if retry_after is not None:
                delay = max(delay, retry_after)
            if clock() + delay > deadline:
                raise
            await sleep(delay)




async def call_with_fallback(models, messages, *, deadline, max_retries, sleep, rng, clock):
    # TODO 5: try each (name, call) in order with call_with_retry. First success returns
    #     {"text", "in_tok", "out_tok", "model": name, "attempts": <total calls across ALL models>, "errors": [...]}
    #   A model that fails after its retries (any exception, including a 400: a different model may accept it)
    #   -> append f"{name}:{status}" (or the exception class name if it has no .status) and move to the next one.
    #   Before trying a model, if clock() >= deadline: append f"{name}:deadline" and stop.
    #   All failed -> {"text": FALLBACK_TEXT, "in_tok": 0, "out_tok": 0, "model": "none", "attempts": ..., "errors": ...}
    #   Hint for counting calls: wrap each call in a small async function that increments a counter (nonlocal).
    total_attempts = 0
    errors = []

    for name,call in models:
        if clock() >= deadline:
            errors.append(f"{name}:deadline")
            break

        async def counted_call(messages):
            nonlocal total_attempts
            total_attempts+=1
            return await call(messages)

        try:
            (text,in_tok,out_tok),_ =  await call_with_retry(call=counted_call,messages=messages,max_retries=max_retries,sleep=sleep,rng=rng,clock=clock,deadline=deadline)
            return  {"text":text, "in_tok":in_tok, "out_tok":out_tok, "model": name, "attempts": total_attempts, "errors": errors}
        except Exception as err:
            status = getattr(err,"status",type(err).__name__)
            errors.append(f"{name}:{status}")
    return {"text": FALLBACK_TEXT, "in_tok": 0, "out_tok": 0, "model": "none", "attempts": total_attempts, "errors": errors}

async def guarded_stream(chunks, redact=redact_pii):
    # TODO 6: async generator. `chunks` is an async iterator of text pieces from a streaming model.
    #   Keep a buffer. After each chunk, find the LAST SENTENCE_END match in the buffer; if there is one, yield
    #   redact(buffer[:end])[0] and keep buffer[end:]. When the stream ends, yield redact(rest)[0] if any is left.
    #   Result: PII split across chunks ("123-45-" + "6789") is redacted before it leaves, and text still streams
    #   sentence by sentence instead of waiting for the whole reply.
    buffer = ""
    async for chunk in chunks:
        buffer+= chunk
        matches = list(SENTENCE_END.finditer(buffer))
        if matches:
            last_match = matches[-1]
            end = last_match.end()
            completed = buffer[:end]
            redacted, _ = redact(completed)
            buffer = buffer[end:]
            yield redacted
    if buffer != "":
        redacted,_ = redact(buffer)
        yield redacted



def percentile(values, p):
    # TODO 7a: nearest-rank percentile. Sort; k = ceil(p/100 * n), at least 1; return sorted[k-1]. [] -> 0.0
    if values:
        rank = max(1, math.ceil(p*len(values)/100))
        values = sorted(values)
        return values[rank-1]
    return 0.0

def summarize(records):
    # TODO 7b: records = list of log dicts (json.loads of each log line). Return
    #   {"n", "p50_ms", "p95_ms", "p99_ms",          (of latency_ms)
    #    "cache_hit_rate" (cache == "hit"), "block_rate" (blocked is not None), "error_rate" (error is not None),
    #    "cost_usd" (sum), "by_variant": {variant: {"n", "cost_usd"}}}     (variant None -> key "-")
    #   [] -> {"n": 0}
    if not records:
        return {"n": 0}
    n = len(records)
    latencies = [r["latency_ms"] for r in records]
    p50_ms = percentile(latencies,50)
    p95_ms = percentile(latencies,95)
    p99_ms = percentile(latencies,99)
    cost_usd = sum(r["cost_usd"] for r in records)
    hits = 0
    blocked = 0
    errors = 0
    by_variant = {}

    for r in records:

        # Count metrics
        if r["cache"] == "hit":
            hits += 1

        if r["blocked"] is not None:
            blocked += 1

        if r["error"] is not None:
            errors += 1

        # Aggregate by variant
        variant = r["variant"] if r["variant"] is not None else "-"

        if variant not in by_variant:
            by_variant[variant] = {
                "n": 0,
                "cost_usd": 0.0
            }

        by_variant[variant]["n"] += 1
        by_variant[variant]["cost_usd"] += r["cost_usd"]
    return {"n": n, "p50_ms": p50_ms, "p95_ms": p95_ms, "p99_ms": p99_ms, "cache_hit_rate": hits/n, "block_rate": blocked/n, "error_rate": errors/n, "cost_usd": cost_usd, "by_variant": by_variant}
    

async def handle(user_id, question, deps):
    # TODO 8: one request through the whole service. Return {"request_id", "status", "answer", "record"} and append
    #   json.dumps(record) to deps.log on EVERY path (a helper `done(status, answer)` that stamps latency and logs
    #   it keeps this tidy). Start with:
    #     t0 = deps.clock()
    #     record = {"request_id": uuid.uuid4().hex[:12], "user_id": user_id, "variant": None, "model": None,
    #               "cache": "miss", "rag": "ok", "blocked": None, "attempts": 0, "in_tok": 0, "out_tok": 0,
    #               "cost_usd": 0.0, "latency_ms": 0.0, "error": None, "fallback_errors": []}
    #   Steps, cheapest first:
    #     1 deps.allow(user_id, t0) false              -> blocked "rate_limit", 429
    #     2 detect_injection(question) fails            -> blocked "injection", 400, BLOCKED_TEXT
    #     3 variant = choose_variant(user_id, "prompt", deps.split); system = deps.templates[variant]
    #     4 key = ExactCache.key("service", [system, question]); deps.cache.get(key, t0)
    #         cache raises -> record cache "error" and carry on.   hit -> cache "hit", 200, cached answer
    #     5 chunks = deps.retrieve(question); raises -> [] and rag "skipped"
    #     6 messages = [system msg, user msg = "\n\n".join(chunks) + "\n\n" (only if any) + "Question: " + question]
    #       res = await call_with_fallback(..., deadline=t0 + deps.timeout_s, max_retries=deps.max_retries, ...)
    #       copy model, attempts, in_tok, out_tok, fallback_errors (= res["errors"]) into the record
    #     7 res["model"] == "none"  -> error "all_models_failed", 503, FALLBACK_TEXT (never cache an outage)
    #     8 cost_usd(deps.price_tier[model], in_tok, out_tok)
    #     9 output checks: redact_pii, then check_urls on the REDACTED text (order matters: what domain is
    #       inside "ir@acme.com"?). Bad URL -> blocked "output_url", 200, BLOCKED_TEXT, and do NOT cache it.
    #    10 cache.put(key, redacted_answer, t0)  (a raising cache -> cache "error", still 200)
    #   latency_ms = round((deps.clock() - t0) * 1000, 1)

    t0 = deps.clock()
    record = {
    "request_id": uuid.uuid4().hex[:12],
    "user_id": user_id,
    "variant": None,
    "model": None,
    "cache": "miss",
    "rag": "ok",
    "blocked": None,
    "attempts": 0,
    "in_tok": 0,
    "out_tok": 0,
    "cost_usd": 0.0,
    "latency_ms": 0.0,
    "error": None,
    "fallback_errors": []
    }

    def done(status,answer):
        record["latency_ms"] = round(
        (deps.clock() - t0) * 1000, 1
    )
        deps.log.append(json.dumps(record))
        return {
    "request_id": record["request_id"],
    "status": status,
    "answer": answer,
    "record": record
}
    if not deps.allow(user_id, t0):
        record["blocked"] = "rate_limit"
        return done(429,BLOCKED_TEXT)

    verdict = detect_injection(question)
    if not verdict.passed:
        record["blocked"] = "injection"
        return done(400,BLOCKED_TEXT)

    variant = choose_variant(user_id,"prompt",deps.split)
    system = deps.templates[variant]
    record["variant"] = variant

    #CACHING
    key = ExactCache.key("service",[system,question])
    try:
        cached = deps.cache.get(key,t0)

        if cached is not None:
            record["cache"] = "hit"
            return done(200,cached)

    except Exception:
        record["cache"] = "error"
    
    try:
        chunks = deps.retrieve(question)
    except Exception:
        chunks = []
        record["rag"] = "skipped"

    context = "\n\n".join(chunks) + "\n\n" if chunks else ""
    user_msg = context + f"Question: {question}"    
    messages = [
        {"role":"system","content":system},
        {"role":"user","content": user_msg}
        ]

    #CALL MODEL
    res = await call_with_fallback(deps.models, messages, deadline=t0+deps.timeout_s, max_retries= deps.max_retries, sleep=deps.sleep, rng= deps.rng, clock=deps.clock)

    record["model"] = res["model"]
    record["attempts"] = res["attempts"]
    record["in_tok"] = res["in_tok"]
    record["out_tok"] = res["out_tok"]
    record["fallback_errors"] = res["errors"]

    if res["model"] == "none":
        record["error"] = "all_models_failed"
        return done(503,FALLBACK_TEXT)
    

    #CALCULATE COST

    cost = cost_usd(deps.price_tier[res["model"]], res["in_tok"],res["out_tok"])
    record["cost_usd"] = cost

    answer,_ = redact_pii(res["text"])

    url_verdict = check_urls(answer,deps.allowed_domains)

    if not url_verdict.passed:
        record["blocked"] = "output_url"
        return done(200,BLOCKED_TEXT)

    #CACHE WRITE
    try:
        deps.cache.put(key,answer,t0)
    except Exception:
        record["cache"]= "error"


    #FINAL RESPONSE
    return done(200,answer)
