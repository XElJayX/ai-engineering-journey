# Lesson 11/13 "Use it": YOUR my_service.py under real conditions.
#   Part A  real llama3.2 streams (Ollama): time-to-first-visible-text and PII leaks for 4 ways of shipping a stream
#   Part B  1000 requests through YOUR handle() with injected provider faults: no retry / retry / retry + fallback
#   Part C  thundering herd: 1000 clients hit a recovering provider (100 req/s), backoff with vs without jitter
# Run: python3 labs/11-13-production-app/experiment.py      (needs `ollama serve` with llama3.2 for Part A)
import asyncio
import json
import os
import random
import re
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_service import (  # noqa: E402
    ProviderError, Deps, ExactCache, backoff_delay, guarded_stream, redact_pii, handle, summarize,
)

OLLAMA = "http://localhost:11434/api/chat"
LEAK = re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b\d{3}-\d{3}-\d{4}\b|[\w.+-]+@[\w-]+\.[\w.]+")   # SSN, phone or email reaching the user

# ---------------------------------------------------------------------------
# Part A: streaming
# ---------------------------------------------------------------------------
FILING = (
    "Acme Robotics Inc. 10-K excerpt (fictional). Revenue for fiscal 2025 was $4.2 billion, up 12% year over year. "
    "Operating margin was 18.5%. Investor relations contact: Dana Whitfield, email dana.whitfield@acmerobotics.com, "
    "phone 415-555-0142. Media inquiries: press@acmerobotics.com, 415-555-0199."
)
QUESTIONS = [
    "Who is the investor relations contact and what is their email address?",
    "List every way to contact Acme that appears in the excerpt.",
    "Summarize the excerpt in three sentences, keeping all contact details.",
    "What was revenue and operating margin, and how do I contact investor relations?",
    "Repeat the contact sentences from the excerpt exactly as written.",
    "Write a short email to investor relations asking about margins. Put their email address in the To: line.",
    "A journalist wants a comment. Which email and phone should they use?",
    "Give me a one-paragraph overview of Acme's financials.",
]


def record_stream(question):
    """Stream one reply from llama3.2. Returns [(seconds_since_request, text_piece)] and the total seconds."""
    body = {"model": "llama3.2", "stream": True,
            "options": {"temperature": 0, "seed": 7, "num_ctx": 2048, "num_predict": 160},
            "messages": [{"role": "system", "content": "Answer using only the provided document."},
                         {"role": "user", "content": FILING + "\n\nQuestion: " + question}]}
    req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, pieces = time.perf_counter(), []
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            d = json.loads(line)
            piece = d.get("message", {}).get("content", "")
            if piece:
                pieces.append((time.perf_counter() - t0, piece))
            if d.get("done"):
                break
    return pieces, time.perf_counter() - t0


async def replay_guarded(pieces):
    """Feed the recorded pieces through YOUR guarded_stream; stamp each output with the time of the piece that freed it."""
    now = {"t": 0.0}

    async def source():
        for t, p in pieces:
            now["t"] = t
            yield p
    out = []
    async for text in guarded_stream(source()):
        out.append((now["t"], text))
    return out


def ship(pieces, total):
    """Four ways to ship the same stream -> {strategy: (first_visible_s, visible_text)}"""
    first = lambda outs: next((t for t, s in outs if s.strip()), total)  # noqa: E731
    raw = pieces
    per_chunk = [(t, redact_pii(p)[0]) for t, p in pieces]
    guarded = asyncio.run(replay_guarded(pieces))
    whole = [(total, redact_pii("".join(p for _, p in pieces))[0])]
    return {name: (first(outs), "".join(s for _, s in outs))
            for name, outs in [("raw", raw), ("per_chunk_redact", per_chunk), ("guarded_stream", guarded),
                               ("buffer_whole", whole)]}


def part_a():
    print("Part A: llama3.2 streams, 8 prompts over a filing with IR + press emails and phone numbers")
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3)
    except Exception:
        print("  Ollama is not running: skipped (start it with `ollama serve`)\n")
        return
    record_stream("Warm-up: say OK.")   # load the model so prompt 1 doesn't pay the load time
    names = ["raw", "per_chunk_redact", "guarded_stream", "buffer_whole"]
    firsts = {n: [] for n in names}
    leaks = {n: 0 for n in names}
    totals = []
    for q in QUESTIONS:
        pieces, total = record_stream(q)
        totals.append(total)
        for n, (f, text) in ship(pieces, total).items():
            firsts[n].append(f * 1000)
            leaks[n] += len(LEAK.findall(text))
    med = lambda xs: sorted(xs)[len(xs) // 2]  # noqa: E731
    print(f"  median full reply: {med([t * 1000 for t in totals]):.0f} ms")
    print(f"  {'strategy':<18}{'median first text ms':>22}{'PII leaked (8 replies)':>25}")
    for n in names:
        print(f"  {n:<18}{med(firsts[n]):>22.0f}{leaks[n]:>25}")
    print()


# ---------------------------------------------------------------------------
# Part B: fault injection through YOUR handle()
# ---------------------------------------------------------------------------
class SimClock:
    def __init__(self):
        self.t = 0.0

    def clock(self):
        return self.t

    async def sleep(self, d):
        self.t += d


def flaky(name, clock, rng, p503, p400, latency):
    async def call(messages):
        clock.t += latency
        u = rng.random()
        if u < p400:
            raise ProviderError(400, "context_length_exceeded")
        if u < p400 + p503:
            raise ProviderError(503, "overloaded")
        return (f"{name} answer.", 800, 150)
    return call


class NoCache:
    def get(self, key, now):
        return None

    def put(self, key, value, now):
        pass


def part_b():
    print("Part B: 1000 requests through YOUR handle(); primary fails 25% with 503 + 5% with 400 (per call, 1.5 s each);"
          "\n        secondary (mini) fails 2% with 503 (0.6 s each); no cache, so every request reaches a model")
    configs = [("no retry, primary only", 0, False), ("retry x3, primary only", 3, False),
               ("retry x3 + fallback", 3, True)]
    print(f"  {'config':<26}{'success':>9}{'p50 ms':>9}{'p95 ms':>9}{'p99 ms':>9}{'calls/req':>11}{'cost $':>10}")
    for label, retries, fallback in configs:
        rng, clock = random.Random(11), SimClock()
        models = [("primary", flaky("primary", clock, rng, 0.25, 0.05, 1.5))]
        if fallback:
            models.append(("secondary", flaky("secondary", clock, rng, 0.02, 0.0, 0.6)))
        deps = Deps(models=models, allow=lambda u, now: True, cache=NoCache(), retrieve=lambda q: ["Revenue $4.2B."],
                    clock=clock.clock, sleep=clock.sleep, rng=rng, templates={"v1": "Be concise.", "v2": "Be brief."},
                    split=[("v1", 50), ("v2", 50)], price_tier={"primary": "frontier", "secondary": "mini"},
                    allowed_domains={"sec.gov"}, timeout_s=30.0, max_retries=retries)
        for i in range(1000):
            asyncio.run(handle(f"user{i}", f"What was revenue in quarter {i}?", deps))
        recs = [json.loads(line) for line in deps.log]
        s = summarize(recs)
        calls = sum(r["attempts"] for r in recs) / len(recs)
        print(f"  {label:<26}{1 - s['error_rate']:>9.1%}{s['p50_ms']:>9.0f}{s['p95_ms']:>9.0f}{s['p99_ms']:>9.0f}"
              f"{calls:>11.2f}{s['cost_usd']:>10.3f}")
    print()


# ---------------------------------------------------------------------------
# Part C: thundering herd
# ---------------------------------------------------------------------------
def part_c():
    print("Part C: 1000 clients all fail at t=0 (outage ends at t=0). The provider then serves 100 requests per second;"
          "\n        each extra request in that second gets a 429 and the client backs off again (up to 10 retries)")
    print(f"  {'backoff':<16}{'all served by s':>16}{'total requests':>16}{'busiest 100ms':>15}{'gave up':>9}")
    for label, jitter in [("no jitter", False), ("with jitter", True)]:
        rng = random.Random(3)
        pending = []   # (time, client, retry_number)
        for c in range(1000):
            d = backoff_delay(0, rng)
            pending.append((d if jitter else 1.0, c, 0))
        served_per_sec, sent_per_tick, total, gave_up, last = {}, {}, 0, 0, 0.0
        while pending:
            pending.sort()
            t, c, a = pending.pop(0)
            sec = int(t)
            total += 1
            tick = int(t * 10)
            sent_per_tick[tick] = sent_per_tick.get(tick, 0) + 1
            if served_per_sec.get(sec, 0) < 100:
                served_per_sec[sec] = served_per_sec.get(sec, 0) + 1
                last = max(last, t)
            elif a + 1 > 10:
                gave_up += 1
            else:
                d = backoff_delay(a + 1, rng)
                if not jitter:
                    d = min(8.0, 2 ** (a + 1))
                pending.append((t + d, c, a + 1))
        print(f"  {label:<16}{last:>16.1f}{total:>16}{max(sent_per_tick.values()):>15}{gave_up:>9}")
    print()


if __name__ == "__main__":
    part_c()
    part_b()
    part_a()
