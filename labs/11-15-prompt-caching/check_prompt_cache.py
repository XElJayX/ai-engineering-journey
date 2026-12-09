# Self-checks for my_prompt_cache.py (Lesson 11/15). No LLM, no network.
# Run: python labs/11-15-prompt-caching/check_prompt_cache.py
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from my_prompt_cache import (  # noqa: E402
    request_cost, break_even_n, prefix_index, PromptCache, first_divergence, lint_prefix,
)

ok = []


def t(name, fn):
    try:
        cond, detail = fn()
    except Exception as e:  # an unfinished TODO returns None; report it instead of crashing
        cond, detail = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"   ({detail})" if detail and not cond else ""))


def close(a, b, tol=1e-9):
    return a is not None and abs(a - b) < tol


def U(inp=0, write=0, read=0):
    return {"input_tokens": inp, "cache_creation_input_tokens": write, "cache_read_input_tokens": read}


def B(*tokens, texts=None):
    """Blocks with given token counts; text defaults to a unique label per block."""
    texts = texts or [f"block-{i}" for i in range(len(tokens))]
    return [{"text": x, "tokens": n} for x, n in zip(texts, tokens)]


M = 1_000_000

# ---- 1 request_cost ----
t("1 uncached input: 1M on Sonnet 5.5 = $2.00", lambda: (close(request_cost(U(inp=M), "claude-sonnet-5-5"), 2.00), ""))
t("1 cache write 5m = 1.25x, 1h = 2x", lambda: (
    close(request_cost(U(write=M), "claude-sonnet-5-5", "5m"), 2.50)
    and close(request_cost(U(write=M), "claude-sonnet-5-5", "1h"), 4.00),
    f"{request_cost(U(write=M), 'claude-sonnet-5-5', '5m')}, {request_cost(U(write=M), 'claude-sonnet-5-5', '1h')}"))
t("1 cache read uses the model's read multiplier (Opus 0.05x, Haiku 0.1x)", lambda: (
    close(request_cost(U(read=M), "claude-opus-5-5"), 0.20) and close(request_cost(U(read=M), "claude-haiku-5-5"), 0.01), ""))
t("1 output tokens at the output price", lambda: (close(request_cost(U(), "claude-sonnet-5-5", output_tokens=M), 10.00), ""))
t("1 everything together", lambda: (
    close(request_cost(U(inp=4050, write=4512, read=0), "claude-sonnet-5-5", "5m", output_tokens=300),
          (4050 * 2 + 4512 * 2 * 1.25 + 300 * 10) / M), ""))

# ---- 2 break_even_n ----
t("2 5m write, 0.1x read -> 2 requests", lambda: (break_even_n(1.25, 0.1) == 2, str(break_even_n(1.25, 0.1))))
t("2 1h write, 0.1x read -> 3 requests", lambda: (break_even_n(2.0, 0.1) == 3, str(break_even_n(2.0, 0.1))))
t("2 3x write, 0.1x read -> 4 requests (no off-by-one at the boundary)", lambda: (break_even_n(3.0, 0.1) == 4, str(break_even_n(3.0, 0.1))))
t("2 reads at 0.9x -> 4 requests; reads as expensive as normal input -> never (None)", lambda: (
    break_even_n(1.25, 0.9) == 4 and break_even_n(1.25, 1.0) is None, f"{break_even_n(1.25, 0.9)}, {break_even_n(1.25, 1.0)}"))

# ---- 3 prefix_index ----
A = B(1500, 3000, 4000, 50)
t("3 one (key, cumulative tokens) per block", lambda: (
    [c for _, c in prefix_index(A)] == [1500, 4500, 8500, 8550] and all(isinstance(k, str) for k, _ in prefix_index(A)),
    str(prefix_index(A))))
t("3 same blocks -> same keys", lambda: (len(prefix_index(A)) == 4 and prefix_index(A) == prefix_index(B(1500, 3000, 4000, 50)), ""))
t("3 changing block 2 keeps keys 0-1 and changes keys 2-3", lambda: (
    (lambda a, b: a[:2] == b[:2] and a[2][0] != b[2][0] and a[3][0] != b[3][0])(
        prefix_index(A), prefix_index(B(1500, 3000, 4000, 50, texts=["block-0", "block-1", "CHANGED", "block-3"]))), ""))
t("3 block boundaries are part of the key: ['ab','c'] != ['a','bc']", lambda: (
    prefix_index(B(1, 1, texts=["ab", "c"]))[1][0] != prefix_index(B(1, 1, texts=["a", "bc"]))[1][0], ""))


# ---- 4 PromptCache.send ----
def rag(ts, ts_in_system=True):
    """The layout from the teaching question: tools | system (+timestamp) | retrieved chunks | question."""
    stamp = f"Current time: 2026-12-02 {ts}\n"
    system = (stamp if ts_in_system else "") + "RULES"
    question = ("" if ts_in_system else stamp) + "What was Orlis Foods' FY2024 net income?"
    return [{"text": "TOOLS", "tokens": 1500}, {"text": system, "tokens": 3012 if ts_in_system else 3000},
            {"text": "CHUNKS-" + ts, "tokens": 4000}, {"text": question, "tokens": 50 if ts_in_system else 62}]


def q_a():
    c = PromptCache()
    return c.send(rag("14:03:11"), [1], now=0), c.send(rag("14:05:11"), [1], now=120)


def q_b():
    c = PromptCache()
    return c.send(rag("14:03:11", False), [1], now=0), c.send(rag("14:05:11", False), [1], now=120)


def q_two_bp():
    c = PromptCache()
    return c.send(rag("14:03:11"), [0, 1], now=0), c.send(rag("14:05:11"), [0, 1], now=120)


def at_times(times, ttl="5m"):
    c = PromptCache()
    return [c.send(B(5000, 100), [0], now=s, ttl=ttl)["cache_read_input_tokens"] for s in times]


t("4 first request: writes through the breakpoint, rest is input", lambda: (q_a()[0] == U(inp=4050, write=4512), str(q_a()[0])))
t("4 question (a): timestamp above the only breakpoint -> 0 read, full rewrite", lambda: (
    q_a()[1] == U(inp=4050, write=4512, read=0), str(q_a()[1])))
t("4 question (b): timestamp moved below the breakpoint -> 4500 read", lambda: (
    q_b()[1] == U(inp=4062, write=0, read=4500), str(q_b()[1])))
t("4 a second breakpoint on the tools saves the tools: read 1500, write 3012", lambda: (
    q_two_bp()[1] == U(inp=4050, write=3012, read=1500), str(q_two_bp()[1])))
t("4 5m TTL: alive at 299 s, gone at 300 s", lambda: (
    at_times([0, 299]) == [0, 5000] and at_times([0, 300]) == [0, 0], f"{at_times([0, 299])} {at_times([0, 300])}"))
t("4 every read refreshes the timer: 0, 200, 400, 600, 800 s all hit after the first", lambda: (
    at_times([0, 200, 400, 600, 800]) == [0, 5000, 5000, 5000, 5000], str(at_times([0, 200, 400, 600, 800]))))
t("4 7-minute gaps: 5m never hits, 1h always hits", lambda: (
    at_times([0, 420, 840, 1260]) == [0, 0, 0, 0] and at_times([0, 420, 840, 1260], "1h") == [0, 5000, 5000, 5000],
    f"{at_times([0, 420, 840, 1260])} {at_times([0, 420, 840, 1260], '1h')}"))


def short_prefix():
    c = PromptCache()
    return c.send(B(400, 50), [0], now=0), c.send(B(400, 50), [0], now=10)


t("4 prefix below 512 tokens: silently not cached, all input, both times", lambda: (
    short_prefix() == (U(inp=450), U(inp=450)), str(short_prefix())))


def growing():
    c = PromptCache()
    sys_ = {"text": "SYSTEM", "tokens": 2000}
    turn = lambda k: [sys_] + [{"text": f"msg-{i}", "tokens": 100} for i in range(k)]  # noqa: E731
    r1 = c.send(turn(1), [0, 1], now=0)
    r2 = c.send(turn(3), [0, 3], now=20)   # moving breakpoint on the newest message
    return r1, r2


t("4 agent loop, moving breakpoint: turn 2 reads turn 1's whole prompt, writes only the new part", lambda: (
    growing() == (U(inp=0, write=2100), U(inp=0, write=200, read=2100)), str(growing())))


def lookback(bp):
    c = PromptCache()
    base = [{"text": "SYSTEM", "tokens": 600}]
    c.send(base, [0], now=0)
    more = base + [{"text": f"m{i}", "tokens": 1} for i in range(1, bp + 1)]
    return c.send(more, [bp], now=5)["cache_read_input_tokens"]


t("4 20-position lookback: entry at 0 found from breakpoint 19, not from breakpoint 20", lambda: (
    lookback(19) == 600 and lookback(20) == 0, f"bp19 read {lookback(19)}, bp20 read {lookback(20)}"))
t("4 the three usage fields always add up to the whole prompt", lambda: (
    all(sum(u.values()) == sum(b["tokens"] for b in blocks) for u, blocks in
        [(q_a()[1], rag("x")), (q_b()[1], rag("x", False)), (q_two_bp()[1], rag("x"))]), ""))

# ---- 5 first_divergence ----
P = B(1, 1, 1, texts=["TOOLS", "SYSTEM rules", "user: hi"])
t("5 identical -> None; a changed first block -> (0, 0)", lambda: (
    first_divergence(P, P) is None and first_divergence(P, B(1, texts=["X"]) + P[1:]) == (0, 0), str(first_divergence(P, P))))
t("5 append-only (new turns after) -> None", lambda: (
    first_divergence(P, P + B(1, texts=["assistant: hello"])) is None and first_divergence(P, P[:1]) is not None, ""))
t("5 changed character -> (block, char offset)", lambda: (
    first_divergence(P, B(1, 1, 1, texts=["TOOLS", "SYSTEM Rules", "user: hi"])) == (1, 7),
    str(first_divergence(P, B(1, 1, 1, texts=["TOOLS", "SYSTEM Rules", "user: hi"])))))
t("5 one text extends the other -> offset = shorter length", lambda: (
    first_divergence(P, B(1, 1, 1, texts=["TOOLS!", "SYSTEM rules", "user: hi"])) == (0, 5), ""))
t("5 history cut (fewer blocks) -> (len(cur), 0)", lambda: (first_divergence(P, P[:2]) == (2, 0), str(first_divergence(P, P[:2]))))
t("5 oldest turn dropped (sliding window) -> breaks at the first message", lambda: (
    first_divergence(P + B(1, texts=["a: x"]), [P[0], P[1], {"text": "a: x", "tokens": 1}]) == (2, 0),
    str(first_divergence(P + B(1, texts=["a: x"]), [P[0], P[1], {"text": "a: x", "tokens": 1}]))))

# ---- 6 lint_prefix ----
L = [{"text": "TOOLS", "tokens": 1500}, {"text": "Current time: 14:03:11. Rules...", "tokens": 3012},
     {"text": "trace 3f2b9c1e-8a4d-4e2f-9b1c-2d3e4f5a6b7c at 09:12:44", "tokens": 4000}]
t("6 timestamp above the breakpoint is flagged", lambda: (lint_prefix(L, [1]) == [(1, "timestamp")], str(lint_prefix(L, [1]))))
t("6 everything below the last breakpoint is ignored", lambda: (lint_prefix(L, [0]) == [], str(lint_prefix(L, [0]))))
t("6 uuid and timestamp in one block -> both, sorted", lambda: (
    lint_prefix(L, [2]) == [(1, "timestamp"), (2, "timestamp"), (2, "uuid")], str(lint_prefix(L, [2]))))
t("6 prefix under the minimum -> below_minimum at the last breakpoint", lambda: (
    lint_prefix(B(300, 100), [1]) == [(1, "below_minimum")], str(lint_prefix(B(300, 100), [1]))))
t("6 no breakpoints -> []", lambda: (lint_prefix(L, []) == [], str(lint_prefix(L, []))))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
