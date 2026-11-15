# Lesson 11/11 "Use it": YOUR cost calculator, caches, limiter and breaker against llama3.2 (Ollama) and BGE-small.
# Run: python labs/11-11-caching-cost/experiment.py      (needs Ollama + llama3.2 and sentence-transformers; ~3 min)
#   A. Prefix cache: Ollama keeps the KV cache of the last prompt. A ~1,800-token system prompt with 10 questions, laid out
#      3 ways: stable prefix / a timestamp at the START / the same timestamp at the END. Prefill time + YOUR cost_usd.
#   B. YOUR exact cache in front of the 11/10 eval: run v1 twice, then v2 with YOUR key vs a key on the user message only.
#   C. YOUR semantic cache with real BGE-small embeddings: 12 cached questions, 48 incoming (paraphrases vs near-misses
#      that differ only in year / company / metric). Threshold sweep, then YOUR scope key.
#   D. A runaway agent loop (no max_iters) for 1 simulated hour: unprotected vs YOUR token bucket + budget breaker.
#   E. The monthly bill at 100K requests/day, one optimization layer at a time (YOUR cost_usd).
import json
import os
import re
import sys
import time
import urllib.request
import uuid

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from my_cache import ExactCache, SemanticCache, TokenBucket, budget_action, cost_usd  # noqa: E402

# your 11/10 eval (cases, prompts v1/v2, exact grader). Both labs have an experiment.py, so load it under its own name.
EVAL_DIR = os.path.join(HERE, "..", "11-10-evaluation")
sys.path.insert(1, EVAL_DIR)   # for its `from my_evals import ...`
_spec = importlib.util.spec_from_file_location("eval_11_10", os.path.join(EVAL_DIR, "experiment.py"))
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

MODEL = "llama3.2"
URL = "http://localhost:11434/api/chat"
CALLS = {"n": 0}


def chat(messages, num_predict=60):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_ctx": 4096, "num_predict": num_predict}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        out = json.loads(r.read())
    CALLS["n"] += 1
    return {"text": out["message"]["content"].strip(), "in": out.get("prompt_eval_count", 0),
            "out": out.get("eval_count", 0), "prefill_ms": out.get("prompt_eval_duration", 0) / 1e6}


# ---------------------------------------------------------------------------
# A. Prefix caching
# ---------------------------------------------------------------------------
def big_system_prompt():
    rules = ("You are a financial analyst assistant for an investment research team. Answer ONLY from the filings "
             "below. Quote the figure with its units and fiscal year. If the filings do not contain the answer, say "
             "you don't know. Never estimate, never use outside knowledge, and keep answers under two sentences.")
    filings = [ev.excerpt(co) for co in ev.COMPANIES]
    extra = []
    for i in range(40):   # pad with realistic boilerplate so the prefix is ~1,800 tokens, like a real RAG prompt
        extra.append(f"Note {i + 1}: Segment disclosures follow ASC 280; figures are audited; fiscal year ends December 31; "
                     f"restatements, if any, are disclosed in the notes to the consolidated financial statements.")
    return rules + "\n\n" + "\n\n".join(filings) + "\n\n" + "\n".join(extra)


QUESTIONS_A = [c["question"] for c in ev.build_cases() if c["category"] in ("lookup", "prior-year lookup")][:10]


RUN = uuid.uuid4().hex[:8]    # a fresh id per run, so nothing is cached from a previous run of this script


def layout(kind, system, q, i):
    stamp = f"Request time: {time.strftime('%Y-%m-%dT%H:%M:%S')}, request id {RUN}-{i}."
    if kind == "stable prefix":
        return [{"role": "system", "content": system}, {"role": "user", "content": q}]
    if kind == "timestamp at START":
        return [{"role": "system", "content": stamp + "\n" + system}, {"role": "user", "content": q}]
    return [{"role": "system", "content": system}, {"role": "user", "content": stamp + "\n" + q}]


def section_a():
    print("== A. Prefix cache: the same ~1,800-token system prompt, 10 questions, 3 layouts ==")
    system = f"Knowledge base build {RUN}.\n" + big_system_prompt()
    res = {}
    cold_ref = None
    for kind in ("timestamp at START", "stable prefix", "timestamp at END"):
        rows = [chat(layout(kind, system, q, i)) for i, q in enumerate(QUESTIONS_A)]
        ms = [r["prefill_ms"] for r in rows]
        if cold_ref is None:
            cold_ref = ms[0]                       # a true cold prefill of this prompt
        reused = sum(m < 0.25 * cold_ref for m in ms)
        res[kind] = {"rows": rows, "hits": reused}
        print(f"   {kind:<19} prefill: call 1 {ms[0]:6.0f} ms   calls 2-10 avg {sum(ms[1:]) / 9:6.0f} ms   "
              f"prefix reused on {reused}/10 calls")
    print("   (Ollama keeps recent prompts' KV caches, so 'timestamp at END' reuses the prefix the stable run left behind)")
    rows = res["stable prefix"]["rows"]
    tok_in = sum(r["in"] for r in rows) / len(rows)
    tok_out = sum(r["out"] for r in rows) / len(rows)
    q_tokens = 40   # roughly: question + chat-template tokens; the rest is the shared system prompt
    sys_tokens = max(0, round(tok_in) - q_tokens)
    print(f"   avg request: {tok_in:.0f} input tokens (~{sys_tokens} shared prefix), {tok_out:.0f} output tokens")
    for kind, r in res.items():
        cached = round(sys_tokens * r["hits"] / 10)        # average cached share per request
        per_1k = 1000 * cost_usd("frontier", round(tok_in), round(tok_out), cached_tokens=cached)
        print(f"   {kind:<19} billed like a frontier API with prefix caching: ${per_1k:.2f} per 1K requests")
    return {"in": round(tok_in), "out": round(tok_out), "prefix": sys_tokens}


# ---------------------------------------------------------------------------
# B. Exact cache in front of the 11/10 eval
# ---------------------------------------------------------------------------
def messages_for(case, system):
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Excerpt:\n{ev.excerpt(case['company'])}\n\nQuestion: {case['question']}"}]


def cached_run(cases, system, cache, keyfn, clock):
    scores, calls = [], 0
    t0 = time.time()
    for c in cases:
        msgs = messages_for(c, system)
        k = keyfn(msgs)
        out = cache.get(k, now=clock[0])
        if out is None:
            out = chat(msgs, num_predict=80)["text"]
            calls += 1
            cache.put(k, out, now=clock[0])
        clock[0] += 1
        scores.append(ev.exact_grade(c, out))
    return sum(scores), calls, time.time() - t0


def section_b():
    print("\n== B. YOUR exact cache in front of the 11/10 eval (30 cases, temperature 0) ==")
    cases = ev.build_cases()
    good, bad = ExactCache(), ExactCache()
    good_key = lambda m: ExactCache.key(MODEL, m, temperature=0)                    # noqa: E731
    bad_key = lambda m: ExactCache.key(MODEL, [m[-1]], temperature=0)               # noqa: E731  user message only
    clock = [0.0]
    for label, system in (("v1, run 1", ev.V1), ("v1, run 2", ev.V1), ("v2", ev.V2)):
        s, calls, secs = cached_run(cases, system, good, good_key, clock)
        print(f"   key = YOUR full-request key    {label:<10} score {s:>2}/30   model calls {calls:>2}   {secs:5.1f} s")
    for label, system in (("v1", ev.V1), ("v2", ev.V2)):
        s, calls, secs = cached_run(cases, system, bad, bad_key, clock)
        print(f"   key = user message only       {label:<10} score {s:>2}/30   model calls {calls:>2}   {secs:5.1f} s")
    print(f"   YOUR cache stats (full key): hits {good.hits}  misses {good.misses}")


# ---------------------------------------------------------------------------
# C. Semantic cache with BGE-small
# ---------------------------------------------------------------------------
PARA = {"revenue": "How much did {co} bring in as total sales during FY{yy}?",
        "net income": "What profit did {co} book for the {y} fiscal year?"}
METRIC_WORDS = {"revenue": r"revenue|sales|bring in|top line", "net income": r"net income|profit|earn",
                "R&D spending": r"r&d|research"}
LOOKALIKE = {"Halcyon Robotics": "Halcyon Marine", "Vantor Biotech": "Vantor Pharma", "Kestrel Freight": "Kestrel Airlines",
             "Orlis Foods": "Orlis Beverages", "Brightmere Energy": "Brightmere Mining", "Quillon Software": "Quillon Hardware"}


def seed_q(co, metric, y):
    return f"What was {co}'s {metric} in fiscal {y}?"


def scope_key(q):
    # exact-match fields: the FULL company name (a lookalike is a different company), the fiscal year, the metric
    s = q.lower()
    co = next((c for c in ev.COMPANIES if c.lower() in s), None)
    m = re.search(r"(?:fiscal|fy)\s*'?(\d{2,4})\b|\b(20\d\d)\b", s)
    year = None
    if m:
        y = m.group(1) or m.group(2)
        year = int(y) if len(y) == 4 else 2000 + int(y)
    metric = next((k for k, pat in METRIC_WORDS.items() if re.search(pat, s)), None)
    return (co, year, metric)


def section_c():
    print("\n== C. YOUR semantic cache, real embeddings (BGE-small): 12 cached, 48 incoming ==")
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("BAAI/bge-small-en-v1.5")
    memo = {}

    def embed(text):
        if text not in memo:
            memo[text] = st.encode(text).tolist()
        return memo[text]

    # cached: FY2024 revenue and net income for 6 companies. Incoming: a paraphrase of each (a hit is RIGHT), and
    # 3 near-misses of each that are NOT cached (any hit serves a WRONG answer): FY2023 / a lookalike company / R&D.
    seeds, incoming = [], []
    for co in ev.COMPANIES:
        for metric in ("revenue", "net income"):
            ans = ev.COMPANIES[co][metric][1]
            seeds.append((seed_q(co, metric, 2024), ans))
            incoming.append(("paraphrase", PARA[metric].format(co=co, y=2024, yy=24), ans))
            incoming.append(("other year", seed_q(co, metric, 2023), None))
            incoming.append(("lookalike company", seed_q(LOOKALIKE[co], metric, 2024), None))
            incoming.append(("other metric", seed_q(co, "R&D spending", 2024) if metric == "revenue"
                             else f"What was {co}'s R&D spending in fiscal 2024, in total?", None))

    def evaluate(threshold, scope_fn=None):
        c = SemanticCache(embed, threshold=threshold, scope_fn=scope_fn)
        for q, a in seeds:
            c.put(q, a)
        tally = {}
        for kind, q, ans in incoming:
            r = c.get(q)
            t = tally.setdefault(kind, {"right": 0, "wrong": 0})
            if r is not None:
                t["right" if ans is not None and r[0] == ans else "wrong"] += 1
        return tally

    nearest = SemanticCache(embed, threshold=-1.0)
    for q, a in seeds:
        nearest.put(q, a)
    sims = {}
    for kind, q, _ in incoming:
        sims.setdefault(kind, []).append(nearest.get(q)[1])
    print("   cosine to the most similar cached question:  " + "   ".join(f"{k} {min(v):.3f}-{max(v):.3f}" for k, v in sims.items()))
    print(f"   {'threshold':<11}{'paraphrase: right / WRONG':>27}{'near-miss served a WRONG answer':>34}")
    for th in (0.80, 0.85, 0.90, 0.95, 0.98):
        t = evaluate(th)
        wrong = sum(t[k]["wrong"] for k in ("other year", "lookalike company", "other metric"))
        print(f"   {th:<11.2f}{t['paraphrase']['right']:>19} / {t['paraphrase']['wrong']:<2} of 12{wrong:>26}/36   "
              f"(year {t['other year']['wrong']}, lookalike {t['lookalike company']['wrong']}, metric {t['other metric']['wrong']})")
    t = evaluate(0.80, scope_fn=scope_key)
    wrong = sum(t[k]["wrong"] for k in ("other year", "lookalike company", "other metric"))
    print(f"   0.80 + YOUR scope (company, year, metric): paraphrase right {t['paraphrase']['right']}/12, wrong {t['paraphrase']['wrong']}   "
          f"near-miss wrong {wrong}/36")
    print(f"      scope of {incoming[0][1]!r} = {scope_key(incoming[0][1])}")
    return t["paraphrase"]["right"] / 12


# ---------------------------------------------------------------------------
# D. Runaway agent: no max_iters, context grows every step
# ---------------------------------------------------------------------------
def section_d():
    print("\n== D. A runaway agent loop for 1 simulated hour (frontier prices, one call every 2 s) ==")
    budget = 5.00

    def step_tokens(i):
        return 2000 + 400 * min(i, 20), 150      # context grows with each tool result, capped by truncation at ~10K

    spent, calls, i = 0.0, 0, 0
    for now in range(0, 3600, 2):
        tin, tout = step_tokens(i)
        spent += cost_usd("frontier", tin, tout)
        calls += 1
        i += 1
    print(f"   unprotected:             {calls:>5} calls   ${spent:7.2f} in one hour  (daily budget ${budget:.2f})")

    bucket = TokenBucket(capacity=60_000, refill_per_sec=500, now=0)
    spent, calls, denied, i, events, model = 0.0, 0, 0, 0, [], "frontier"
    last = "ok"
    for now in range(0, 3600, 2):
        action = budget_action(spent, budget)
        if action != last:
            events.append(f"{action} at {now // 60} min (${spent:.2f})")
            last = action
        if action == "stop":
            denied += 1
            continue
        model = "mini" if action == "throttle" else "frontier"
        tin, tout = step_tokens(i)
        if not bucket.allow(tin + tout, now=now):
            denied += 1
            continue
        spent += cost_usd(model, tin, tout)
        calls += 1
        i += 1
    print(f"   YOUR bucket + breaker:   {calls:>5} calls   ${spent:7.2f}   denied {denied}   events: " + "; ".join(events))

    b = TokenBucket(capacity=60_000, refill_per_sec=500, now=0)
    burst = [b.allow(2500, now=0) for _ in range(8)]
    print(f"   a normal user's burst of 8 requests (2,500 tokens each) at once: allowed {sum(burst)}/8")


# ---------------------------------------------------------------------------
# E. The monthly bill
# ---------------------------------------------------------------------------
def section_e(tok, sem_hit_rate):
    print("\n== E. Monthly bill at 100K requests/day, measured request size, one layer at a time ==")
    n = 100_000 * 30
    tin, tout, prefix = tok["in"], tok["out"], tok["prefix"]
    base = n * cost_usd("frontier", tin, tout)
    rows = [("frontier, no caching", base)]
    pc = n * cost_usd("frontier", tin, tout, cached_tokens=prefix)
    rows.append(("+ prefix caching (stable prefix)", pc))
    hit = 0.30 * sem_hit_rate      # assume 30% of traffic is a repeat/paraphrase; your scoped cache catches this share
    rows.append((f"+ scoped semantic cache ({hit:.0%} of calls skipped)", pc * (1 - hit)))
    routed = (1 - hit) * n * (0.6 * cost_usd("mini", tin, tout, cached_tokens=prefix) + 0.4 * cost_usd("frontier", tin, tout, cached_tokens=prefix))
    rows.append(("+ route 60% of the rest to mini", routed))
    for label, v in rows:
        print(f"   {label:<48} ${v:>9,.0f}/month   ({v / base:5.1%} of the original)")


def main():
    t0 = time.time()
    tok = section_a()
    section_b()
    sem = section_c()
    section_d()
    section_e(tok, sem)
    print(f"\ntotal model calls {CALLS['n']}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
