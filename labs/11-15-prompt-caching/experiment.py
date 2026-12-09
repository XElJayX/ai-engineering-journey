# Lesson 11/15 Use It: does your cache model predict what a real inference server does?
# Lesson text: phases/11-llm-engineering/15-prompt-caching/docs/en.md
# Ollama (llama3.2) keeps the KV cache of the last prompt and reuses it for the longest token-identical
# prefix: the same mechanism as Anthropic's prompt cache, minus breakpoints and billing.
# Your PromptCache predicts the hits; Ollama's prefill time measures them; your request_cost prices them.
#   python labs/11-15-prompt-caching/experiment.py --check   (no LLM, checks TODOs 7-10)
#   python labs/11-15-prompt-caching/experiment.py --live    (needs Ollama with llama3.2, ~5 min)
import json
import os
import random
import subprocess
import sys
import urllib.request
import uuid

import tiktoken

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_prompt_cache import PromptCache, request_cost, lint_prefix, first_divergence  # noqa: E402

URL = "http://localhost:11434/api/chat"
ENC = tiktoken.get_encoding("o200k_base")   # Claude's tokenizer is private; o200k is close enough for counts
TIMES = [0, 30, 60, 90, 120]                # five requests, 30 s apart (well inside a 5-minute TTL)
BREAKPOINTS = [1]                           # cache_control on the docs block: [system, docs, question]

# ---------------------------------------------------------------------------
# Given: a RAG prompt over 12 fictional 10-K chunks, in three layouts
# ---------------------------------------------------------------------------
COS = ["Orlis Foods", "Bramwell Steel", "Kestrel Bio", "Tavora Retail", "Quenby Freight", "Marlo Energy",
       "Sutter Pharma", "Ilex Software", "Corvan Mining", "Pellan Media", "Wexford Air", "Danto Paper"]


def chunk(company, seed):
    r = random.Random(seed)
    lines = [f"[{company} 10-K FY2024, Item 7 MD&A]"]
    for k in range(14):
        lines.append(f"{company} reported segment {k} revenue of ${r.randint(100, 999)}.{r.randint(0, 9)} million, "
                     f"up {r.randint(1, 30)}% year over year, driven by pricing and volume in region {r.randint(1, 9)}.")
    lines.append(f"{company} FY2024 net income was ${r.randint(50, 900)}.{r.randint(0, 9)} million.")
    return "\n".join(lines)


CHUNKS = [chunk(c, i) for i, c in enumerate(COS)]
RULES = ("You are a financial analyst. Answer only from the filings below. Reply with one number and the "
         "company name. If the filings do not contain the answer, say NOT FOUND.")
QUESTION = "What was Kestrel Bio's FY2024 net income?"
LAYOUTS = {
    "A": "timestamp at the top of the system prompt",
    "B": "timestamp moved into the user message",
    "C": "like B, but the retriever returns the same 12 chunks in a different order each time",
}


def build(layout, t, nonce):
    """Return the 3 prompt parts [system, docs, question] for a request sent t seconds into the run."""
    stamp = f"Current time: 2026-12-06 14:{(t // 60) % 60:02d}:{t % 60:02d}"
    chunks = CHUNKS[:]
    if layout == "C":
        random.Random(t).shuffle(chunks)
    head = f"[run {nonce}]\n"     # fresh per run so Ollama can't reuse a prefix from an earlier run
    if layout == "A":
        system, question = head + stamp + "\n" + RULES, QUESTION
    else:
        system, question = head + RULES, stamp + "\n" + QUESTION
    return [system, "\n\n".join(chunks), question]


def ollama(parts):
    """One llama3.2 call. Returns (prefill_ms, answer). prompt_eval_count is NOT reduced by Ollama's cache, so
    the prefill TIME is the only signal of a hit."""
    msgs = [{"role": "system", "content": parts[0] + "\n\n" + parts[1]}, {"role": "user", "content": parts[2]}]
    body = json.dumps({"model": "llama3.2", "messages": msgs, "stream": False,
                       "options": {"num_ctx": 8192, "temperature": 0, "num_predict": 20}}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return r["prompt_eval_duration"] / 1e6, r["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Your TODOs (glue around your my_prompt_cache.py; no new algorithm)
# ---------------------------------------------------------------------------
def blocks_for(parts):
    # TODO 7: turn the prompt parts into the block shape your PromptCache uses:
    #   [{"text": part, "tokens": <o200k token count of part>}, ...]   (use ENC)
    result = []
    for part in parts:
        result.append({"text": part, "tokens": len(ENC.encode(part))})
    return result


def simulate(requests, times, breakpoints=BREAKPOINTS):
    # TODO 8: send every request (a list of blocks) through ONE fresh PromptCache, request i at times[i].
    #   Return the list of usage dicts, in order.
    cache = PromptCache()
    result = []
    for request, time in zip(requests,times):
        result.append(cache.send(request,breakpoints, now=time))
    return result

def daily_bill(usage, model, requests_per_day=10_000, output_tokens=20):
    # TODO 9: dollars per day if every request of the day looks like `usage`
    #   (steady traffic: one request every ~9 s keeps a 5m cache warm all day). Use your request_cost.
    cost = request_cost(usage,model,output_tokens=output_tokens)
    return cost * requests_per_day


def company_header(companies):
    # TODO 10 (only after the --live run shows you Part 3): this is how a teammate builds the header
    #   line that goes at the very top of the system prompt. Make it give the same text in every process,
    #   without changing which companies it lists.
    return "Covered companies: " + ", ".join(sorted(set(companies)))


# ---------------------------------------------------------------------------
# Self-checks (synthetic data, so they don't give away the live numbers)
# ---------------------------------------------------------------------------
def check():
    ok = []

    def t(name, cond, detail=""):
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"   ({detail})"))

    try:
        b = blocks_for(["hello world", "", "The quick brown fox"])
        t("7 blocks_for shape and counts", b == [{"text": "hello world", "tokens": 2}, {"text": "", "tokens": 0},
                                                {"text": "The quick brown fox", "tokens": 4}], b)
        reqs = [[{"text": "S", "tokens": 50}, {"text": "D", "tokens": 1000}, {"text": f"q{i}", "tokens": 10}]
                for i in range(3)]
        u = simulate(reqs, [0, 10, 400])
        t("8 simulate: write, hit, then expired after 400 s",
          [x["cache_read_input_tokens"] for x in u] == [0, 1050, 0] and u[0]["cache_creation_input_tokens"] == 1050,
          u)
        t("8 simulate uses a fresh cache every call", simulate(reqs[:1], [0])[0]["cache_read_input_tokens"] == 0, "")
        usage = {"input_tokens": 1000, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        got = daily_bill(usage, "claude-sonnet-5-5", requests_per_day=1000, output_tokens=0)
        t("9 daily_bill: 1000 req x 1000 uncached tokens on Sonnet 5.5 = $2.00", got is not None and abs(got - 2.0) < 1e-9,
          got)
        got = daily_bill(usage, "claude-sonnet-5-5", requests_per_day=1000, output_tokens=100)
        t("9 daily_bill counts output tokens", got is not None and abs(got - 3.0) < 1e-9, got)
    except Exception as e:  # unfinished TODOs return None
        t("TODOs 7-9 run without crashing", False, f"{type(e).__name__}: {e}")
    print(f"\n{sum(ok)}/{len(ok)} checks passed")


# ---------------------------------------------------------------------------
# The live run
# ---------------------------------------------------------------------------
def live():
    print("Part 1+2: five requests per layout. predicted = your PromptCache; measured = Ollama prefill\n")
    for name, desc in LAYOUTS.items():
        nonce = uuid.uuid4().hex[:8]
        parts = [build(name, t, nonce) for t in TIMES]
        reqs = [blocks_for(p) for p in parts]
        usages = simulate(reqs, TIMES)
        print(f"Layout {name}: {desc}")
        print(f"  blocks (tokens) {[b['tokens'] for b in reqs[0]]}   lint {lint_prefix(reqs[0], BREAKPOINTS)}   "
              f"first_divergence(req1, req2) {first_divergence(reqs[0], reqs[1])}")
        for i, (p, u) in enumerate(zip(parts, usages)):
            ms, ans = ollama(p)
            print(f"  req{i + 1}  predicted read {u['cache_read_input_tokens']:>5}  measured prefill {ms:>8.0f} ms"
                  f"   {ans[:45]!r}")
        whole = sum(b["tokens"] for b in reqs[1])
        nocache = {"input_tokens": whole, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        m = "claude-sonnet-5-5"
        print(f"  Sonnet 5.5, 10k req/day: with cache_control ${daily_bill(usages[1], m):.2f}/day,"
              f" without ${daily_bill(nocache, m):.2f}/day\n")

    print("Part 3: the teammate's company_header, built in 3 separate Python processes")
    code = (f"import sys; sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r}); "
            f"from experiment import company_header, COS; print(company_header(COS[:6]))")
    outs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout.strip()
            for _ in range(3)]
    for o in outs:
        print("  " + o)
    blocks = [[{"text": o, "tokens": 30}] for o in outs]
    print(f"  first_divergence(process1, process2) {first_divergence(blocks[0], blocks[1])}"
          f"   lint {lint_prefix(blocks[0], [0], min_tokens=0)}")


if __name__ == "__main__":
    if "--live" in sys.argv:
        live()
    else:
        check()
