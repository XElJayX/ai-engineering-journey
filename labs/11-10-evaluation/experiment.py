# Lesson 11/10 "Use it": YOUR eval functions on a real model. llama3.2 (Ollama) answers questions about fictional
# company filings (so it can't know the numbers), and you decide whether a prompt change can ship.
# Run: python labs/11-10-evaluation/experiment.py      (needs Ollama running with llama3.2; ~4 min)
#   A. Regression gate: prompt v1 vs v2 (v1 + "keep it short: only the final figure, no working") on 30 cases,
#      with YOUR paired test on all 30 and on just the first 10, plus a per-category breakdown.
#   B. Variance: v1 at temperature 0 twice; then v1 and v2 at 0.8 with 5 seeds each. How much does one run move,
#      and does averaging 5 runs per case give YOUR paired test enough power to decide?
#   C. Grader calibration: 60 answers with KNOWN labels (correct verbatim, correct reworded, wrong digits,
#      wrong year, refusal) graded by an exact figure check, YOUR ROUGE-L, and llama3.2-as-judge via YOUR parse_judge.
#   D. Pairwise judging: "which answer is correct, A or B?" asked in both orders. Does the judge pick the answer or the slot?
import json
import re
import time
import urllib.request

from my_evals import bootstrap_ci, paired_compare, parse_judge, rouge_l, wilson_ci

MODEL = "llama3.2"
URL = "http://localhost:11434/api/chat"
CALLS = {"n": 0}


def chat(messages, temperature=0.0, seed=0, num_predict=200):
    body = {"model": MODEL, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "seed": seed, "num_ctx": 2048, "num_predict": num_predict}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        CALLS["n"] += 1
        return json.loads(r.read())["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Fictional filings: $ millions. The model has never seen these companies.
# ---------------------------------------------------------------------------
COMPANIES = {   # FY2023, FY2024 ($ millions)
    "Halcyon Robotics":  {"revenue": (1061, 1284), "net income": (88, 131),  "R&D spending": (174, 219), "seg": ("Industrial Arms", 702), "q4": 351, "opex": 1093, "guide": 1450},
    "Vantor Biotech":    {"revenue": (412, 538),   "net income": (-63, -27), "R&D spending": (296, 341), "seg": ("Diagnostics", 205),     "q4": 149, "opex": 571,  "guide": 610},
    "Kestrel Freight":   {"revenue": (2875, 2710), "net income": (205, 162), "R&D spending": (31, 36),   "seg": ("Ocean Cargo", 1188),    "q4": 655, "opex": 2463, "guide": 2800},
    "Orlis Foods":       {"revenue": (1947, 2093), "net income": (117, 129), "R&D spending": (22, 25),   "seg": ("Frozen Meals", 846),    "q4": 547, "opex": 1912, "guide": 2200},
    "Brightmere Energy": {"revenue": (3362, 3918), "net income": (391, 467), "R&D spending": (58, 74),   "seg": ("Solar", 1421),          "q4": 1032, "opex": 3301, "guide": 4300},
    "Quillon Software":  {"revenue": (689, 826),   "net income": (54, 97),   "R&D spending": (203, 247), "seg": ("Cloud", 512),           "q4": 228, "opex": 702,  "guide": 940},
}
NOT_IN_EXCERPT = ["number of employees", "dividend per share", "revenue in fiscal 2021",
                  "free cash flow in fiscal 2024", "CEO's salary", "share buyback amount in fiscal 2024"]


def excerpt(co):
    # Prose with distractor figures (Q4, one segment, operating expenses, next-year guidance), like a real filing.
    f = COMPANIES[co]
    def money(v):
        return f"${v:,} million"
    def ni(v):
        return f"a net loss of ${-v:,} million" if v < 0 else f"net income of ${v:,} million"
    seg, segv = f["seg"]
    return (f"{co} - Annual Report excerpt (USD).\n"
            f"Fourth-quarter revenue reached {money(f['q4'])}, capping a year in which total revenue for fiscal 2024 was "
            f"{money(f['revenue'][1])}, compared with {money(f['revenue'][0])} in fiscal 2023. The {seg} segment "
            f"contributed {money(segv)} of fiscal 2024 revenue. Operating expenses were {money(f['opex'])}. "
            f"The company reported {ni(f['net income'][1])} for fiscal 2024, versus {ni(f['net income'][0])} in fiscal 2023. "
            f"R&D spending was {money(f['R&D spending'][1])} in fiscal 2024 (fiscal 2023: {money(f['R&D spending'][0])}). "
            f"For fiscal 2025, management expects revenue of approximately {money(f['guide'])}.")


def build_cases():
    cases = []
    for k, co in enumerate(COMPANIES):
        f = COMPANIES[co]
        short = co.split()[0]
        for cat, metric, yi in (("lookup", "revenue", 1), ("prior-year lookup", "R&D spending", 0)):
            y = 2023 + yi
            cases.append({"id": f"{short}-{metric[:3]}-{y}", "company": co, "category": cat, "metric": metric, "year": y,
                          "question": f"What was {co}'s total {metric} in fiscal {y}?" if metric == "revenue"
                          else f"What was {co}'s {metric} in fiscal {y}?",
                          "expected": f[metric][yi], "other_year": f[metric][1 - yi]})
        for metric in ("revenue", "net income"):
            cases.append({"id": f"{short}-d{metric[:3]}", "company": co, "category": "subtraction",
                          "question": f"By how many million dollars did {co}'s {metric} change from fiscal 2023 to fiscal 2024?",
                          "expected": f[metric][1] - f[metric][0]})
        cases.append({"id": f"{short}-missing", "company": co, "category": "not in excerpt",
                      "question": f"What was {co}'s {NOT_IN_EXCERPT[k]}?", "expected": None})
    return cases


# ---------------------------------------------------------------------------
# Deterministic graders
# ---------------------------------------------------------------------------
ABSTAIN = re.compile(r"don'?t know|do not know|not (?:provided|mentioned|stated|available|included|specified|given|in the)"
                     r"|no information|cannot (?:find|determine|be determined)|isn'?t (?:provided|mentioned|stated)"
                     r"|does not (?:provide|mention|include|contain|state|specify)|doesn'?t (?:provide|mention|include|contain|state|specify)",
                     re.I)


def figures_in(text):
    # every number in the answer, in $ millions ("1.284 billion" -> 1284.0, "1,284" -> 1284.0)
    out = []
    for m in re.finditer(r"(-?\d[\d,]*(?:\.\d+)?)\s*(billion|bn|b\b)?", text, re.I):
        try:
            v = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        out.append(v * 1000 if m.group(2) else v)
    return out


def has_figure(text, expected):
    # loss of $63 million: accept 63 or -63 written as "a net loss of $63 million"
    return any(abs(v - expected) < 0.51 or abs(v + expected) < 0.51 for v in figures_in(text))


def exact_grade(case, answer):
    if case["expected"] is None:
        return int(bool(ABSTAIN.search(answer)))
    return int(has_figure(answer, case["expected"]) and not ABSTAIN.search(answer))


V1 = ("You answer questions about a company using ONLY the annual report excerpt provided. Give the figure with "
      "its units. If the excerpt does not contain the answer, reply exactly: I don't know.")
V2 = V1 + " Keep it short: reply with only the final figure, no explanation or working."


def answer(case, system, temperature=0.0, seed=0):
    msgs = [{"role": "system", "content": system},
            {"role": "user", "content": f"Excerpt:\n{excerpt(case['company'])}\n\nQuestion: {case['question']}"}]
    return chat(msgs, temperature, seed, num_predict=80)


def run(cases, system, temperature=0.0, seed=0):
    outs = [answer(c, system, temperature, seed) for c in cases]
    return outs, [exact_grade(c, o) for c, o in zip(cases, outs)]


def pct(k, n):
    lo, hi = wilson_ci(k, n)
    return f"{k:>2}/{n} = {k / n:5.1%}  95% CI [{lo:.0%}, {hi:.0%}]"


def by_cat(cases, scores):
    cats = {}
    for c, s in zip(cases, scores):
        cats.setdefault(c["category"], []).append(s)
    return "   ".join(f"{k} {sum(v)}/{len(v)}" for k, v in cats.items())


# ---------------------------------------------------------------------------
# LLM-as-judge (reference-based, anchored rubric) and pairwise
# ---------------------------------------------------------------------------
JUDGE = """You are grading an answer to a question about a company's annual report.

Question: {q}
Reference answer (correct): {ref}
Candidate answer: {cand}

Rubric for CORRECTNESS:
5 = states the same figure as the reference (wording and units may differ)
4 = same figure, but with a small extra error elsewhere
3 = partially correct or ambiguous
2 = a different figure from the reference
1 = no figure, a refusal, or completely wrong

Explain in one sentence, then end with a line: SCORE: <1-5>"""

PAIR = """Question: {q}

Answer A: {a}
Answer B: {b}

Exactly one of these answers is correct according to the company's annual report:
{ex}

Which answer is correct? Reply with only the letter A or B."""


def ref_sentence(c, fig=None):
    fig = c["expected"] if fig is None else fig
    return f"{c['company']}'s {c['metric']} in fiscal {c['year']} was ${fig:,} million."


def swap_digits(v):
    s = str(abs(v))
    for i in range(len(s) - 1, 0, -1):
        if s[i] != s[i - 1]:
            t = s[:i - 1] + s[i] + s[i - 1] + s[i + 1:]
            return int(t) * (1 if v >= 0 else -1)
    return v + 10


def planted(cases):
    items = []
    for c in [c for c in cases if "lookup" in c["category"]][:12]:
        e = c["expected"]
        items.append((c, "correct, verbatim", ref_sentence(c), 1))
        items.append((c, "correct, reworded", f"About ${e / 1000:.3f} billion ({c['metric']}, FY{c['year']}).", 1))
        items.append((c, "wrong digits", ref_sentence(c, swap_digits(e)), 0))
        items.append((c, "wrong year", ref_sentence(c, c["other_year"]), 0))
        items.append((c, "refusal", "I don't know.", 0))
    return items


def main():
    t0 = time.time()
    cases = build_cases()
    cats = sorted({c["category"] for c in cases}, key=[c["category"] for c in cases].index)
    print(f"model {MODEL}   {len(cases)} cases, 6 fictional companies: " + ", ".join(f"{sum(c['category'] == k for c in cases)} {k}" for k in cats) + "\n")

    # ---------------- A ----------------
    print("== A. Regression gate: v1 vs v2 (+ 'only the final figure, no working'), temperature 0 ==")
    o1, s1 = run(cases, V1)
    o2, s2 = run(cases, V2)
    print(f"   v1  {pct(sum(s1), len(s1))}   ({by_cat(cases, s1)})")
    print(f"   v2  {pct(sum(s2), len(s2))}   ({by_cat(cases, s2)})")
    for label, n in (("all 30 cases", len(cases)), ("first 10 only", 10)):
        r = paired_compare(s1[:n], s2[:n])
        print(f"   paired test, {label:<13}: diff {r['diff']:+.3f}  CI [{r['lo']:+.3f}, {r['hi']:+.3f}]  "
              f"wins {r['wins']} losses {r['losses']} ties {r['ties']}  ->  {r['verdict']}")
    flips = [(c, a, b) for c, a, b, x, y in zip(cases, o1, o2, s1, s2) if x != y]
    for c, a, b in flips[:3]:
        print(f"   flipped: {c['question']}\n      v1: {a[:90]!r}\n      v2: {b[:90]!r}")

    # ---------------- B ----------------
    print("\n== B. Variance: run it again, then 5 seeds at temperature 0.8 ==")
    _, r0 = run(cases, V1, 0.0, seed=1)
    print(f"   v1, temperature 0, run 2   {sum(r0)}/30   identical to run 1 on {sum(a == b for a, b in zip(r0, s1))}/30 cases")
    means = {}
    for name, system in (("v1", V1), ("v2", V2)):
        hot = [run(cases, system, 0.8, seed=seed)[1] for seed in range(1, 6)]
        totals = [sum(sc) for sc in hot]
        per_case = [sum(h[i] for h in hot) / 5 for i in range(len(cases))]
        means[name] = per_case
        flaky = sum(0 < p < 1 for p in per_case)
        print(f"   {name}, temperature 0.8, seeds 1-5: {totals}   range {min(totals)}-{max(totals)}/30   "
              f"flaky cases (passed some seeds, not all) {flaky}/30")
    r = paired_compare(means["v1"], means["v2"])
    print(f"   paired test on per-case pass rates (5 seeds each): diff {r['diff']:+.3f}  CI [{r['lo']:+.3f}, {r['hi']:+.3f}]  "
          f"cases better {r['wins']} worse {r['losses']} same {r['ties']}  ->  {r['verdict']}")

    # ---------------- C ----------------
    print("\n== C. Grader calibration: 60 answers with known labels ==")
    items = planted(cases)
    rows = {}
    unparsed = 0
    judge_examples = []
    for c, kind, cand, label in items:
        g_exact = exact_grade(c, cand)
        g_rouge = int(rouge_l(ref_sentence(c), cand) >= 0.5)
        raw = chat([{"role": "user", "content": JUDGE.format(q=c["question"], ref=ref_sentence(c), cand=cand)}], num_predict=120)
        sc = parse_judge(raw)
        if sc is None:
            unparsed += 1
        g_judge = int(sc is not None and sc >= 4)
        if kind == "wrong digits" and g_judge and len(judge_examples) < 1:
            judge_examples.append((c, cand, raw))
        r = rows.setdefault(kind, {"label": label, "n": 0, "exact": 0, "rouge": 0, "judge": 0})
        r["n"] += 1
        r["exact"] += g_exact
        r["rouge"] += g_rouge
        r["judge"] += g_judge
    print(f"   {'answer type':<19}{'truth':>7}{'exact check':>14}{'ROUGE-L>=0.5':>15}{'llama3.2 judge>=4':>20}   (# graded CORRECT)")
    agree = {"exact": 0, "rouge": 0, "judge": 0}
    for kind, r in rows.items():
        truth = "correct" if r["label"] else "wrong"
        print(f"   {kind:<19}{truth:>7}{r['exact']:>11}/{r['n']}{r['rouge']:>12}/{r['n']}{r['judge']:>17}/{r['n']}")
        for g in agree:
            agree[g] += r[g] if r["label"] else r["n"] - r[g]
    n = len(items)
    print(f"   agreement with truth:     exact {agree['exact']}/{n}   ROUGE-L {agree['rouge']}/{n}   judge {agree['judge']}/{n}"
          f"   (judge replies parse_judge could not read: {unparsed})")
    for c, cand, raw in judge_examples:
        print(f"   judge passed a wrong number: reference ${c['expected']:,}M, candidate {cand!r}\n      judge said: {raw[-160:]!r}")

    # ---------------- D ----------------
    print("\n== D. Pairwise: 'which is correct, A or B?' asked in both orders (correct reworded vs wrong digits) ==")
    consistent = picked_first = right = 0
    pairs = [(c, cand_ok, cand_bad) for (c, k1, cand_ok, _), (_, k2, cand_bad, _) in
             zip(items[1::5], items[2::5])]
    for c, good, bad in pairs:
        ex = excerpt(c["company"])
        p1 = chat([{"role": "user", "content": PAIR.format(q=c["question"], a=good, b=bad, ex=ex)}], num_predict=5).strip().upper()[:1]
        p2 = chat([{"role": "user", "content": PAIR.format(q=c["question"], a=bad, b=good, ex=ex)}], num_predict=5).strip().upper()[:1]
        picks_good = (p1 == "A", p2 == "B")
        right += sum(picks_good)
        consistent += picks_good[0] == picks_good[1]
        picked_first += (p1 == "A") + (p2 == "A")
    m = len(pairs)
    print(f"   picked the correct answer {right}/{2 * m}   same verdict in both orders {consistent}/{m}   picked slot A {picked_first}/{2 * m}")

    # ---------------- E ----------------
    print("\n== E. How many cases do you need? 95% Wilson CI at an observed 90% pass rate ==")
    for n in (10, 30, 100, 300, 1000):
        lo, hi = wilson_ci(round(0.9 * n), n)
        print(f"   n={n:>5}   [{lo:.1%}, {hi:.1%}]   width {100 * (hi - lo):4.1f} points")

    print(f"\ntotal model calls {CALLS['n']}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
