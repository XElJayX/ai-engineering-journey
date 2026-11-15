# Lesson 11/10 Evaluation & Testing: confidence intervals, a paired regression test, ROUGE-L, and a judge-output parser.
# Run: python labs/11-10-evaluation/my_evals.py      (self-checks are pure Python; no model needed)
# The "Use it" run (experiment.py) uses YOUR functions to gate a prompt change on llama3.2, measure run-to-run
# variance, and calibrate three graders (exact check, ROUGE-L, llama3.2-as-judge) against answers with known labels.
import math
import random
import re

# ---------------------------------------------------------------------------
# Your TODOs
# ---------------------------------------------------------------------------

def wilson_ci(successes, n, z=1.96):
    # TODO 1: 95% Wilson score interval for a pass rate k/n. Return (lower, upper) as floats in [0, 1].
    #   p = k/n
    #   center = (p + z^2/(2n)) / (1 + z^2/n)
    #   spread = z * sqrt( p(1-p)/n + z^2/(4n^2) ) / (1 + z^2/n)
    #   n == 0 -> (0.0, 1.0)   (no data = you know nothing)
    #   Why not p +- 1.96*sqrt(p(1-p)/n)? At 10/10 that gives [1.0, 1.0]: "certain" from 10 cases.
    if n == 0:
        return (0.0,1.0)
    p = successes / n
    D = 1 + math.pow(z,2)/n

    center = (p + math.pow(z,2)/(2*n)) / D
    spread = z * math.sqrt(p*(1-p)/n + math.pow(z,2)/(4*math.pow(n,2))) / D

    return (center - spread, center + spread)


def bootstrap_ci(values, n_boot=2000, conf=0.95, seed=0):
    # TODO 2: percentile bootstrap for the MEAN of `values` (per-case scores: 0/1 or 1-5).
    #   rng = random.Random(seed). Repeat n_boot times: draw len(values) items WITH replacement
    #   (rng.choices), take the mean. Sort the means; lower = the (1-conf)/2 quantile, upper = the 1-(1-conf)/2 quantile
    #   (index int(alpha * n_boot) and int((1 - alpha) * n_boot) - 1).
    #   Return (lower, mean_of_values, upper). Fewer than 2 values -> (mean, mean, mean) (0.0s if empty).
    if len(values)<2:
        if len(values) == 1:
            return (values[0],values[0],values[0])
        else:
            return (0.0,0.0,0.0)
    average = sum(values)/len(values)
    rng = random.Random(seed)
    boot_means =[]
    for _ in range(n_boot):
        sample = rng.choices(values, k=len(values))
        boot_means.append(sum(sample) / len(sample))
    boot_means = sorted(boot_means)

    alpha = (1 - conf)/2
    lower = int(alpha * n_boot)
    upper = int((1-alpha) * n_boot) - 1
    return (boot_means[lower], average, boot_means[upper])

        



def paired_compare(base, new, n_boot=2000, conf=0.95, seed=0):
    # TODO 3: base[i] and new[i] are the SAME test case scored under the old and the new version.
    #   diffs = [new[i] - base[i]]. Bootstrap the mean of diffs with YOUR bootstrap_ci -> (lo, mean, hi).
    #   verdict: "REGRESSION" if hi < 0, "IMPROVED" if lo > 0, else "NO_SIGNAL".
    #   Return a dict: {"diff": mean, "lo": lo, "hi": hi, "wins": #cases new > base,
    #                   "losses": #cases new < base, "ties": #equal, "verdict": verdict}
    #   Raise ValueError if the lists have different lengths (unpaired data = a bug, not a result).
    if len(base) != len(new):
        raise ValueError
    diffs = [new[i] - base[i] for i in range(len(base))]

    lo, mean, hi = bootstrap_ci(values=diffs,n_boot= n_boot, conf=conf ,seed= seed)
    if hi < 0:
        verdict = "REGRESSION"
    elif lo > 0:
        verdict = "IMPROVED"
    else:
        verdict = "NO_SIGNAL"
    return {
    "diff": mean,
    "lo": lo,
    "hi": hi,
    "wins": sum(d > 0 for d in diffs),
    "losses": sum(d < 0 for d in diffs),
    "ties": sum(d == 0 for d in diffs),
    "verdict": verdict
    }



def rouge_l(reference, hypothesis):
    # TODO 4: ROUGE-L F1 = word-level longest common subsequence (LCS), as an F-score.
    #   tokens = re.findall(r"\w+", text.lower())      ("$1,284" -> ["1", "284"])
    #   LCS by dynamic programming: dp[i][j] = dp[i-1][j-1] + 1 if tokens match, else max(dp[i-1][j], dp[i][j-1])
    #   precision = lcs / len(hyp), recall = lcs / len(ref), F1 = 2PR/(P+R). Empty text or lcs 0 -> 0.0
    ref_tokens = re.findall(r"\w+", reference.lower()) 
    hyp_tokens = re.findall(r"\w+", hypothesis.lower())
    dp = [[0] * (len(hyp_tokens) + 1) for _ in range(len(ref_tokens) + 1)]
    for i in range(len(ref_tokens) + 1):
        for j in range(len(hyp_tokens) + 1):
            if i == 0 or j == 0:
                dp[i][j] = 0
            elif ref_tokens[i - 1] == hyp_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[len(ref_tokens)][len(hyp_tokens)]
    if lcs == 0 or len(ref_tokens) == 0 or len(hyp_tokens) == 0:
        return 0.0
    precision = lcs / len(hyp_tokens)
    recall = lcs / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1



def parse_judge(text):
    # TODO 5: the judge was told to end with a line "SCORE: <1-5>". Return that int, or None if it can't be trusted.
    #   - case-insensitive, spaces optional ("score:4", "Score : 4", "**SCORE: 4**")
    #   - if SCORE appears more than once, use the LAST one (judges often restate the scale first)
    #   - a number outside 1..5, or no SCORE line at all -> None   (never guess: an unparsed case is a bug to count)
    matches = re.findall(r"score\s*:\s*(\d+)", text, flags=re.IGNORECASE)
    if matches:
        last_score = int(matches[-1])
        if 1 <= last_score <= 5:
            return last_score
    return None

# ---------------------------------------------------------------------------
# Self-checks. Don't edit below.
# ---------------------------------------------------------------------------

def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"   ({detail})" if detail and not cond else ""))
    return cond


def close(a, b, tol=1e-3):
    return abs(a - b) < tol


if __name__ == "__main__":
    ok = []

    def t(name, fn):
        try:
            cond, detail = fn()
        except Exception as e:  # an unfinished TODO returns None; report it instead of crashing
            cond, detail = False, f"{type(e).__name__}: {e}"
        ok.append(check(name, bool(cond), str(detail)))

    t("1 45/50 -> [0.786, 0.957]", lambda: ((lambda w: close(w[0], 0.7864) and close(w[1], 0.9565))(wilson_ci(45, 50)), wilson_ci(45, 50)))
    t("1 10/10 is NOT certain: upper 1.0, lower ~0.72", lambda: ((lambda w: close(w[1], 1.0) and close(w[0], 0.7225))(wilson_ci(10, 10)), wilson_ci(10, 10)))
    t("1 0/10 -> lower 0.0, upper ~0.28", lambda: ((lambda w: close(w[0], 0.0) and close(w[1], 0.2775))(wilson_ci(0, 10)), wilson_ci(0, 10)))
    t("1 n=0 -> (0, 1)", lambda: (tuple(wilson_ci(0, 0)) == (0.0, 1.0), wilson_ci(0, 0)))

    def width_ratio():
        a, b = wilson_ci(45, 50), wilson_ci(450, 500)
        r = (b[1] - b[0]) / (a[1] - a[0])
        return 0.28 < r < 0.36, f"ratio {r:.3f}"
    t("1 10x the cases -> about 1/sqrt(10) the width", width_ratio)

    vals = [1] * 45 + [0] * 5
    t("2 returns (lo, mean, hi) with lo <= mean <= hi", lambda: ((lambda b: len(b) == 3 and b[0] <= b[1] <= b[2] and close(b[1], 0.9))(bootstrap_ci(vals)), bootstrap_ci(vals)))
    t("2 bootstrap ~ Wilson on 45/50 (lo ~0.82, hi 0.98)", lambda: ((lambda b: 0.80 <= b[0] <= 0.84 and 0.96 <= b[2] <= 1.0)(bootstrap_ci(vals)), bootstrap_ci(vals)))
    t("2 same seed -> same answer", lambda: (bootstrap_ci(vals, seed=3) is not None and bootstrap_ci(vals, seed=3) == bootstrap_ci(vals, seed=3), ""))
    t("2 constant scores -> zero-width CI", lambda: (all(close(v, 4.0) for v in bootstrap_ci([4, 4, 4, 4])), bootstrap_ci([4, 4, 4, 4])))
    t("2 one value -> (v, v, v)", lambda: (all(close(v, 3.0) for v in bootstrap_ci([3])) and len(bootstrap_ci([3])) == 3, bootstrap_ci([3])))

    def p1():
        r = paired_compare([1] * 50, [1] * 40 + [0] * 10)
        return r["verdict"] == "REGRESSION" and r["losses"] == 10 and r["wins"] == 0, r
    t("3 lost 10, gained 0 -> REGRESSION", p1)

    def p2():
        r = paired_compare([1] * 30 + [0] * 10 + [1] * 10, [1] * 30 + [1] * 10 + [0] * 10)  # 10 won, 10 lost
        return r["verdict"] == "NO_SIGNAL" and close(r["diff"], 0.0) and r["ties"] == 30, r
    t("3 10 wins + 10 losses -> NO_SIGNAL, diff 0", p2)

    def p3():
        r = paired_compare([0] * 50, [0] * 38 + [1] * 12)
        return r["verdict"] == "IMPROVED" and close(r["diff"], 0.24), r
    t("3 gained 12 -> IMPROVED, diff +0.24", p3)

    def p4():
        r = paired_compare([1] * 50, [1] * 47 + [0] * 3)
        return r["verdict"] == "NO_SIGNAL", r
    t("3 lost 3 of 50 -> NO_SIGNAL (CI touches 0)", p4)

    def p5():
        try:
            paired_compare([1, 0], [1])
        except ValueError:
            return True, ""
        return False, "no ValueError"
    t("3 unequal lengths raise ValueError", p5)

    ref = "Halcyon's FY2024 revenue was $1,284 million."
    x = "Revenue for fiscal 2024: 1,284M."
    y = "Halcyon's FY2024 revenue was $1,248 million."
    t("4 identical -> 1.0", lambda: (close(rouge_l(ref, ref), 1.0), rouge_l(ref, ref)))
    t("4 checkpoint (b): wrong-but-copied Y beats correct X", lambda: (rouge_l(ref, y) > 0.8 and rouge_l(ref, x) < 0.35, f"X {rouge_l(ref, x)}, Y {rouge_l(ref, y)}"))
    t("4 LCS is order-aware: 'a b c d' vs 'd c b a' -> 0.25", lambda: (close(rouge_l("a b c d", "d c b a"), 0.25), rouge_l("a b c d", "d c b a")))
    t("4 empty -> 0.0", lambda: (rouge_l("", "abc") == 0.0 and rouge_l("abc", "") == 0.0, ""))
    t("4 'the cat sat' vs 'the cat sat on the mat' -> 0.6667", lambda: (close(rouge_l("the cat sat", "the cat sat on the mat"), 0.6667), rouge_l("the cat sat", "the cat sat on the mat")))

    t("5 'SCORE: 4' -> 4", lambda: (parse_judge("Looks right.\nSCORE: 4") == 4, parse_judge("Looks right.\nSCORE: 4")))
    t("5 messy formatting -> 2", lambda: (parse_judge("**Score : 2**") == 2 and parse_judge("score:2") == 2, (parse_judge("**Score : 2**"), parse_judge("score:2"))))
    t("5 last SCORE wins", lambda: (parse_judge("Scale is SCORE: 1 to SCORE: 5.\nThe answer is wrong.\nSCORE: 1") == 1, ""))
    t("5 no SCORE line -> None (not 'the first digit')", lambda: (parse_judge("I'd give it a 4 out of 5.") is None and parse_judge("Looks fine") is None and parse_judge("SCORE: 3") == 3, parse_judge("I'd give it a 4 out of 5.")))
    t("5 out of range -> None", lambda: (parse_judge("SCORE: 7") is None and parse_judge("SCORE: 0") is None and parse_judge("SCORE: 45") is None and parse_judge("SCORE: 5") == 5, (parse_judge("SCORE: 7"), parse_judge("SCORE: 45"))))

    print(f"\n{sum(ok)}/{len(ok)} checks passed")
