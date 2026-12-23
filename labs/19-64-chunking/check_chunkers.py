# Self-checks for my_chunkers.py (Lesson 19/64). Stdlib only, no models.
#   python3 labs/19-64-chunking/check_chunkers.py
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import my_chunkers as C  # noqa: E402

DOC = ("Item 7. Management's Discussion and Analysis\n\n"
       "Revenue rose 12% to $4.8 billion. U.S. sales grew faster than international sales. "
       "Cloud revenue was the main driver.\n\n"
       "Operating costs fell 3%. Headcount was flat! Why did margins improve? Pricing.\n\n"
       "Item 1A. Risk Factors\n\n"
       "Our business depends on a small number of customers. Losing one could reduce revenue materially.\n")

CHECKS = []


def check(name):
    def deco(f):
        CHECKS.append((name, f))
        return f
    return deco


def invariants(doc, chunks, *, overlap_ok=False, trimmed=True, covers=True):
    assert chunks, "no chunks"
    for c in chunks:
        assert isinstance(c, C.Chunk), f"want Chunk, got {type(c).__name__}"
        assert 0 <= c.start < c.end <= len(doc), f"bad offsets {c.start}..{c.end}"
        assert c.text == doc[c.start:c.end], f"text != doc[{c.start}:{c.end}]: {c.text[:40]!r}"
        if trimmed:
            assert not c.text[0].isspace() and not c.text[-1].isspace(), f"untrimmed chunk {c.text[:30]!r}"
    for a, b in zip(chunks, chunks[1:]):
        assert a.start < b.start, "chunks must be in document order"
        if not overlap_ok:
            assert a.end <= b.start, f"chunks overlap: {a.start}..{a.end} and {b.start}..{b.end}"
    if covers:
        covered = set()
        for c in chunks:
            covered.update(range(c.start, c.end))
        missing = [i for i, ch in enumerate(doc) if not ch.isspace() and i not in covered]
        assert not missing, f"{len(missing)} non-space chars not in any chunk, first at {missing[0]}: {doc[missing[0]:missing[0]+20]!r}"


def fake_embed(texts):
    out = []
    for t in texts:
        t = t.lower()
        out.append([1.0 if any(w in t for w in ("revenue", "sales", "cloud")) else 0.0,
                    1.0 if any(w in t for w in ("risk", "customer", "losing")) else 0.0,
                    0.1])
    return out


# TODO 1
@check("fixed: starts/ends for size 10, overlap 3 on 25 chars")
def _():
    d = "abcdefghijklmnopqrstuvwxy"
    got = [(c.start, c.end) for c in C.fixed_window(d, 10, 3)]
    assert got == [(0, 10), (7, 17), (14, 24), (21, 25)], got
@check("fixed: big overlap still stops once the end is reached (no chunk inside the last)")
def _():
    d = "abcdefghijklmnopqrstuvwxy"
    got = [(c.start, c.end) for c in C.fixed_window(d, 10, 8)]
    assert sum(e == len(d) for _, e in got) == 1, got
    assert got[-1] == (14, 24) or got[-1][1] == 25 and got[-2][1] < 25, got
@check("fixed: invariants with overlap, strategy name")
def _():
    ch = C.fixed_window(DOC, 120, 20)
    invariants(DOC, ch, overlap_ok=True, trimmed=False)
    assert {c.strategy for c in ch} == {"fixed"}
@check("fixed: bad args raise ValueError")
def _():
    for size, ov in [(0, 0), (10, 10), (10, -1)]:
        try:
            C.fixed_window("abc", size, ov)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for size={size}, overlap={ov}")


# TODO 2
@check("split_sentences: 4 sentences, offsets trimmed")
def _():
    d = "Revenue rose. Costs fell! Why?  2025 was good."
    got = [d[s:e] for s, e in C.split_sentences(d)]
    assert got == ["Revenue rose.", "Costs fell!", "Why?", "2025 was good."], got
@check("split_sentences: 'U.S. sales' is not a boundary")
def _():
    d = "U.S. sales grew. Europe fell."
    got = [d[s:e] for s, e in C.split_sentences(d)]
    assert got == ["U.S. sales grew.", "Europe fell."], got
@check("split_sentences: newlines are boundaries; known limitation: 'Item 7.' splits from its title")
def _():
    d = "Item 7. MD&A\n\nRevenue rose.\nCosts fell"
    got = [d[s:e] for s, e in C.split_sentences(d)]
    assert got == ["Item 7.", "MD&A", "Revenue rose.", "Costs fell"], got


# TODO 3
@check("pack: greedy, measured start-of-first to end-of-last")
def _():
    d = "aaaa bbbb cccc dddd"
    spans = [(0, 4), (5, 9), (10, 14), (15, 19)]
    got = [(c.start, c.end, c.text) for c in C.pack(d, spans, 9, "x")]
    assert got == [(0, 9, "aaaa bbbb"), (10, 19, "cccc dddd")], got
@check("pack: a span longer than target stays whole, alone")
def _():
    d = "aa bbbbbbbbbbbb cc"
    got = [(c.start, c.end) for c in C.pack(d, [(0, 2), (3, 15), (16, 18)], 5, "x")]
    assert got == [(0, 2), (3, 15), (16, 18)], got
@check("sentence_chunks: invariants, <= target unless one long sentence")
def _():
    ch = C.sentence_chunks(DOC, 120)
    invariants(DOC, ch)
    sents = C.split_sentences(DOC)
    for c in ch:
        inside = [s for s in sents if c.start <= s[0] and s[1] <= c.end]
        assert len(c.text) <= 120 or len(inside) == 1, f"chunk of {len(c.text)} chars holds {len(inside)} sentences"
    assert {c.strategy for c in ch} == {"sentence"}


# TODO 4
@check("recursive: invariants, every chunk <= target on normal text")
def _():
    ch = C.recursive_split(DOC, 120)
    invariants(DOC, ch)
    assert all(len(c.text) <= 120 for c in ch), [len(c.text) for c in ch]
    assert {c.strategy for c in ch} == {"recursive"}
@check("recursive: whole doc fits -> 1 chunk (trimmed)")
def _():
    ch = C.recursive_split("  short doc.\n", 500)
    assert [(c.start, c.end) for c in ch] == [(2, 12)], [(c.start, c.end) for c in ch]
@check("recursive: paragraphs packed together when they fit")
def _():
    d = "Para one.\n\nPara two.\n\nPara three is here."
    got = [c.text for c in C.recursive_split(d, 22)]
    assert got == ["Para one.\n\nPara two.", "Para three is here."], got
@check("recursive: a long paragraph falls back to sentences, keeps the period")
def _():
    d = "Short.\n\nRevenue rose a lot. Costs fell a lot. Margins rose."
    got = [c.text for c in C.recursive_split(d, 25)]
    assert got == ["Short.", "Revenue rose a lot.", "Costs fell a lot.", "Margins rose."], got
@check("recursive: never cuts inside a word when spaces exist")
def _():
    d = "alpha beta gamma delta epsilon zeta eta theta"
    for c in C.recursive_split(d, 12):
        assert c.start == 0 or d[c.start - 1] == " ", f"cut inside a word at {c.start}"
        assert c.end == len(d) or d[c.end] == " ", f"cut inside a word at {c.end}"


# TODO 5
MD = "Intro line.\n# Revenue\nRevenue rose.\n## Cloud\nCloud grew.\n# Risks\n# Customers\nFew customers.\n"
@check("structural: markdown, preamble kept, heading-only chunk merged forward")
def _():
    got = [c.text for c in C.structural_chunks(MD)]
    assert got == ["Intro line.", "# Revenue\nRevenue rose.", "## Cloud\nCloud grew.",
                   "# Risks\n# Customers\nFew customers."], got
@check("structural: SEC Item headings")
def _():
    ch = C.structural_chunks(DOC, heading=r"^Item \d+[A-C]?\..*$")
    invariants(DOC, ch)
    assert [c.text.split("\n")[0] for c in ch] == ["Item 7. Management's Discussion and Analysis", "Item 1A. Risk Factors"]
    assert {c.strategy for c in ch} == {"structural"}


# TODO 6
@check("semantic: cuts where the topic changes")
def _():
    d = "Revenue rose. Cloud sales grew. Customers may leave. Losing one is a risk."
    got = [c.text for c in C.semantic_chunks(d, fake_embed, threshold=0.6, max_chars=1000)]
    assert got == ["Revenue rose. Cloud sales grew.", "Customers may leave. Losing one is a risk."], got
@check("semantic: max_chars caps a same-topic run")
def _():
    d = "Revenue rose. Revenue rose again. Revenue rose more. Revenue rose most."
    ch = C.semantic_chunks(d, fake_embed, threshold=0.6, max_chars=35)
    invariants(d, ch)
    assert all(len(c.text) <= 35 for c in ch), [c.text for c in ch]
    assert len(ch) == 3, [c.text for c in ch]
@check("semantic: embed called ONCE with all sentences (batching)")
def _():
    calls = []
    def spy(texts):
        calls.append(len(texts))
        return fake_embed(texts)
    C.semantic_chunks(DOC, spy)
    assert calls == [len(C.split_sentences(DOC))], f"embed calls: {calls}"
@check("semantic: invariants on DOC, strategy name")
def _():
    ch = C.semantic_chunks(DOC, fake_embed)
    invariants(DOC, ch)
    assert {c.strategy for c in ch} == {"semantic"}


# TODO 7
@check("overlaps: touching is not overlapping; partial is")
def _():
    c = C.Chunk(10, 20, "x" * 10, "t")
    assert not C.overlaps(c, 20, 30) and not C.overlaps(c, 0, 10)
    assert C.overlaps(c, 19, 25) and C.overlaps(c, 0, 11) and C.overlaps(c, 12, 14) and C.overlaps(c, 0, 100)
@check("recall_at_k: only the first k count")
def _():
    ranked = [C.Chunk(0, 10, "a" * 10, "t"), C.Chunk(50, 60, "b" * 10, "t"), C.Chunk(30, 40, "c" * 10, "t")]
    assert C.recall_at_k(ranked, 32, 35, 2) == 0
    assert C.recall_at_k(ranked, 32, 35, 3) == 1
    assert C.recall_at_k(ranked, 5, 6, 1) == 1
    assert C.recall_at_k([], 5, 6, 5) == 0


if __name__ == "__main__":
    passed = 0
    for name, f in CHECKS:
        try:
            f()
            passed += 1
            print(f"  ok   {name}")
        except NotImplementedError:
            print(f"  TODO {name}")
        except Exception as e:
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
            if os.environ.get("TRACE"):
                traceback.print_exc()
    print(f"\n{passed}/{len(CHECKS)} checks passed")
