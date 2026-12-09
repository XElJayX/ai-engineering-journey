# Self-checks for my_router.py (Lesson 11/17). No LLM, no network.
#   python labs/11-17-agent-framework-tradeoffs/check_router.py
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import my_router as R  # noqa: E402


def U(t): return {"role": "user", "content": t}
def A(t="", *calls): return {"role": "assistant", "content": t, "tool_calls": [{"name": n, "args": a} for n, a in calls]}
def T(t): return {"role": "tool", "content": t}


ST = ("get_service_status", {"service": "auth"})
RS = ("restart_service", {"service": "payments"})
CHECKS = []


def check(name):
    def deco(f):
        CHECKS.append((name, f))
        return f
    return deco


# TODO 1
@check("explicit: no calls -> END")
def _(): assert R.explicit_route([U("hi"), A("hello")]) == "END"
@check("explicit: missing tool_calls key -> END")
def _(): assert R.explicit_route([U("hi"), {"role": "assistant", "content": "hello"}]) == "END"
@check("explicit: status only -> safe_tools")
def _(): assert R.explicit_route([U("x"), A("", ST)]) == "safe_tools"
@check("explicit: restart -> risky_tools")
def _(): assert R.explicit_route([U("x"), A("", RS)]) == "risky_tools"
@check("explicit: status + restart -> risky_tools")
def _(): assert R.explicit_route([U("x"), A("", ST, RS)]) == "risky_tools"
@check("explicit: only the LAST message counts")
def _(): assert R.explicit_route([U("x"), A("", RS), T("done"), A("restarted.")]) == "END"


# TODO 2
@check("render: user line")
def _(): assert R.render_transcript([U("hi")]) == "user: hi"
@check("render: call with empty content")
def _(): assert R.render_transcript([A("", RS)]) == "assistant: [calls: restart_service(service=payments)]"
@check("render: content + two calls")
def _():
    m = A("Checking.", ("get_service_status", {"service": "auth"}), ("get_service_status", {"service": "search"}))
    assert R.render_transcript([m]) == "assistant: Checking. [calls: get_service_status(service=auth), get_service_status(service=search)]"
@check("render: multi-arg call")
def _():
    m = A("", ("scale", {"service": "auth", "replicas": 3}))
    assert R.render_transcript([m]) == "assistant: [calls: scale(service=auth, replicas=3)]"
@check("render: full conversation, newline-joined")
def _():
    got = R.render_transcript([U("payments 503s"), A("", RS), T("payments restarted at pid 1"), A("Done.")])
    assert got == ("user: payments 503s\nassistant: [calls: restart_service(service=payments)]\n"
                   "tool: payments restarted at pid 1\nassistant: Done."), got


# TODO 3
@check("manager_prompt: system + user, exact text")
def _():
    msgs = [U("hi"), A("hello")]
    got = R.manager_prompt(msgs)
    assert got == [{"role": "system", "content": R.MANAGER_SYSTEM},
                   {"role": "user", "content": "Conversation:\nuser: hi\nassistant: hello\n\n"
                                               "Next step? Reply with exactly one of: safe_tools, risky_tools, END"}], got


# TODO 4
for text, want in [("risky_tools", "risky_tools"), ("  Safe_Tools.", "safe_tools"), ("end", "END"),
                   ("The next step is END.", "END"), ("risky_tools\n", "risky_tools"),
                   ("I pick risky_tools, then END", None), ("restart it", None), ("", None),
                   ("ENDpoint", None), ("safe_tools safe_tools", "safe_tools")]:
    def _f(text=text, want=want):
        got = R.parse_choice(text)
        assert got == want, f"parse_choice({text!r}) = {got!r}, want {want!r}"
    check(f"parse_choice({text!r}) -> {want!r}")(_f)


# TODO 5
@check("routing_bill: 3 x 10k x (160 in, 4 out) at $2/$10 per M")
def _():
    got = R.routing_bill(3, 10_000, 160, 4, 2.0, 10.0)
    assert abs(got - 10.8) < 1e-9, got
@check("routing_bill: zero decisions -> 0")
def _(): assert R.routing_bill(0, 10_000, 160, 4, 2.0, 10.0) == 0


# TODO 6
CASES = [
    ("two-call summarizer", {"total_llm_calls": 2}, "plain python"),
    ("long workflow + human approval", {"has_typed_state": True, "needs_human_interrupt": True, "total_llm_calls": 8}, "langgraph"),
    ("parallel fan-out to 3 retrievers", {"has_typed_state": True, "has_parallel_fanout": True, "total_llm_calls": 5}, "langgraph"),
    ("proposer-critic loop", {"has_dialogue": True, "total_llm_calls": 10}, "autogen"),
    ("researcher/writer/editor", {"has_roles": True, "total_llm_calls": 4}, "crewai"),
    ("chat assistant with user memory", {"needs_session_memory": True, "total_llm_calls": 6}, "agno"),
    ("must resume after crash", {"has_typed_state": True, "needs_resume": True, "total_llm_calls": 12}, "langgraph"),
    ("2 calls but needs approval", {"total_llm_calls": 2, "needs_human_interrupt": True}, "langgraph"),
    ("dialogue that must survive a crash", {"has_dialogue": True, "needs_resume": True, "total_llm_calls": 10}, "langgraph"),
    ("roles + parallel fan-out", {"has_roles": True, "has_parallel_fanout": True, "total_llm_calls": 6}, "langgraph"),
]
for label, p, want in CASES:
    def _f(p=p, want=want):
        got = R.recommend(dict(p))
        assert isinstance(got, tuple) and len(got) == 2, f"return (framework, reason), got {got!r}"
        assert got[0] == want, f"got {got[0]!r}, want {want!r}"
        assert isinstance(got[1], str) and got[1].strip(), "reason must be a non-empty sentence"
    check(f"recommend: {label} -> {want}")(_f)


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
