# Self-checks for my_graph.py (Lesson 11/16 Agent State Machines). No LLM, no network, stdlib only.
# Run: python labs/11-16-agent-state-machines/check_graph.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_graph import (  # noqa: E402
    END, INTERRUPT, Command, GraphRecursionError, MemorySaver, StateGraph, add_messages, apply_update,
)

ok = []


def t(name, fn):
    try:
        cond, detail = fn()
    except Exception as e:  # unfinished TODOs return None or raise; report instead of crashing
        cond, detail = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"   ({detail})" if detail and not cond else ""))


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def U(text, id=None):
    m = {"role": "user", "content": text}
    if id:
        m["id"] = id
    return m


# ---- A scripted ReAct agent used by the graph checks (no LLM) ----
class World:
    """Fake SRE tools + a scripted 'model'. side_effects counts real restarts."""

    def __init__(self, script):
        self.script = list(script)      # model replies, consumed in order
        self.model_calls = 0
        self.side_effects = 0

    def agent(self, state):
        self.model_calls += 1
        reply = self.script.pop(0) if self.script else {"role": "assistant", "content": "done"}
        return {"messages": [reply]}

    def tools(self, state):
        out = []
        for c in state["messages"][-1].get("tool_calls", []):
            if c["name"] == "restart_service":
                self.side_effects += 1
            out.append({"role": "tool", "tool_call_id": c["id"], "content": f"{c['name']} ok"})
        return {"messages": out}


def route(state):
    return "tools" if state["messages"][-1].get("tool_calls") else END


def call(id, name="get_logs", **args):
    return {"role": "assistant", "content": "", "id": f"a-{id}", "tool_calls": [{"id": id, "name": name, "args": args}]}


def final(text="payments is healthy"):
    return {"role": "assistant", "content": text}


def react(world, checkpointer="mem", interrupt_before=(), recursion_limit=25):
    g = StateGraph(reducers={"messages": add_messages})
    g.add_node("agent", world.agent)
    g.add_node("tools", world.tools)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    saver = MemorySaver() if checkpointer == "mem" else checkpointer
    return g.compile(checkpointer=saver, interrupt_before=interrupt_before, recursion_limit=recursion_limit)


CFG = {"configurable": {"thread_id": "inc-1"}}
Q = {"messages": [U("why is payments slow?")]}

# ---- 1 add_messages ----
t("1 appends a list and a single message", lambda: (
    add_messages([U("a")], [U("b")]) == [U("a"), U("b")] and add_messages([U("a")], U("b")) == [U("a"), U("b")], ""))
t("1 same id replaces in place (no duplicate)", lambda: (
    add_messages([U("a", "1"), U("b", "2")], [U("A", "1")]) == [U("A", "1"), U("b", "2")],
    str(add_messages([U("a", "1"), U("b", "2")], [U("A", "1")]))))
t("1 never mutates the old list; None counts as empty", lambda: (
    (lambda old: (add_messages(old, [U("b")]), old)[1] == [U("a")])([U("a")]) and add_messages(None, [U("x")]) == [U("x")], ""))

# ---- 2 apply_update ----
t("2 default overwrites, reducer merges", lambda: (
    apply_update({"messages": [U("a")], "plan": ["x"]}, {"messages": [U("b")], "plan": ["y"]}, {"messages": add_messages})
    == {"messages": [U("a"), U("b")], "plan": ["y"]}, ""))
t("2 keys not in the update are kept; new keys are added", lambda: (
    apply_update({"a": 1, "b": 2}, {"c": 3}, {}) == {"a": 1, "b": 2, "c": 3}, ""))
t("2 returns a new dict, input untouched", lambda: (
    (lambda v: (apply_update(v, {"a": 9}, {}), v)[1] == {"a": 1})({"a": 1}), ""))

# ---- 3 MemorySaver ----
def saver_basic():
    s = MemorySaver()
    c1 = s.put("t", {"n": 1}, "agent", None, 0)
    c2 = s.put("t", {"n": 2}, "tools", c1["id"], 1)
    return s, c1, c2


t("3 put returns a checkpoint with a unique id; get() = latest; get(id) = that one", lambda: (
    (lambda s, c1, c2: c1["id"] != c2["id"] and s.get("t")["values"] == {"n": 2} and s.get("t", c1["id"])["values"] == {"n": 1}
     and s.get("t")["next"] == "tools" and s.get("t")["parent_id"] == c1["id"])(*saver_basic()), ""))
t("3 list() is newest first; unknown thread -> None and []", lambda: (
    (lambda s, c1, c2: [c["id"] for c in s.list("t")] == [c2["id"], c1["id"]] and s.get("nope") is None and s.list("nope") == [])(
        *saver_basic()), ""))
t("3 ids are unique across threads too", lambda: (
    (lambda s: s.put("a", {}, END, None, 0)["id"] != s.put("b", {}, END, None, 0)["id"])(MemorySaver()), ""))


def isolation():
    s = MemorySaver()
    v = {"messages": [U("a")]}
    s.put("t", v, END, None, 0)
    v["messages"].append(U("LEAK-IN"))                  # caller mutates after saving
    got = s.get("t")
    got["values"]["messages"].append(U("LEAK-OUT"))     # caller mutates what it read
    return s.get("t")["values"]["messages"]


t("3 checkpoints are deep copies both ways (no leaks in or out)", lambda: (isolation() == [U("a")], str(isolation())))

# ---- 4 compile validation ----
def g_with(**kw):
    g = StateGraph()
    g.add_node("a", lambda s: {})
    g.add_node("b", lambda s: {})
    if kw.get("entry", True):
        g.set_entry_point("a")
    g.add_edge("a", kw.get("a_to", "b"))
    if kw.get("b_out", True):
        g.add_edge("b", END)
    if kw.get("both"):
        g.add_conditional_edges("b", lambda s: END)
    return g


t("4 a valid graph compiles", lambda: (g_with().compile() is not None, ""))
t("4 missing entry point -> ValueError", lambda: (raises(lambda: g_with(entry=False).compile()), ""))
t("4 edge to an unknown node -> ValueError", lambda: (raises(lambda: g_with(a_to="nope").compile()), ""))
t("4 node with no outgoing edge -> ValueError (dead end)", lambda: (raises(lambda: g_with(b_out=False).compile()), ""))
t("4 node with both a static and a conditional edge -> ValueError", lambda: (raises(lambda: g_with(both=True).compile()), ""))
t("4 interrupt_before an unknown node, or without a checkpointer -> ValueError", lambda: (
    raises(lambda: g_with().compile(checkpointer=MemorySaver(), interrupt_before=["zzz"]))
    and raises(lambda: g_with().compile(interrupt_before=["b"])), ""))

# ---- 5 _route ----
def router_graph(router, path_map):
    g = StateGraph()
    g.add_node("a", lambda s: {})
    g.add_node("b", lambda s: {})
    g.set_entry_point("a")
    g.add_conditional_edges("a", router, path_map)
    g.add_edge("b", END)
    return g.compile()


t("5 static edge and conditional edge with a path_map", lambda: (
    router_graph(lambda s: "go", {"go": "b", "stop": END})._route("a", {}) == "b"
    and router_graph(lambda s: "stop", {"go": "b", "stop": END})._route("a", {}) == END
    and router_graph(lambda s: "go", {"go": "b"})._route("b", {}) == END, ""))
t("5 no path_map: the router's return value is the node name", lambda: (
    router_graph(lambda s: "b", None)._route("a", {}) == "b", ""))
t("5 router returns something unknown -> ValueError (not a silent END)", lambda: (
    raises(lambda: router_graph(lambda s: "typo", {"go": "b"})._route("a", {}))
    and raises(lambda: router_graph(lambda s: "typo", None)._route("a", {})), ""))

# ---- 6 stream ----
def full_run():
    w = World([call("c1", service="payments"), final()])
    app = react(w)
    events = list(app.stream(Q, CFG))
    return w, app, events


t("6 ReAct run: events agent, tools, agent; each event is {node: update}", lambda: (
    (lambda w, app, ev: [list(e)[0] for e in ev] == ["agent", "tools", "agent"]
     and ev[1]["tools"]["messages"][0]["content"] == "get_logs ok")(*full_run()), str([list(e) for e in full_run()[2]])))
t("6 final state has all 4 messages, next == END", lambda: (
    (lambda w, app, ev: len(app.get_state(CFG)["values"]["messages"]) == 4 and app.get_state(CFG)["next"] == END)(*full_run()), ""))
t("6 one checkpoint for the input + one per node run = 4, chained by parent_id", lambda: (
    (lambda h: len(h) == 4 and [c["next"] for c in h] == [END, "agent", "tools", "agent"]
     and all(h[i]["parent_id"] == h[i + 1]["id"] for i in range(3)) and h[3]["parent_id"] is None)(
        full_run()[1].get_state_history(CFG)), str([c["next"] for c in full_run()[1].get_state_history(CFG)])))


def node_mutates():
    def evil(state):
        state["messages"].append(U("SNEAKY"))   # mutates its argument instead of returning an update
        return {}
    g = StateGraph(reducers={"messages": add_messages})
    g.add_node("evil", evil)
    g.set_entry_point("evil")
    g.add_edge("evil", END)
    app = g.compile(checkpointer=MemorySaver())
    app.invoke(Q, CFG)
    return app.get_state(CFG)["values"]["messages"]


t("6 a node that mutates its argument can't corrupt state (nodes get a copy)", lambda: (
    node_mutates() == Q["messages"], str(node_mutates())))


def paused():
    w = World([call("c1", "restart_service", service="payments"), final("restarted")])
    app = react(w, interrupt_before=["tools"])
    ev = list(app.stream(Q, CFG))
    return w, app, ev


t("6 interrupt_before tools: stops with {__interrupt__: 'tools'}, tool NOT run", lambda: (
    (lambda w, app, ev: ev[-1] == {INTERRUPT: "tools"} and w.side_effects == 0 and app.get_state(CFG)["next"] == "tools")(
        *paused()), str(paused()[2])))


def resumed():
    w, app, _ = paused()
    ev = list(app.stream(Command(resume=True), CFG))
    return w, app, ev


t("6 Command(resume) runs tools once and finishes", lambda: (
    (lambda w, app, ev: [list(e)[0] for e in ev] == ["tools", "agent"] and w.side_effects == 1 and w.model_calls == 2
     and app.get_state(CFG)["values"]["messages"][-1]["content"] == "restarted")(*resumed()), str(resumed()[2])))
t("6 resuming a finished thread -> ValueError (no double restart)", lambda: (
    (lambda w, app, ev: raises(lambda: list(app.stream(Command(resume=True), CFG))) and w.side_effects == 1)(*resumed()), ""))


def every_tool_paused():
    w = World([call("c1", service="payments"), call("c2", "restart_service", service="payments"), final()])
    app = react(w, interrupt_before=["tools"])
    pauses = 0
    ev = list(app.stream(Q, CFG))
    while ev and ev[-1] == {INTERRUPT: "tools"}:
        pauses += 1
        ev = list(app.stream(Command(resume=True), CFG))
    return pauses, w.side_effects


t("6 the interrupt fires again at the NEXT visit to tools (resume skips it only once)", lambda: (
    every_tool_paused() == (2, 1), str(every_tool_paused())))
t("6 an agent that never stops hits recursion_limit -> GraphRecursionError", lambda: (
    raises(lambda: list(react(World([call(f"c{i}") for i in range(100)]), recursion_limit=7).stream(Q, CFG)),
           GraphRecursionError), ""))


def no_saver():
    w = World([final("one"), final("two")])
    app = react(w, checkpointer=None)
    app.invoke(Q, CFG)
    list(app.stream({"messages": [U("again")]}, CFG))
    return app, w


t("6 no checkpointer: runs fine, but nothing persists (get_state None)", lambda: (
    (lambda app, w: app.get_state(CFG) is None and w.model_calls == 2)(*no_saver()), ""))


def two_threads():
    w = World([final("A"), final("B")])
    app = react(w)
    app.invoke({"messages": [U("q-a")]}, {"configurable": {"thread_id": "a"}})
    app.invoke({"messages": [U("q-b")]}, {"configurable": {"thread_id": "b"}})
    return [m["content"] for m in app.get_state({"configurable": {"thread_id": "a"}})["values"]["messages"]]


t("6 threads are isolated", lambda: (two_threads() == ["q-a", "A"], str(two_threads())))


def second_turn():
    w = World([final("first"), final("second")])
    app = react(w)
    app.invoke(Q, CFG)
    app.invoke({"messages": [U("and now?")]}, CFG)
    return [m["content"] for m in app.get_state(CFG)["values"]["messages"]]


t("6 a new input on a finished thread continues the conversation from the entry node", lambda: (
    second_turn() == ["why is payments slow?", "first", "and now?", "second"], str(second_turn())))


def time_travel():
    w = World([call("c1", service="payments"), final("first answer"), final("forked answer")])
    app = react(w)
    app.invoke(Q, CFG)
    hist = app.get_state_history(CFG)                 # newest first: [END, agent, tools, agent]
    after_tools = hist[1]                             # next == "agent": the tool result is in, model not yet called
    fork_cfg = {"configurable": {"thread_id": "inc-1", "checkpoint_id": after_tools["id"]}}
    ev = list(app.stream(None, fork_cfg))
    new = app.get_state_history(CFG)
    return w, ev, hist, new, after_tools


t("6 time-travel: stream(None, old checkpoint) re-runs only what came after it", lambda: (
    (lambda w, ev, hist, new, at: [list(e)[0] for e in ev] == ["agent"] and w.model_calls == 3
     and new[0]["values"]["messages"][-1]["content"] == "forked answer")(*time_travel()), str(time_travel()[1])))
t("6 time-travel forks: old checkpoints untouched, the new one's parent is the fork point", lambda: (
    (lambda w, ev, hist, new, at: len(new) == 5 and new[0]["parent_id"] == at["id"] and new[1:] == hist)(*time_travel()), ""))

# ---- 7 update_state ----
def denied():
    w = World([call("c1", "restart_service", service="payments"), final("ok, I won't restart; escalating")])
    app = react(w, interrupt_before=["tools"])
    list(app.stream(Q, CFG))
    app.update_state(CFG, {"messages": [{"role": "tool", "tool_call_id": "c1", "content": "DENIED by on-call"}]},
                     as_node="tools")
    st = app.get_state(CFG)
    ev = list(app.stream(Command(resume=True), CFG))
    return w, st, ev, app


t("7 deny: update_state(as_node='tools') writes the rejection and moves next to 'agent'", lambda: (
    (lambda w, st, ev, app: st["next"] == "agent" and st["values"]["messages"][-1]["content"] == "DENIED by on-call")(*denied()),
    str(denied()[1]["next"])))
t("7 after the deny the restart never runs; the model answers", lambda: (
    (lambda w, st, ev, app: w.side_effects == 0 and [list(e)[0] for e in ev] == ["agent"]
     and app.get_state(CFG)["values"]["messages"][-1]["content"].startswith("ok, I won't"))(*denied()), ""))


def edit_args():
    w = World([call("c1", "restart_service", service="payments"), final()])
    app = react(w, interrupt_before=["tools"])
    list(app.stream(Q, CFG))
    fixed = call("c1", "restart_service", service="payments-canary")      # same message id "a-c1" -> replaces
    app.update_state(CFG, {"messages": [fixed]})
    st = app.get_state(CFG)
    return st, len(app.get_state_history(CFG))


t("7 edit: same message id replaces the pending call; next stays 'tools'; a new checkpoint is written", lambda: (
    (lambda st, n: st["next"] == "tools" and len(st["values"]["messages"]) == 2
     and st["values"]["messages"][-1]["tool_calls"][0]["args"] == {"service": "payments-canary"} and n == 3)(*edit_args()),
    str(edit_args())))
t("7 update_state with no checkpoint -> ValueError", lambda: (
    raises(lambda: react(World([])).update_state({"configurable": {"thread_id": "ghost"}}, {"x": 1})), ""))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
