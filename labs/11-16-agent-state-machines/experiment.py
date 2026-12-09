# Lesson 11/16 Use It: my runtime vs real LangGraph, then an approval that survives a process restart.
# Lesson text: phases/11-llm-engineering/16-langgraph-state-machines/docs/en.md
# Part 1 runs the same scripted ReAct graph on my_graph.py and on LangGraph (no LLM).
# Part 2 is a small SRE agent on llama3.2 (Ollama) built on MY runtime with a file-backed checkpointer:
#   one process pauses before restart_service and EXITS; a brand-new process approves (or denies) and finishes.
#   python labs/11-16-agent-state-machines/experiment.py --check            (TODOs 8-9, no LLM)
#   python labs/11-16-agent-state-machines/experiment.py part1
#   python labs/11-16-agent-state-machines/experiment.py part2 start "<request>"
#   python labs/11-16-agent-state-machines/experiment.py part2 approve | deny | show
import json
import os
import sys
import itertools
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_graph import (  # noqa: E402
    END, INTERRUPT, Command, MemorySaver, StateGraph, add_messages,
)

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(HERE, "checkpoints.json")


def tool_calls(m):
    """Tool calls of a message, whether it's my dict or a LangChain message object."""
    return (m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)) or []


# ===========================================================================
# Part 1 (given): the same scenarios on both runtimes
# ===========================================================================
class World:
    """A scripted 'model' + fake SRE tools. side_effects counts real restarts."""

    def __init__(self, script):
        self.script, self.model_calls, self.side_effects = list(script), 0, 0

    def agent(self, state):
        self.model_calls += 1
        return {"messages": [self.script.pop(0)]}

    def tools(self, state):
        out = []
        for c in tool_calls(state["messages"][-1]):
            self.side_effects += c["name"] == "restart_service"
            out.append({"role": "tool", "tool_call_id": c["id"], "content": f"{c['name']} ok"})
        return {"messages": out}


def call(i, name="get_logs", **args):
    return {"role": "assistant", "content": "", "id": f"a-{i}", "tool_calls": [{"id": i, "name": name, "args": args}]}


def final(text):
    return {"role": "assistant", "content": text}


Q = {"messages": [{"role": "user", "content": "why is payments slow?"}]}
CFG = {"configurable": {"thread_id": "inc-1"}}


class Mine:
    name = "my_graph"

    def build(self, w, interrupt=(), reducer=True):
        g = StateGraph(reducers={"messages": add_messages} if reducer else {})
        g.add_node("agent", w.agent)
        g.add_node("tools", w.tools)
        g.set_entry_point("agent")
        g.add_conditional_edges("agent", lambda s: "tools" if tool_calls(s["messages"][-1]) else END,
                                {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=MemorySaver(), interrupt_before=interrupt)

    def stream(self, app, inp, cfg=CFG):
        return app.stream(inp, cfg)

    def resume(self):
        return Command(resume=True)

    def history(self, app):
        return [(h["next"], len(h["values"].get("messages", [])), h["id"]) for h in app.get_state_history(CFG)]

    def fork_config(self, app, at):
        return {"configurable": {"thread_id": "inc-1", "checkpoint_id": at}}

    def last(self, app):
        m = app.get_state(CFG)["values"]["messages"]
        return len(m), m[-1]["content"]

    def update(self, app, upd, as_node):
        app.update_state(CFG, upd, as_node=as_node)


class Real:
    name = "LangGraph"

    def __init__(self):
        from typing import Annotated, TypedDict
        from langgraph.graph import StateGraph as LG, END as LEND
        from langgraph.graph.message import add_messages as lg_add
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.types import Command as LCommand

        class S(TypedDict):
            messages: Annotated[list, lg_add]

        class NoReducer(TypedDict):
            messages: list

        self.LG, self.LEND, self.Saver, self.LCommand, self.S, self.NoReducer = LG, LEND, InMemorySaver, LCommand, S, NoReducer

    def build(self, w, interrupt=(), reducer=True):
        g = self.LG(self.S if reducer else self.NoReducer)
        g.add_node("agent", w.agent)
        g.add_node("tools", w.tools)
        g.set_entry_point("agent")
        g.add_conditional_edges("agent", lambda s: "tools" if tool_calls(s["messages"][-1]) else self.LEND,
                                {"tools": "tools", self.LEND: self.LEND})
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=self.Saver(), interrupt_before=list(interrupt))

    def stream(self, app, inp, cfg=CFG):
        return app.stream(inp, cfg, stream_mode="updates")

    def resume(self):
        return self.LCommand(resume=True)

    def history(self, app):
        return [(s.next, len(s.values.get("messages", [])), s.config) for s in app.get_state_history(CFG)]

    def fork_config(self, app, at):
        return at

    def last(self, app):
        m = app.get_state(CFG).values["messages"]
        c = m[-1]
        return len(m), c["content"] if isinstance(c, dict) else c.content

    def update(self, app, upd, as_node):
        app.update_state(CFG, upd, as_node=as_node)


def scenarios(rt):
    out = {}
    names = lambda ev: [list(e)[0] for e in ev]  # noqa: E731

    w = World([call("c1", service="payments"), final("healthy")])
    app = rt.build(w)
    out["a. full run: events"] = names(list(rt.stream(app, Q)))
    h = rt.history(app)
    out["b. full run: checkpoints in history"] = len(h)

    w = World([call("c1", "restart_service", service="payments"), final("restarted")])
    app = rt.build(w, interrupt=["tools"])
    ev = list(rt.stream(app, Q))
    out["c. interrupt: last event"] = ev[-1]
    out["d. interrupt: restarts so far"] = w.side_effects
    rt.stream(app, rt.resume())                      # the generator trap: never iterated
    out["e. stream(resume) NOT iterated: restarts"] = w.side_effects
    out["f. resume, iterated: events"] = names(list(rt.stream(app, rt.resume())))
    out["g. resume, iterated: restarts"] = w.side_effects
    try:
        out["h. resume a FINISHED thread"] = f"returns {list(rt.stream(app, rt.resume()))}, restarts {w.side_effects}"
    except Exception as e:
        out["h. resume a FINISHED thread"] = f"raises {type(e).__name__}, restarts {w.side_effects}"

    w = World([call("c1", "restart_service", service="payments"), final("won't restart")])
    app = rt.build(w, interrupt=["tools"])
    list(rt.stream(app, Q))
    rt.update(app, {"messages": [{"role": "tool", "tool_call_id": "c1", "content": "DENIED by on-call"}]}, "tools")
    out["i. deny: events after resume"] = names(list(rt.stream(app, rt.resume())))
    out["j. deny: restarts"] = w.side_effects

    w = World([call("c1", service="payments"), final("first"), final("forked")])
    app = rt.build(w)
    list(rt.stream(app, Q))
    h = rt.history(app)
    at = [x for x in h if x[0] in ("agent", ("agent",)) and x[1] == 3][0][2]   # after tools ran, before the 2nd model call
    ev = list(rt.stream(app, None, rt.fork_config(app, at)))
    out["k. fork from 'after tools': events"] = names(ev)
    out["l. fork: history before -> after"] = f"{len(h)} -> {len(rt.history(app))}"
    out["m. fork: latest answer, total model calls"] = f"{rt.last(app)[1]!r}, {w.model_calls}"

    w = World([call("c1", service="payments"), final("healthy")])
    app = rt.build(w, reducer=False)
    list(rt.stream(app, Q))
    out["n. NO reducer on messages: final message count"] = rt.last(app)[0]
    return out


def part1():
    mine, real = scenarios(Mine()), scenarios(Real())
    width = max(len(k) for k in mine)
    print(f"{'scenario':<{width}}  {'my_graph':<34}  LangGraph")
    for k in mine:
        print(f"{k:<{width}}  {str(mine[k]):<34}  {real[k]}")


# ===========================================================================
# Part 2: an SRE agent on llama3.2 whose approval survives a restart
# ===========================================================================
class FileSaver(MemorySaver):
    # TODO 8: a checkpointer that survives the process. Same API as MemorySaver.
    #   __init__(path): start like MemorySaver, then if the file exists, load self.threads from it (JSON).
    #     Careful: self._ids restarts at 1 in a new process. If the file already holds cp-1..cp-7, the next
    #     put must NOT reuse "cp-1" (get(checkpoint_id) would then find the old one). Continue after the
    #     largest id in the file: itertools.count(start).
    #   put(...): do what MemorySaver.put does, then write ALL threads to the file and return the checkpoint.
    #     Write to path + ".tmp" first, then os.replace() it over the real file, so a crash mid-write can't
    #     leave a half-written JSON behind.
    def __init__(self,path):
        super().__init__()
        self.path = path
        if os.path.exists(self.path):
            with open(self.path, "r") as f:
                self.threads = json.load(f)

        max_id = 0
        for checkpoints in self.threads.values():
            for checkpoint in checkpoints:
                id = int(checkpoint["id"].split("-")[1])
                max_id = max(max_id, id)
        self._ids = itertools.count(max_id+1)

    def put(self,thread_id, values, next_node, parent_id, step):
        checkpoint = super().put(
            thread_id, values, next_node, parent_id, step
        )
        tmp_path = self.path + ".tmp"
        with open(tmp_path,"w") as f:
            json.dump(self.threads,f)
        os.replace(tmp_path,self.path)
        return checkpoint



DESTRUCTIVE = {"restart_service"}


def route_agent(state):
    # TODO 9: where to go after the model speaks.
    #   No tool calls -> END. Any call to a DESTRUCTIVE tool -> "risky_tools". Otherwise -> "safe_tools".
    #   (Only risky_tools is in interrupt_before, so a status check never waits for a human.)
    last_message = state["messages"][-1]
    calls = tool_calls(last_message)
    if not calls:
        return END
    if any(call["name"] in DESTRUCTIVE for call in calls):
        return "risky_tools"
    return "safe_tools"


SERVICES = {"payments": "DOWN (crash loop, 14 restarts by k8s in 10 min)", "search": "OK", "auth": "DEGRADED (p95 2.1 s)"}
LLM_TOOLS = [
    {"type": "function", "function": {"name": "get_service_status", "description": "Current health of a service.",
                                      "parameters": {"type": "object", "properties": {"service": {"type": "string"}},
                                                     "required": ["service"]}}},
    {"type": "function", "function": {"name": "restart_service", "description": "Restart a service. Needs human approval.",
                                      "parameters": {"type": "object", "properties": {"service": {"type": "string"}},
                                                     "required": ["service"]}}},
]
SYSTEM = ("You are an SRE assistant for services payments, search and auth. Use the tools. "
          "After a tool result, reply to the user in one or two sentences.")
COUNTS = {"model_calls": 0, "tool_runs": 0}


def to_ollama(messages):
    out = [{"role": "system", "content": SYSTEM}]
    for m in messages:
        o = {"role": m["role"], "content": m.get("content", "")}
        if m.get("tool_calls"):
            o["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["args"]}} for c in m["tool_calls"]]
        out.append(o)
    return out


def agent(state):
    COUNTS["model_calls"] += 1
    body = json.dumps({"model": "llama3.2", "messages": to_ollama(state["messages"]), "tools": LLM_TOOLS,
                       "stream": False, "options": {"temperature": 0, "num_ctx": 4096}}).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(req, timeout=300))["message"]
    n = len(state["messages"])
    calls = [{"id": f"call-{n}-{i}", "name": c["function"]["name"], "args": c["function"]["arguments"]}
             for i, c in enumerate(msg.get("tool_calls") or [])]
    out = {"role": "assistant", "content": msg.get("content", ""), "id": f"msg-{n}"}
    if calls:
        out["tool_calls"] = calls
    return {"messages": [out]}


def run_tools(state):
    out = []
    for c in tool_calls(state["messages"][-1]):
        COUNTS["tool_runs"] += 1
        svc = c["args"].get("service", "?")
        if c["name"] == "get_service_status":
            res = SERVICES.get(svc, "unknown service")
        elif c["name"] == "restart_service":
            res = f"{svc} restarted at pid {os.getpid()}"
            with open(os.path.join(HERE, "restarts.log"), "a") as f:   # the real side effect: count these lines
                f.write(res + "\n")
        else:
            res = "unknown tool"
        out.append({"role": "tool", "tool_call_id": c["id"], "content": res})
    return {"messages": out}


def sre_app():
    g = StateGraph(reducers={"messages": add_messages})
    g.add_node("agent", agent)
    g.add_node("safe_tools", run_tools)
    g.add_node("risky_tools", run_tools)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", route_agent, {"safe_tools": "safe_tools", "risky_tools": "risky_tools", END: END})
    g.add_edge("safe_tools", "agent")
    g.add_edge("risky_tools", "agent")
    return g.compile(checkpointer=FileSaver(STATE_FILE), interrupt_before=["risky_tools"])


def show_events(events):
    for e in events:
        for node, upd in e.items():
            if node == INTERRUPT:
                print(f"  PAUSED before {upd}")
                continue
            for m in upd.get("messages", []):
                calls = ", ".join(f"{c['name']}({c['args']})" for c in m.get("tool_calls", []))
                print(f"  [{node}] {m['role']}: {(m.get('content') or '')[:90]!r} {('-> ' + calls) if calls else ''}")


def part2(cmd, request=None):
    if cmd == "start":                 # a fresh incident: wipe the old thread BEFORE the saver loads the file
        for f in (STATE_FILE, os.path.join(HERE, "restarts.log")):
            if os.path.exists(f):
                os.remove(f)
    app = sre_app()
    cfg = {"configurable": {"thread_id": "incident-42"}}
    print(f"process pid {os.getpid()}")
    if cmd == "start":
        show_events(app.stream({"messages": [{"role": "user", "content": request}]}, cfg))
    elif cmd in ("approve", "deny"):
        st = app.get_state(cfg)
        if not st or st["next"] != "risky_tools":
            print(f"nothing waiting for approval (next = {st and st['next']})")
            return
        pending = tool_calls(st["values"]["messages"][-1])
        print("  pending:", ", ".join(f"{c['name']}({c['args']})" for c in pending))
        if cmd == "deny":
            app.update_state(cfg, {"messages": [{"role": "tool", "tool_call_id": c["id"], "content": "DENIED by on-call"}
                                                for c in pending]}, as_node="risky_tools")
        show_events(app.stream(Command(resume=True), cfg))
    st = app.get_state(cfg)
    log = os.path.join(HERE, "restarts.log")
    restarts = open(log).read().count("\n") if os.path.exists(log) else 0
    print(f"this process: model calls {COUNTS['model_calls']}, tool runs {COUNTS['tool_runs']} | "
          f"thread: next = {st['next']}, checkpoints = {len(app.get_state_history(cfg))}, restarts.log lines = {restarts}")


# ===========================================================================
# Self-checks for TODOs 8-9
# ===========================================================================
def check():
    import tempfile
    ok = []

    def t(name, cond, detail=""):
        ok.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"   ({detail})"))

    try:
        d = tempfile.mkdtemp()
        p = os.path.join(d, "cp.json")
        s1 = FileSaver(p)
        a = s1.put("t", {"x": [1]}, "agent", None, 0)
        b = s1.put("t", {"x": [1, 2]}, "tools", a["id"], 1)
        s2 = FileSaver(p)   # a "new process"
        t("8 a new FileSaver on the same file sees the old checkpoints",
          s2.get("t") == b and [c["id"] for c in s2.list("t")] == [b["id"], a["id"]], s2.list("t"))
        c = s2.put("t", {"x": []}, END, b["id"], 2)
        t("8 ids continue after a reload (no reused cp-1)", c["id"] not in (a["id"], b["id"]) and s2.get("t", a["id"]) == a,
          c["id"])
        t("8 every put is on disk at once, and no .tmp file is left behind",
          FileSaver(p).get("t") == c and not os.path.exists(p + ".tmp"), "")
        t("8 a missing file means an empty saver", FileSaver(os.path.join(d, "none.json")).get("t") is None, "")
        m = lambda *calls: {"messages": [{"role": "assistant", "tool_calls": [{"id": "1", "name": n, "args": {}} for n in calls]}]}  # noqa: E731
        t("9 routing: no calls / status / restart / mixed",
          [route_agent({"messages": [{"role": "assistant", "content": "hi"}]}), route_agent(m("get_service_status")),
           route_agent(m("restart_service")), route_agent(m("get_service_status", "restart_service"))]
          == [END, "safe_tools", "risky_tools", "risky_tools"], "")
    except Exception as e:
        t("TODOs 8-9 run without crashing", False, f"{type(e).__name__}: {e}")
    print(f"\n{sum(ok)}/{len(ok)} checks passed")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "--check":
        check()
    elif args[0] == "part1":
        part1()
    elif args[0] == "part2":
        part2(args[1], " ".join(args[2:]) or None)
