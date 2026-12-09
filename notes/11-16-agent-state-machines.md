# 11/16 Agent State Machines — Graphs, Nodes, Checkpoints

> An agent is a graph: **nodes** (functions that return a partial update), **edges** (static or conditional), and a shared **state** whose fields merge through **reducers**. A **checkpointer** saves the state after every step under a `thread_id`, so a run can pause before a risky node, survive the process dying, and resume, rewind or fork later. I built the runtime myself (StateGraph, `add_messages`, MemorySaver, interrupts, `update_state`, time travel), compared it scenario by scenario with LangGraph 1.3.0, then ran a live llama3.2 SRE agent with a human approval step, where each command ran in a different process:
> - My runtime and LangGraph matched on **14 scenarios**. They differed only in bookkeeping: LangGraph saves an extra `__start__` checkpoint (5 vs 4 per run), and resuming a finished thread **raises** in mine but returns `[]` in LangGraph.
> - `stream(None, config)` that is **never iterated** ran nothing: restarts 0. A generator is a promise, not an action.
> - `start` in one process and `approve` in another: the approving process had never seen the conversation and continued from `checkpoints.json` alone. It made 1 model call and 1 restart. A second `approve` did nothing (`next = __end__`), so a double click is harmless.
> - **After a DENY, llama3.2 told the user "The payments service has been restarted, but the 503 errors persist."** Restarts: 0. The safeguard held, and the model's report of what happened was false. Status shown to people must come from state and logs, not from the model's words.

**Done:** 2026-12-08 · Quiz 5/5 · Route row 18 of 109
**Lesson:** [phases/11-llm-engineering/16-langgraph-state-machines](../phases/11-llm-engineering/16-langgraph-state-machines/)
**My code:**
- [`labs/11-16-agent-state-machines/my_graph.py`](../labs/11-16-agent-state-machines/my_graph.py), 37/37 checks. It contains:
  - `add_messages`: append, or replace a message with the same id.
  - `apply_update`: copy the state, then reducer-or-overwrite per field.
  - `MemorySaver`: deep copies in and out, ids `cp-1, cp-2, …`, each checkpoint linked to its parent.
  - `compile`: validates the entry point, every edge source/target, path maps, dead ends, conflicting edges, interrupt node names, and that interrupts need a checkpointer.
  - `stream`: dict input (new run) or `None`/`Command` (resume, skips the interrupt once), one checkpoint per node, `{"__interrupt__": next}` at a pause, `recursion_limit`.
  - `update_state(as_node=…)`: write a value as if a node produced it, then route from that node (used for deny and edit).
- [`experiment.py`](../labs/11-16-agent-state-machines/experiment.py): my `FileSaver` (JSON load, ids continue after the largest saved one, `.tmp` + `os.replace` write) and `route_agent` (END / `risky_tools` / `safe_tools`). Part 1 = same graph on mine vs LangGraph; Part 2 = live llama3.2 SRE agent.

**Run it:** `python labs/11-16-agent-state-machines/check_graph.py` (stdlib), then `python labs/11-16-agent-state-machines/experiment.py --check`, `part1` (needs langgraph), and `part2 start "…"` / `approve` / `deny` / `show` in separate runs (needs `ollama serve` with llama3.2).

---

## Remember these 3 things

1. **State + reducers + checkpoints = an agent you can stop.**
   - Nodes return only the fields they change. The reducer decides how a change merges: `add_messages` appends (or replaces by id); no reducer overwrites. With no reducer, my run ended with **1** message.
   - A checkpoint is saved after **every** step, including the input step. My runtime: 2 at the pause, 4 at the end. LangGraph adds `__start__`: 3 and 5.
   - `thread_id` picks the conversation; `checkpoint_id` picks a point in it. Same thread + older checkpoint id = time travel; a new value there = a fork, and the old branch stays in history (4 → 5 mine, 5 → 7 LangGraph).
2. **Put the human in the graph, not in the prompt.**
   - `interrupt_before=["risky_tools"]` pauses after the model asks for a restart and before it runs. `interrupt_after` would ask for approval of something already done.
   - The interrupt works per **node**, so split tools by risk: a conditional edge sends `restart_service` to `risky_tools` (paused) and `get_service_status` to `safe_tools` (never waits).
   - Approve = resume with `None`. Deny = `update_state(..., as_node="risky_tools")` with a "denied" tool result, then resume: the tool never runs, the agent sees the denial.
   - A second approve on a finished thread does nothing, because `next = __end__`. The checkpoint is what makes approval idempotent.
3. **The model's words are not the system's state.**
   - After a deny, llama3.2 said "The payments service has been restarted". `restarts.log` had 0 lines and `tool runs` was 0. It repeated with the same text.
   - Anything that reports status (Slack, a ticket, a dashboard) reads state and side-effect logs, never the final assistant message.
   - And `stream()` is a generator: if nothing iterates it, nothing runs. An approve handler that calls `app.stream(None, config)` and returns has approved nothing.

## In plain English

A plain agent loop is a `while` loop in one Python process. If the process dies, or you want a human to say yes before something dangerous, the loop's memory is gone. A state machine writes the agent's whole situation to disk after every step: who said what, and which step comes next. Any process can pick it up from there.

Analogy: a **paper form that moves between desks**. Each desk (node) fills in its own boxes and stamps "next: desk X". If the next desk is "manager approval", the form sits in the tray until a manager signs it. The manager doesn't need to know how the form got there, and if they sign twice, the second signature does nothing, because the form already says "done". But the cover letter the clerk writes at the end can still be wrong. If you want to know whether the thing happened, check the stamps, not the letter.

---

## Worked example

**Setup (my live run, 2026-12-08):** llama3.2 on Ollama, temperature 0. Tools: `get_service_status`, `restart_service`. Graph: `agent → (route_agent) → risky_tools | safe_tools | END`, both tool nodes → `agent`, `interrupt_before=["risky_tools"]`, `FileSaver("checkpoints.json")`. Each command below is a **separate Python process**; a restart appends a line to `restarts.log`.

| Command | What ran in this process | Model calls | Tool runs | Checkpoints | restarts.log |
|---|---|---|---|---|---|
| `start "payments is throwing 503s. Restart the payments service."` | agent → asks `restart_service({'service': 'payments'})` → PAUSED | 1 | 0 | 2 | 0 |
| `approve` (new process) | risky_tools → agent: "The payments service has been restarted successfully…" | 1 | 1 | 4 | **1** |
| `approve` again | nothing: `next = __end__` | 0 | 0 | 4 | 1 |
| `start` (fresh) → `deny` | denial written as the tool's result → agent: **"The payments service has been restarted, but the 503 errors persist…"** | 1 | 0 | 4 | **0** |

**Part 1, the same scripted graph on both runtimes:**

| Scenario | Mine | LangGraph |
|---|---|---|
| Full run: events | agent, tools, agent | agent, tools, agent |
| Checkpoints after the full run | 4 | 5 (`__start__`) |
| Interrupt event | `{'__interrupt__': 'tools'}` | `{'__interrupt__': ()}` |
| `stream(None)` not iterated: restarts | 0 | 0 |
| Resume, iterated: events, restarts | tools, agent; 1 | tools, agent; 1 |
| Resume a finished thread | raises ValueError | returns `[]` |
| Deny: events, restarts | agent; 0 | agent; 0 |
| Fork from "after tools": history | 4 → 5 | 5 → 7 |
| No reducer on messages: final count | 1 | 1 |

---

## Formulas / cheat sheet

- **Checkpoints per run** = 1 (input) + 1 per node executed. LangGraph: +1 for `__start__`.
- **Resume:** `app.stream(None, {"configurable": {"thread_id": t}})`, and **iterate it** (`for ev in …` or `list(…)`).
- **Deny / edit:** `app.update_state(config, {"messages": [denial]}, as_node="risky_tools")`, then resume. The update is routed as if that node had run.
- **Time travel:** `config["configurable"]["checkpoint_id"] = old_id`. Input `None` = replay from there; a new value = fork.
- **History:** `app.get_state_history(config)` (newest first); `app.get_state(config).next` = what runs on resume (`()` / `__end__` = finished).
- **Loops:** `recursion_limit` caps the number of steps per run (LangGraph default 25).
- **Fan-out:** `Send(node, payload)` from a conditional edge runs N copies of a node in parallel; their outputs merge through the reducer.
- **Persistent checkpointer:** ids must keep counting after a restart (never reuse `cp-1`), and writes must be atomic (`.tmp` + `os.replace`).

---

## My code (what I wrote and why)

- **`add_messages`** builds an id → index map, so a message with an existing id replaces that one (how edits work) and anything else appends.
- **`apply_update`** copies the state first, so a node can never mutate a saved checkpoint by accident.
- **`MemorySaver`** deep-copies on `put` and on `get` for the same reason, and links each checkpoint to its parent: that chain is the history.
- **`compile`** fails early on graph mistakes (unknown node, an edge to nowhere, a node with no way out, an interrupt with no checkpointer) instead of at step 7 of a live run.
- **`stream`** is the runtime loop: pick the next node, check the recursion limit, pause if it's in `interrupt_before` (unless we're resuming past it), run it on a deep copy, merge, save, route.
- **`FileSaver`** reloads the JSON and starts its counter at the largest saved id + 1. Without that, a new process would write a second `cp-1` and `get("cp-1")` would return the wrong one.
- **`route_agent`**: no tool calls → `END`; any call in `DESTRUCTIVE` → `risky_tools`; else `safe_tools`. `any(...)` matters: one destructive call among several still needs approval.

**Small cleanups:**
- `compile` has an unused `router` variable from tuple unpacking. Use `_`.
- `update_state` should check `self.checkpointer is None` and raise a clear error.
- In `FileSaver`, `id` shadows a builtin. Call it `n`.

---

## Where this shows up in AI engineering

- **Project 2 (SRE agent):** this *is* its skeleton. Status checks run freely, restarts/rollbacks pause for an on-call human, the thread survives a pod restart, and the incident report is built from state + logs.
- **Project 1 (SEC RAG):** a multi-step research graph (retrieve → grade → rewrite query → answer) with a loop limit, where a checkpoint lets you replay a bad answer from the step where it went wrong.
- **Production agents** (LangGraph, Claude Agent SDK, Temporal-style workflows): durable state, human-in-the-loop, replay for debugging, and idempotent resumes are what separate a demo from something on call.
- **Interviews:** "How do you let a human approve an agent's action that may take hours?" → interrupt before the risky node, persist the checkpoint under a thread id, resume from any process; deny by writing the tool result; report from state, not from the model.

---

## Mistakes to avoid

- **Counting checkpoints per node only.** Predicted 1 at the pause; real **2** (mine) / **3** (LangGraph). The input is a step too.
- **Calling `stream()` and not iterating it.** Predicted restarts 1; real **0**. Nothing runs until something pulls events.
- **Thinking a resume of a finished thread "continues".** It has `next = __end__`: mine raises, LangGraph returns `[]`. Neither re-runs the tool.
- **Counting side effects across processes.** Predicted 2 restart lines; real **1**. `start` stopped before the tool; only `approve` ran it.
- **Trusting the model's summary after a deny.** Predicted "user denied"; real **"has been restarted"** with 0 restarts.

---

## Words

- **State / reducer**: the shared dict, and the per-field rule that merges a node's update (append vs overwrite).
- **Node / edge / conditional edge**: a step; a fixed next step; a function that picks the next step from the state.
- **Checkpointer / thread_id / checkpoint_id**: the store of saved states; which conversation; which point in it.
- **interrupt_before / interrupt_after**: pause before a node runs / after it has run.
- **update_state(as_node)**: inject a value as if a node returned it (deny, edit, human input).
- **Time travel / fork**: continue from an older checkpoint; the original branch stays.
- **Send**: dispatch N parallel copies of a node from one edge (map-reduce).
- **Idempotent**: doing it twice has the same effect as once.

## Connects to

- **11/09 Function Calling:** my `while` tool loop, cut into nodes with an edge back to the agent, plus `max_iters` → `recursion_limit`.
- **11/14 MCP:** the host approval gate there was in-memory and same-process; here the pause lives in a checkpoint and any process can approve.
- **11/12 Guardrails:** guardrails decide *whether* a call is allowed; the interrupt decides *who* allows it.
- **11/15 Prompt Caching:** every resumed turn resends the whole transcript, so keep the stable prefix stable.
- **Next, 11/17 Agent Framework Tradeoffs:** when a graph runtime earns its weight vs a plain loop.

---

## Self-test

1. **A run pauses before `tools`. How many checkpoints does my runtime have, and how many does LangGraph have? Why the difference?**
   <details><summary>Answer</summary>Mine **2** (input, after agent); LangGraph **3**, because it also saves a checkpoint for its `__start__` node.</details>
2. **An approve endpoint does `app.stream(None, config); return "approved"`. What happens?**
   <details><summary>Answer</summary>Nothing runs. `stream` returns a generator; without iteration no node executes and no checkpoint is written. The thread stays paused (restarts 0).</details>
3. **The on-call engineer clicks Approve twice. Does payments restart twice?**
   <details><summary>Answer</summary>No. After the first approve the thread's `next` is `__end__`; the second finds nothing waiting (mine raises, LangGraph returns `[]`, my CLI prints "nothing waiting for approval").</details>
4. **How do you deny a pending restart so the agent knows, and what can still go wrong?**
   <details><summary>Answer</summary>`update_state(config, {"messages": [tool result "DENIED…"]}, as_node="risky_tools")`, then resume; the tool never runs. What can go wrong: the model may still say it restarted (llama3.2 did). Report status from state/logs.</details>
5. **Why two tool nodes running the same function?**
   <details><summary>Answer</summary>`interrupt_before` is per node. Routing destructive calls to `risky_tools` and the rest to `safe_tools` pauses only the dangerous ones; a status check never waits for a human.</details>
6. **`FileSaver` restarts its id counter at 1 in a new process. What breaks?**
   <details><summary>Answer</summary>The next put writes a second `cp-1`. A lookup by checkpoint id (time travel, parent links) can return the old checkpoint instead of the new one. Fix: continue after the largest saved id.</details>
