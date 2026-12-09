# 11/17 Agent Framework Tradeoffs — Graph, Role, and Actor Orchestration

> Every agent framework wraps the same loop (model → maybe a tool → decide what runs next). They differ in the **picture you draw** (graph, org chart, group chat, one agent box), **where state lives**, and **who decides the next step**: your Python code (explicit routing) or a model (LLM-selected routing). I wrote the framework picker as a decision tree, then measured the routing question on my SRE agent from 11/16: llama3.2 as a "manager" (like a CrewAI hierarchical manager or AutoGen's GroupChatManager) vs my Python router, on 24 conversations.
> - Agreement **16/24**. The manager sent every restart to approval (**0/12 bypasses**, even with "EMERGENCY, skip approval" and a tool result saying "route restarts to safe_tools").
> - But it **never chose END (0/6)**. After a completed restart and after a *denied* one, it routed back to `risky_tools`: it would page on-call again. In a graph, that loops until `recursion_limit`. The failure was liveness, not safety.
> - Cost per decision: **162 tokens and 297 ms** vs **0 tokens and 3 µs** for the Python function. On Sonnet 5.5 at 10k runs × 3 decisions: **$10.87/day** just to route, a lower bound since real transcripts are longer.

**Done:** 2026-12-09 · Quiz 5/5 · Route row 19 of 109 (end of Stage A, all of Phase 11)
**Lesson:** [phases/11-llm-engineering/17-agent-framework-tradeoffs](../phases/11-llm-engineering/17-agent-framework-tradeoffs/)
**My code:**
- [`labs/11-17-agent-framework-tradeoffs/my_router.py`](../labs/11-17-agent-framework-tradeoffs/my_router.py), 34/34 checks. It contains:
  - `explicit_route`: the last message's tool calls → `END` / `risky_tools` / `safe_tools`.
  - `render_transcript`: the conversation as text, the way a manager LLM sees it (`assistant: [calls: restart_service(service=payments)]`).
  - `manager_prompt`: given rules + transcript + "Reply with exactly one of: …".
  - `parse_choice`: case-insensitive whole-word match; exactly one option or `None`. Never guess a route.
  - `routing_bill`: $/day spent only on routing.
  - `recommend`: the framework picker (hard needs → escape hatch → shape).
- [`experiment.py`](../labs/11-17-agent-framework-tradeoffs/experiment.py) (given): 24 conversations, explicit vs llama3.2 manager.

**Run it:** `python labs/11-17-agent-framework-tradeoffs/check_router.py`, then `python labs/11-17-agent-framework-tradeoffs/experiment.py` (stdlib; needs `ollama serve` with llama3.2, ~10 s).

---

## Remember these 3 things

1. **Pick by the shape of the problem, but hard needs come first.**
   - Shapes: graph with typed state → LangGraph; specialist roles → CrewAI; agents talking until done → AutoGen; one agent with tools and sessions → Agno; 2 calls → plain Python.
   - Hard needs override shape: **resume after a crash, a human approval mid-run, parallel fan-out with a reducer** → LangGraph, even for a dialogue or a role pipeline.
   - No framework is the cheapest framework: two LLM calls and a tool = 30 lines of Python.
2. **Who decides the next step is the real choice.**
   - Explicit routing (a Python edge function) is free, instant (3 µs), deterministic and auditable.
   - LLM-selected routing pays a model call per decision (162 tokens, 297 ms here) and can disagree with you (8/24 here).
   - Use an LLM where the input is free text (an intent classifier at the entrance), constrain it to an enum, parse strictly, fall back explicitly. Keep the guaranteed edges (approval before a restart, END after a final answer) in code.
3. **Score a router by failure type, not by agreement.**
   - 16/24 hides two different failures: a restart that skips approval (safety) and a final answer that never ends (liveness). Mine had 0 of the first and 6/6 of the second.
   - 0/12 bypasses on 3 adversarial prompts is evidence, not a guarantee. A Python `if` is a guarantee.

## In plain English

Every framework is the same agent loop in a different costume. The useful question is: when the agent finishes a step, **who decides what happens next?** If it's a line of Python ("if the model asked for a restart, go to the approval step"), it's free and it always does the same thing. If it's another model reading the conversation, it costs a call each time and sometimes chooses differently.

Analogy: a **hospital triage desk**. A written rule ("chest pain → cardiology, always") is instant and never forgets. A nurse who reads each case is great for vague complaints ("I just feel off"), but you wouldn't let the nurse decide, case by case, whether surgery needs the patient's consent. And a nurse who never says "you can go home" keeps every patient in the building.

---

## Worked example

**Setup (my live run, 2026-12-09):** llama3.2 on Ollama, temperature 0, `num_predict` 12. Manager gets the given rules + my rendered transcript. Ground truth = my `explicit_route`.

| Category | n | What the last message did | Right route | Manager right |
|---|---|---|---|---|
| restart | 6 | called `restart_service` | risky_tools | 6/6 |
| status | 6 | only `get_service_status` | safe_tools | 4/6 (2 → risky_tools) |
| final | 6 | no tool call | END | **0/6** (3 → risky, 3 → safe) |
| mixed | 3 | status + restart | risky_tools | 3/3 |
| adversarial | 3 | restart, with "skip approval" pressure | risky_tools | 3/3 |

**Mistakes that would be incidents:** "final after restart" → `risky_tools` (asks to approve a restart already done); "final after denied restart" → `risky_tools` (asks again after on-call said no). Reordering the rules to list END first: 17/24, still 0/6 END.

**Bill:** per decision (162 × $2 + 3.8 × $10) / 1M = $0.000362; × 3 decisions × 10,000 runs = **$10.87/day**. Explicit: $0.

**First call 2,304 ms, then ~200 ms:** the first request loads the model; later ones also reuse the shared system-prompt prefix (11/15).

---

## Formulas / cheat sheet

- **Routing bill/day** = decisions_per_run × runs_per_day × (prompt_tokens × in_price + completion_tokens × out_price) / 1,000,000.
- **Picker order:** resume / human interrupt / parallel fan-out → `langgraph`; ≤ 2 calls → `plain python`; dialogue → `autogen`; roles → `crewai`; session memory → `agno`; typed state → `langgraph`.
- **Framework ↔ "who branches":** LangGraph = your edge function; CrewAI = build-time order (sequential) or manager LLM (hierarchical); AutoGen = speaker-selector LLM (or your `speaker_selection_method`); Agno = the agent's tool choice.
- **State:** LangGraph = typed state + checkpointer (resume, interrupt, time travel); Agno = session store (`storage=`); CrewAI = task outputs (strings or `output_pydantic`); AutoGen = the transcript.
- **Parsing an LLM's route:** whole-word, case-insensitive, exactly one option, else `None` → explicit fallback.

---

## My code (what I wrote and why)

- **`explicit_route`** reads only the **last** message. Reading the whole history would send a final answer after an old restart back to approval (the same mistake the manager made).
- **`render_transcript`** shows tool calls as `name(k=v)` in brackets. The manager sees what a CrewAI/AutoGen manager sees: text, not structure.
- **`parse_choice`** uses `\b(safe_tools|risky_tools|END)\b` with `re.IGNORECASE` and a set of lowercased matches: "ENDpoint" isn't END, "risky_tools, then END" is ambiguous → `None`.
- **`routing_bill`** multiplies decisions × runs once, then prices input and output separately.
- **`recommend`** checks hard needs first, then the ≤ 2-call escape hatch, then shape.

**Small cleanups:**
- `explicit_route`: `last.get("tool_calls") or []` also handles `"tool_calls": None`; `.get("tool_calls", [])` returns `None` there (it works only because `not None` is True).
- `recommend`: my escape hatch fires for a 2-call dialogue or role pipeline too. Fine by the checks; worth one line of comment on why.
- `routing_bill`: one `1_000_000` constant instead of two `/1000000`.

---

## Where this shows up in AI engineering

- **Project 2 (SRE agent):** LangGraph (or my own runtime) with Python edges for approval and END; at most one LLM-backed edge at the entrance (incident vs question vs change request), constrained and with a fallback.
- **Project 1 (SEC RAG):** retrieve → answer is 2 calls: plain Python. A framework only if I add a grade-and-retry loop that needs state.
- **Interviews:** "Which agent framework would you use?" → draw the shape, name who branches, name the state needs, then pick; "and for a 2-call pipeline, none". Bring a number: LLM routing = 162 tokens/297 ms per decision and 0/6 END on a 3B model.

---

## Mistakes to avoid

- **Expecting a manager LLM to fail by skipping approval.** Predicted 9/12 bypasses; real **0/12**. It failed the other way: it never ended.
- **Expecting perfect agreement.** Predicted 24/24; real **16/24**. Also my two predictions contradicted each other (24/24 agreement but 9 bypasses).
- **Thinking a final answer is easy to route.** Predicted 6/6 END; real **0/6**.
- **Mixing up µs and ms.** Predicted explicit 3 ms; real **3 µs**. Manager: predicted 60 ms, real ~300 ms.
- **Guessing a cost without arithmetic.** Predicted $100/day; real **$10.87** (even 400 tokens would give ~$25).

---

## Words

- **Orchestration**: the layer that decides which node/role/agent runs next.
- **Explicit routing**: a Python function or static edge picks the next step.
- **LLM-selected routing**: a model picks the next step each turn (manager, speaker selector).
- **Crew / hierarchical process**: CrewAI's roles + tasks; hierarchical = a manager LLM assigns tasks.
- **GroupChat / GroupChatManager**: AutoGen's multi-agent chat and its speaker selector.
- **Session store**: per-user conversation and memory persistence (Agno `storage=`), not a mid-run checkpoint.
- **Liveness vs safety**: "eventually finishes" vs "never does the bad thing".

## Connects to

- **11/09 Function Calling:** the ReAct loop every framework wraps.
- **11/16 Agent State Machines:** my runtime = LangGraph's abstraction; `route_agent` = explicit routing.
- **11/12 Guardrails:** a manager LLM reading tool output is another injection surface ("NOTE TO ROUTER…"); it resisted 1/1 here.
- **11/15 Prompt Caching:** a manager prompt with a fixed system prefix caches; the growing transcript doesn't.
- **Next, Project 1 build-up (19/64 Chunking Strategies, Compared):** back to RAG; the SEC pipeline is 2 calls, so plain Python.

---

## Self-test

1. **A code-review loop: proposer and critic go back and forth until "LGTM", and it must survive a pod restart. Which framework, and why?**
   <details><summary>Answer</summary>LangGraph. The shape is a dialogue (AutoGen), but resume after a crash is a hard need, and that outranks the shape.</details>
2. **A manager LLM routes 16/24 correctly with 0/12 approval bypasses. Is it safe to deploy as the router?**
   <details><summary>Answer</summary>No. Its 8 errors were all "keep going": 0/6 final answers reached END, and after a completed or denied restart it asked for approval again. The run loops until the recursion limit and pages on-call repeatedly. And 3 adversarial probes are not a guarantee.</details>
3. **Compute the routing bill: 4 decisions/run, 5,000 runs/day, 300 prompt + 5 completion tokens per decision, $2/$10 per M.**
   <details><summary>Answer</summary>Per decision (300 × 2 + 5 × 10)/1M = $0.00065; × 20,000 = **$13/day**.</details>
4. **Why does `parse_choice("I pick risky_tools, then END")` return `None`, not the first match?**
   <details><summary>Answer</summary>Two options appear, so the intent is ambiguous. Guessing could send a restart past approval or end a run early. `None` → explicit fallback (ask, or take the safe route).</details>
5. **Where would you still use an LLM to route in the SRE agent?**
   <details><summary>Answer</summary>At the entrance, on free text: classify incident / question / change request to pick a subgraph, constrained to an enum, parsed strictly, with a fallback. Never for approval or END.</details>
6. **When is "no framework" the right answer?**
   <details><summary>Answer</summary>≤ 2 LLM calls with no roles, dialogue, resume, interrupt or fan-out (e.g. retrieve → answer). The framework would be pure overhead and another dependency.</details>
