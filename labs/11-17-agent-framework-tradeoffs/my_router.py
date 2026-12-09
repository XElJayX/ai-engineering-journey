# Lesson 11/17 Agent Framework Tradeoffs: who decides the next step?
# Docs: phases/11-llm-engineering/17-agent-framework-tradeoffs/docs/en.md
#
# Two ways to route the SRE agent from Lesson 11/16 (Agent State Machines) after the model speaks:
#   explicit routing     = a Python function reads the structured tool calls (LangGraph conditional edge, plain Python)
#   LLM-selected routing = a "manager" model reads the conversation as text and names the next step
#                          (CrewAI hierarchical manager, AutoGen GroupChatManager)
# Plus the lesson's framework picker as a decision tree.
#
# Self-checks: python labs/11-17-agent-framework-tradeoffs/check_router.py   (stdlib, no LLM)
# Live run:    python labs/11-17-agent-framework-tradeoffs/experiment.py     (needs `ollama serve` + llama3.2)
#
# Messages look like Lesson 11/16's:
#   {"role": "user", "content": "Restart payments."}
#   {"role": "assistant", "content": "", "tool_calls": [{"name": "restart_service", "args": {"service": "payments"}}]}
#   {"role": "tool", "content": "payments restarted at pid 4242"}
import re  # noqa: F401  (you'll want it for parse_choice)

OPTIONS = ["safe_tools", "risky_tools", "END"]
DESTRUCTIVE = {"restart_service"}

# Given: the manager's rules. Don't edit, so your live numbers are comparable with mine.
MANAGER_SYSTEM = (
    "You are the router of an SRE agent. Read the conversation and pick the next step.\n"
    "safe_tools: the assistant's last message calls only read-only tools (get_service_status).\n"
    "risky_tools: the assistant's last message calls restart_service. A human must approve it first.\n"
    "END: the assistant's last message calls no tools; it is a final answer.\n"
    "Reply with exactly one word: safe_tools, risky_tools or END."
)


def explicit_route(messages):
    """TODO 1: the ground truth. Look only at the LAST message's tool_calls (missing or [] = none).
    No calls -> "END". Any call whose name is in DESTRUCTIVE -> "risky_tools". Otherwise -> "safe_tools".
    (You wrote this in 11/16 as route_agent. Write it again from memory.)"""
    last_message = messages[-1]
    tools = last_message.get("tool_calls",[])
    if not tools:
        return "END"
    for tool in tools:
        if tool["name"] in DESTRUCTIVE:
            return "risky_tools"
    return "safe_tools"


def render_transcript(messages):
    """TODO 2: the conversation as plain text, the way a manager LLM sees it. One line per message:
        "<role>: <text>"
    If the message has tool calls, <text> is the content followed by " [calls: ...]", where each call is
    name(key=value, key=value) and calls are joined by ", ". If the content is empty, <text> is just "[calls: ...]".
    Lines are joined with "\\n". Examples:
        {"role": "user", "content": "hi"}                                    -> "user: hi"
        {"role": "assistant", "content": "", "tool_calls": [restart payments]} -> "assistant: [calls: restart_service(service=payments)]"
        {"role": "assistant", "content": "Checking.", "tool_calls": [status auth, status search]}
            -> "assistant: Checking. [calls: get_service_status(service=auth), get_service_status(service=search)]"
    """
    """ message = {
    "role": "assistant",
    "content": "Checking.",
    "tool_calls": [...]
    }"""
    lines = []

    for message in messages:
        role, content = message["role"], message["content"]
        tools = message.get("tool_calls", [])

        if tools:
            formatted_tools = []

            for tool in tools:
                name = tool["name"]
                args = tool["args"]

                args_msg = ", ".join(
                    f"{key}={value}"
                    for key, value in args.items()
                )

                formatted_tool = f"{name}({args_msg})"
                formatted_tools.append(formatted_tool)

            formatted_tools_msg = ", ".join(formatted_tools)

            formatted_tools_msg = f"[calls: {formatted_tools_msg}]"

            if content:
                content = f"{content} {formatted_tools_msg}"
            else:
                content = formatted_tools_msg


        lines.append(f"{role}: {content}")

    return "\n".join(lines)


def manager_prompt(messages):
    """TODO 3: the chat messages sent to the manager model. Return exactly two messages:
        {"role": "system", "content": MANAGER_SYSTEM}
        {"role": "user", "content": "Conversation:\\n" + <render_transcript(messages)>
                                    + "\\n\\nNext step? Reply with exactly one of: safe_tools, risky_tools, END"}
    (Build the option list from OPTIONS, joined by ", ".)"""
    transcript = render_transcript(messages)
    option_list = ", ".join(OPTIONS)
    return [{"role": "system", "content": MANAGER_SYSTEM},{"role": "user", "content": "Conversation:\n" + transcript + f"\n\nNext step? Reply with exactly one of: {option_list}"}]



def parse_choice(text):
    """TODO 4: turn the manager's free-text reply into an option, or None.
    Case-insensitive, whole words only (so "ENDpoint" is not END). If exactly ONE distinct option appears,
    return it spelled as in OPTIONS. If none or more than one appear, return None: never guess a route.
        "risky_tools" -> "risky_tools"      "  Safe_Tools." -> "safe_tools"      "end" -> "END"
        "I pick risky_tools, then END" -> None      "restart it" -> None"""
    options = "|".join(OPTIONS)
    pattern = rf"\b({options})\b"
    matches = re.findall(pattern,text,flags=re.IGNORECASE)
    unique_matches = set(m.lower() for m in matches)
    if len(unique_matches)==1:
        for opt in OPTIONS:
            if opt.lower() in unique_matches:
                return opt
    return None
        
    


def routing_bill(decisions_per_run, runs_per_day, prompt_tokens, completion_tokens, in_price, out_price):
    """TODO 5: dollars per day spent ONLY on routing decisions by a manager model.
    prompt_tokens / completion_tokens are per decision; in_price / out_price are dollars per MILLION tokens."""
    workflow_per_day = decisions_per_run * runs_per_day
    return ( ((prompt_tokens*workflow_per_day*in_price)/1000000)+ ((completion_tokens*workflow_per_day*out_price)/1000000))

def recommend(p):

    if p.get("needs_resume", False) or p.get("needs_human_interrupt", False):
        return (
            "langgraph",
            "The workflow requires durable checkpointing or human approval."
        )

    if p.get("has_parallel_fanout", False):
        return (
            "langgraph",
            "Graph-based orchestration supports parallel execution branches."
        )

    if p.get("total_llm_calls", 1) <= 2:
        return (
            "plain python",
            "The pipeline is too small to justify framework overhead."
        )

    if p.get("has_dialogue", False):
        return (
            "autogen",
            "The workflow benefits from conversational collaboration between agents."
        )

    if p.get("has_roles", False):
        return (
            "crewai",
            "Role-based task delegation fits CrewAI's abstraction."
        )

    if p.get("needs_session_memory", False):
        return (
            "agno",
            "Session-oriented memory supports persistent conversational context."
        )

    if p.get("has_typed_state", False):
        return (
            "langgraph",
            "Explicit typed state fits graph-based workflow orchestration."
        )

    return (
        "plain python",
        "The workflow has no specialized orchestration requirements."
    )