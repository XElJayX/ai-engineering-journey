# Lesson 11/16 Agent State Machines: a small LangGraph-style runtime, written by hand.
# Lesson text: phases/11-llm-engineering/16-langgraph-state-machines/docs/en.md
# State + reducers, nodes, static and conditional edges, a checkpointer, interrupt_before + resume,
# update_state (approve / deny / edit), and time-travel forks.
# Run the self-checks: python labs/11-16-agent-state-machines/check_graph.py   (stdlib only, no LLM)
import copy
import itertools

END = "__end__"              # the special "stop" target of an edge
INTERRUPT = "__interrupt__"  # stream() yields {INTERRUPT: node_name} when it pauses before that node


class GraphRecursionError(RuntimeError):
    pass


class Command:
    """Pass Command(resume=True) as the input to stream() to continue a paused thread."""

    def __init__(self, resume=True):
        self.resume = resume


# Shapes used everywhere below
#   message     a dict: {"role": "user" | "assistant" | "tool", "content": "...", optional "id", "tool_calls", ...}
#   values      the graph state: a dict, e.g. {"messages": [...], "plan": [...]}
#   update      what a node returns: a PARTIAL dict, only the keys it changes, e.g. {"messages": [new_msg]}
#   reducers    {"messages": add_messages}: how to merge an update into a key. Keys without a reducer are overwritten.
#   checkpoint  {"id": "cp-7", "values": {...}, "next": "tools", "parent_id": "cp-6", "step": 3}
#               "next" = the node that runs next from here (END when the run finished)
#   config      {"configurable": {"thread_id": "inc-1"}}, plus optional "checkpoint_id" to target an older checkpoint


# ---------------------------------------------------------------------------
# TODO 1-2: reducers
# ---------------------------------------------------------------------------
def add_messages(left, right):
    # TODO 1: the reducer for a message list. Return a NEW list (never mutate `left`).
    #   - left may be None (treat as []). right may be one message or a list of messages.
    #   - A message in `right` whose "id" matches a message already in the list REPLACES it in place
    #     (this is how a human edits a pending tool call). Otherwise it is appended.
    result = list(left or [])
    
    if isinstance(right,dict):
        right = [right]

    id_to_idx = {
    msg["id"]: i
    for i, msg in enumerate(result)
    if msg.get("id") is not None
}
    
    for message in right:
        right_id = message.get("id")
        if right_id is not None: 
            if right_id in id_to_idx:
                index = id_to_idx[right_id]
                result[index] = message
            else:
                id_to_idx[right_id] = len(result)
                result.append(message)
        else:
            result.append(message)
    return result

    




def apply_update(values, update, reducers):
    # TODO 2: merge a node's partial update into the state. Return a NEW dict (don't touch `values`).
    #   For each key in update: reducers[key](old, new) if that key has a reducer, else overwrite.
    #   Keys not in the update stay as they are.
    values = values.copy()

    for key, item in update.items():
        if key in reducers:
            reduce = reducers[key]
            values[key] = reduce(values.get(key), item)
        else:
            values[key] = item

    return values


# ---------------------------------------------------------------------------
# TODO 3: the checkpointer
# ---------------------------------------------------------------------------
class MemorySaver:
    """Stores every checkpoint of every thread, oldest first. Real ones (Postgres, SQLite) do the same on disk."""

    def __init__(self):
        self.threads = {}                  # thread_id -> list of checkpoints, oldest first
        self._ids = itertools.count(1)     # next(self._ids) -> 1, 2, 3 ... : ids are "cp-1", "cp-2", ...

    def put(self, thread_id, values, next_node, parent_id, step):
        # TODO 3a: store a new checkpoint (shape above) at the end of the thread's list and return it.
        #   The id must be unique across ALL threads. Store a deep copy of values, and return a deep copy:
        #   if the caller mutates its dict later, the saved history must not change.
        c_id = f"cp-{next(self._ids)}"
        checkpoints = {
            "id" : c_id,
            "values" : copy.deepcopy(values),
            "next" : next_node,
            "parent_id" : parent_id,
            "step" : step
        }
        self.threads.setdefault(thread_id,[]).append(checkpoints)
        return copy.deepcopy(checkpoints)

    def get(self, thread_id, checkpoint_id=None):
        # TODO 3b: a deep copy of the latest checkpoint (checkpoint_id None) or the one with that id.
        history = self.threads.get(thread_id,[])
        if not history:
            return None

        if checkpoint_id is not None:
            for checkpoint in history:
                if checkpoint["id"] == checkpoint_id:
                    return copy.deepcopy(checkpoint)
            return None    
        return copy.deepcopy(history[-1])
        

    def list(self, thread_id):
        # TODO 3c: deep copies of all the thread's checkpoints, NEWEST first. Unknown thread -> [].
        if thread_id not in self.threads:
            return []
        return copy.deepcopy(self.threads[thread_id][::-1])
        


# ---------------------------------------------------------------------------
# The builder (given) + TODO 4 compile
# ---------------------------------------------------------------------------
class StateGraph:
    def __init__(self, reducers=None):
        self.reducers = dict(reducers or {})
        self.nodes = {}       # name -> fn(values) -> update dict
        self.edges = {}       # name -> next node name (or END)
        self.branches = {}    # name -> (router fn(values) -> key, path_map dict key -> node name, or None)
        self.entry = None

    def add_node(self, name, fn):
        if name == END or name in self.nodes:
            raise ValueError(f"bad or duplicate node name: {name}")
        self.nodes[name] = fn

    def add_edge(self, src, dst):
        self.edges[src] = dst

    def add_conditional_edges(self, src, router, path_map=None):
        self.branches[src] = (router, path_map)

    def set_entry_point(self, name):
        self.entry = name

    def compile(self, checkpointer=None, interrupt_before=(), recursion_limit=25):
        # TODO 4: catch wiring mistakes NOW, not 6 steps into a live incident. Raise ValueError if:
        #   - the entry point is missing or isn't a node
        #   - an edge or branch starts at a node that doesn't exist
        #   - a static edge, or a path_map value, points at something that is neither a node nor END
        #   - a node has no outgoing edge (dead end) or has BOTH a static and a conditional edge
        #   - interrupt_before names an unknown node, or is non-empty with no checkpointer (nowhere to pause to)
        # Then return CompiledGraph(self, checkpointer, tuple(interrupt_before), recursion_limit).
        if self.entry is None or self.entry not in self.nodes:
            raise ValueError("Invalid entry point")

        sources = set(self.edges) | set(self.branches)
        invalid_sources = []
        for src in sources:
            if src not in self.nodes:
                invalid_sources.append(src)
        if invalid_sources:
            raise ValueError(f"Invalid source nodes: {invalid_sources}")
        
        valid_targets = set(self.nodes) | {END}
        invalid_targets=[]
        for dst in self.edges.values():
            if dst not in valid_targets:
                invalid_targets.append(dst)
        
        invalid_cnd = []
        for src, (router,path_map) in self.branches.items():
            if path_map is not None:
                for path in path_map.values():
                    if path not in valid_targets:
                        invalid_cnd.append(path)

        if invalid_cnd:
            raise ValueError(f"Invalid Conditional edges: {invalid_cnd}")
        if invalid_targets:
            raise ValueError(f"Invalid target nodes: {invalid_targets}")

        for node in self.nodes:
            is_static = node in self.edges
            is_cond = node in self.branches

            if not is_cond and not is_static:
                raise ValueError(f"Deadend found on node: {node}")

            if is_cond and is_static:
                raise ValueError(f"Conflict found on node: {node}")
        

        for node in interrupt_before:
            if node not in self.nodes:
                raise ValueError(f"Invalid interrupt node: {node}")
        if interrupt_before and checkpointer is None:
            raise ValueError("Interrupts require a checkpointer")

        return CompiledGraph(
            self,
            checkpointer,
            tuple(interrupt_before),
            recursion_limit
        )


class CompiledGraph:
    def __init__(self, graph, checkpointer, interrupt_before, recursion_limit):
        self.g = graph
        self.checkpointer = checkpointer
        self.interrupt_before = interrupt_before
        self.recursion_limit = recursion_limit

    def _saver(self):
        """The checkpointer, or a throwaway one, so a graph without a checkpointer runs but remembers nothing."""
        return self.checkpointer if self.checkpointer is not None else MemorySaver()

    # -----------------------------------------------------------------------
    # TODO 5-7
    # -----------------------------------------------------------------------
    def _route(self, node, values):
        # TODO 5: which node runs after `node`, given the state AFTER it ran?
        #   Static edge -> its target. Conditional -> call the router; map its return value through path_map
        #   if there is one. A key missing from path_map, or a result that's neither a node nor END -> ValueError.
        if node in self.g.edges:
            return self.g.edges[node]
        
        router, pathmap = self.g.branches[node]
        decision = router(values)

        if pathmap is not None:
            if decision in pathmap:
                destination = pathmap[decision]
            else:
                raise ValueError("Invalid decision label")
        else:
            destination = decision
        if destination not in self.g.nodes and destination != END:
            raise ValueError("Invalid destination")
        return destination


    def stream(self, input, config):
        # TODO 6: the runtime. A generator: `yield {node_name: update}` after each node runs.
        #   Setup:
        #     saver = self._saver(); thread_id from config; prev = saver.get(thread_id, config's checkpoint_id or None)
        #   Three kinds of input:
        #     - None or a Command: continue from prev. ValueError if prev is None or prev["next"] == END.
        #       The first node may be in interrupt_before: run it anyway (that's what resuming means), ONCE.
        #     - a dict: a new input. values = apply_update(prev's values or {}, input, reducers), next = entry point.
        #       Save a checkpoint for it right away (parent = prev's id or None).
        #   Loop until next == END:
        #     - next in interrupt_before (and not the one you're resuming past): yield {INTERRUPT: next} and stop.
        #       Don't save anything here: the latest checkpoint already says next == that node.
        #     - more than recursion_limit node runs in this call -> raise GraphRecursionError
        #     - run the node on a DEEP COPY of values (a node that mutates its argument must not corrupt state),
        #       treat a None return as {}, apply the update, route to the next node,
        #       save a checkpoint (parent = the previous checkpoint's id, step = previous step + 1), yield {node: update}.
        #   Time-travel needs no special case: if config names an old checkpoint_id, you continue from THAT one,
        #   and the new checkpoints get appended to the thread with parents pointing back into the old history.
        saver = self._saver()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = config["configurable"].get("checkpoint_id")
        prev = saver.get(thread_id, checkpoint_id)

        if input is None or isinstance(input, Command):
            if prev is None:
                raise ValueError("No Checkpoint to resume")

            if prev["next"] == END:
                raise ValueError("No pending node")

            values = prev["values"]
            next_node = prev["next"]
            skip_interrupt = next_node in self.interrupt_before

        elif isinstance(input, dict):
            old_values = prev["values"] if prev is not None else {}

            values = apply_update(old_values, input, self.g.reducers)

            step = prev["step"] + 1 if prev is not None else 0
            next_node = self.g.entry
            parent_id = prev["id"] if prev is not None else None

            prev = saver.put(
                thread_id, values, next_node, parent_id, step
            )

            skip_interrupt = False

        else:
            raise ValueError("Invalid input type")

        node_runs =0
        while next_node != END:
            if next_node in self.interrupt_before and not skip_interrupt:
                yield {INTERRUPT: next_node}
                return

            skip_interrupt = False
            if node_runs >= self.recursion_limit:
                raise GraphRecursionError("Recursion limit exceeded")

            current_node = next_node
            node_fn = self.g.nodes[current_node]
            update = node_fn(copy.deepcopy(values))
            if update is None:
                update = {}
            values = apply_update(values, update, self.g.reducers)
            next_node = self._route(current_node, values)            
            node_runs+=1

            parent_id = prev["id"]
            step = prev["step"] + 1
            prev = saver.put(thread_id,values,next_node,parent_id,step)
            yield {current_node: update}

    def update_state(self, config, update, as_node=None):
        # TODO 7: a human changes the state of a (usually paused) thread.
        #   Load the checkpoint (latest, or config's checkpoint_id). None -> ValueError.
        #   Apply the update with the reducers. next = _route(as_node, new values) if as_node is given
        #   (= "pretend node as_node just produced this"), else keep the old next.
        #   Save it as a new checkpoint whose parent is the one you loaded.
        #   Return {"configurable": {"thread_id": ..., "checkpoint_id": <new id>}}.
        saver = self._saver()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = config["configurable"].get("checkpoint_id")
        prev = saver.get(thread_id, checkpoint_id)
        if prev is None:
            raise ValueError("No Checkpoint to update")
        old_values = prev["values"]
        values = apply_update(old_values, update, self.g.reducers)
        parent_id = prev["id"]
        step = prev["step"] + 1
        next_node = self._route(as_node, values) if as_node is not None else prev["next"]   
        new_checkpoint = saver.put(thread_id, values, next_node, parent_id, step)
        return {"configurable": {"thread_id": thread_id, "checkpoint_id": new_checkpoint["id"]}}


    # -----------------------------------------------------------------------
    # Given
    # -----------------------------------------------------------------------
    def invoke(self, input, config):
        for _ in self.stream(input, config):
            pass
        st = self.get_state(config)
        return st["values"] if st else None

    def get_state(self, config):
        if self.checkpointer is None:
            return None
        cp = self.checkpointer.get(config["configurable"]["thread_id"])
        return cp and {"values": cp["values"], "next": cp["next"], "id": cp["id"], "parent_id": cp["parent_id"]}

    def get_state_history(self, config):
        if self.checkpointer is None:
            return []
        return [{"values": cp["values"], "next": cp["next"], "id": cp["id"], "parent_id": cp["parent_id"]}
                for cp in self.checkpointer.list(config["configurable"]["thread_id"])]
