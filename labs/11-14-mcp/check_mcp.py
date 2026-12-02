# Self-checks for my_mcp.py (Lesson 11/14). No LLM. The last group launches sec_server.py as a real stdio subprocess.
# Run: python3 labs/11-14-mcp/check_mcp.py
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from my_mcp import (  # noqa: E402
    PROTOCOL_VERSION, PROTOCOL_KEY, CAPS_KEY, CLIENT_INFO_KEY, SERVER_INFO_KEY, MCPServer, request_meta, make_request,
    check_headers, serve_stdio, StdioClient, MCPToolRegistry, MCPError,
)

ok = []


def t(name, fn):
    try:
        cond, detail = fn()
    except Exception as e:  # an unfinished TODO returns None; report it instead of crashing
        cond, detail = False, f"{type(e).__name__}: {e}"
    ok.append(bool(cond))
    print(("PASS " if cond else "FAIL ") + name + (f"   ({detail})" if detail and not cond else ""))


def demo():
    s = MCPServer("demo", "0.1.0", secret=b"k")

    @s.tool("subtract", "a - b", {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                                  "required": ["a", "b"]})
    def subtract(a, b):
        return {"diff": a - b}

    @s.tool("add", "a + b", {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                             "required": ["a", "b"]})
    def add(a, b):
        return {"sum": a + b}

    @s.tool("boom", "always fails", {"type": "object", "properties": {}})
    def boom():
        raise RuntimeError("disk on fire")

    @s.tool("delete_user", "delete a user", {"type": "object", "properties": {"user_id": {"type": "integer"}},
                                             "required": ["user_id"]}, destructive=True)
    def delete_user(user_id):
        DELETED.append(user_id)
        return {"deleted": user_id}

    @s.resource("config://app", "app config", "the config")
    def cfg():
        return '{"env": "prod"}'

    @s.prompt("review", "review code", ["language", "code"])
    def review(language, code):
        return f"Review this {language}: {code}"
    return s


DELETED = []
S = demo()


def rq(method, params=None, rid=1, **kw):
    return S.handle(make_request(rid, method, params, **kw))


def code(resp):
    return resp.get("error", {}).get("code") if resp else None


# ---- 1 request metadata ----
t("1 request_meta has version, capabilities, clientInfo", lambda: (
    request_meta() == {PROTOCOL_KEY: PROTOCOL_VERSION, CAPS_KEY: {},
                       CLIENT_INFO_KEY: {"name": "practice-client", "version": "1.0.0"}}, str(request_meta())))
t("1 make_request builds a JSON-RPC 2.0 envelope with params._meta", lambda: (
    (lambda m: m["jsonrpc"] == "2.0" and m["id"] == 7 and m["method"] == "tools/call" and m["params"]["name"] == "add"
     and m["params"]["_meta"][PROTOCOL_KEY] == PROTOCOL_VERSION)(make_request(7, "tools/call", {"name": "add"})), ""))
t("1 make_request does not mutate the caller's params", lambda: (
    (lambda p: (make_request(1, "x", p), p)[1] == {"name": "add"})({"name": "add"}), ""))

# ---- 2 metadata validation ----
t("2 no _meta -> -32602", lambda: (code(S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})) == -32602, ""))
t("2 no params at all -> -32602 (params default {})", lambda: (code(S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})) == -32602, ""))
t("2 version as a number -> -32602 (malformed, not 'unsupported')", lambda: (
    code(S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                   "params": {"_meta": {PROTOCOL_KEY: 20260728, CAPS_KEY: {}}}})) == -32602, ""))
t("2 missing clientCapabilities -> -32602", lambda: (
    code(S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {PROTOCOL_KEY: PROTOCOL_VERSION}}})) == -32602, ""))
t("2 bad clientInfo (no version) -> -32602; clientInfo absent is fine", lambda: (
    code(S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                   "params": {"_meta": {PROTOCOL_KEY: PROTOCOL_VERSION, CAPS_KEY: {}, CLIENT_INFO_KEY: {"name": "x"}}}})) == -32602
    and "result" in S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                              "params": {"_meta": {PROTOCOL_KEY: PROTOCOL_VERSION, CAPS_KEY: {}}}}), ""))
t("2 unsupported version '2025-11-25' -> -32022 with supported + requested", lambda: (
    (lambda r: code(r) == -32022 and r["error"]["data"] == {"supported": [PROTOCOL_VERSION], "requested": "2025-11-25"})(
        rq("tools/list", version="2025-11-25")), str(rq("tools/list", version="2025-11-25"))))

# ---- 3 JSON-RPC envelope ----
t("3 not an object -> -32600 with id null", lambda: ((lambda r: code(r) == -32600 and r["id"] is None)(S.handle([1, 2])), ""))
t("3 notification (no id) -> None, nothing sent back", lambda: (S.handle({"jsonrpc": "2.0", "method": "tools/list",
                                                                           "params": {"_meta": request_meta()}}) is None, ""))
t("3 wrong jsonrpc version -> -32600, echoes the id", lambda: (
    (lambda r: code(r) == -32600 and r["id"] == 5)(S.handle({"jsonrpc": "1.0", "id": 5, "method": "tools/list"})), ""))
t("3 id must be str or int (a float/list id -> -32600, id null)", lambda: (
    (lambda r: code(r) == -32600 and r["id"] is None)(S.handle({"jsonrpc": "2.0", "id": [1], "method": "tools/list",
                                                                 "params": {"_meta": request_meta()}})), ""))
t("3 params not an object -> -32602", lambda: (code(S.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": [1]})) == -32602, ""))
t("3 unknown method -> -32601", lambda: (code(rq("tools/destroy")) == -32601, ""))
t("3 every result: same id, resultType complete, serverInfo in _meta", lambda: (
    (lambda r: r["id"] == "abc" and r["result"]["resultType"] == "complete"
     and r["result"]["_meta"][SERVER_INFO_KEY] == {"name": "demo", "version": "0.1.0"})(rq("tools/list", rid="abc")), ""))

# ---- 4 discovery + lists ----
t("4 server/discover: supportedVersions + capabilities + public cache hint", lambda: (
    (lambda r: r["supportedVersions"] == [PROTOCOL_VERSION] and set(r["capabilities"]) == {"tools", "resources", "prompts"}
     and r["cacheScope"] == "public" and isinstance(r["ttlMs"], int))(rq("server/discover")["result"]), str(rq("server/discover"))))
t("4 tools/list sorted by name (registered subtract, add, boom, delete_user)", lambda: (
    [x["name"] for x in rq("tools/list")["result"]["tools"]] == ["add", "boom", "delete_user", "subtract"],
    str([x["name"] for x in rq("tools/list")["result"]["tools"]])))
t("4 tools/list entries: inputSchema + destructiveHint annotation, list is cacheable", lambda: (
    (lambda r: r["tools"][2]["annotations"] == {"destructiveHint": True} and r["tools"][0]["annotations"] == {"destructiveHint": False}
     and r["tools"][0]["inputSchema"]["required"] == ["a", "b"] and r["cacheScope"] == "public")(rq("tools/list")["result"]), ""))
t("4 resources/list + resources/read (private cache scope)", lambda: (
    (lambda L, R: L["resources"] == [{"uri": "config://app", "name": "app config", "description": "the config"}]
     and R["contents"] == [{"uri": "config://app", "mimeType": "text/plain", "text": '{"env": "prod"}'}]
     and R["cacheScope"] == "private")(rq("resources/list")["result"], rq("resources/read", {"uri": "config://app"})["result"]), ""))
t("4 resources/read unknown uri -> -32602", lambda: (code(rq("resources/read", {"uri": "file:///etc/passwd"})) == -32602, ""))
t("4 prompts/list + prompts/get renders a user message", lambda: (
    (lambda L, G: L["prompts"][0]["arguments"] == [{"name": "language", "required": True}, {"name": "code", "required": True}]
     and G["messages"] == [{"role": "user", "content": {"type": "text", "text": "Review this Python: x=1"}}])(
        rq("prompts/list")["result"], rq("prompts/get", {"name": "review", "arguments": {"language": "Python", "code": "x=1"}})["result"]), ""))
t("4 prompts/get missing argument -> -32602", lambda: (code(rq("prompts/get", {"name": "review", "arguments": {"language": "Go"}})) == -32602, ""))

# ---- 5 tools/call ----
t("5 call add -> content text is JSON, isError false", lambda: (
    (lambda r: r["isError"] is False and json.loads(r["content"][0]["text"]) == {"sum": 42} and r["content"][0]["type"] == "text"
     and "ttlMs" not in r)(rq("tools/call", {"name": "add", "arguments": {"a": 40, "b": 2}})["result"]), ""))
t("5 unknown tool -> protocol error -32602", lambda: (code(rq("tools/call", {"name": "rm_rf", "arguments": {}})) == -32602, ""))
t("5 bad arguments -> tool error (isError true, YOUR 11/09 validate_args message), not a protocol error", lambda: (
    (lambda r: "result" in r and r["result"]["isError"] is True and "must be integer" in r["result"]["content"][0]["text"])(
        rq("tools/call", {"name": "add", "arguments": {"a": "40", "b": 2}})), str(rq("tools/call", {"name": "add", "arguments": {"a": "40", "b": 2}}))))
t("5 handler raises -> isError true with the exception text (the model can read it)", lambda: (
    (lambda r: r["isError"] is True and "disk on fire" in r["content"][0]["text"])(rq("tools/call", {"name": "boom", "arguments": {}})["result"]), ""))
t("5 destructive tool, first call -> input_required + requestState, handler NOT run", lambda: (
    (lambda r: r["resultType"] == "input_required" and isinstance(r["requestState"], str) and "confirm" in r["inputRequests"]
     and DELETED == [])(rq("tools/call", {"name": "delete_user", "arguments": {"user_id": 9}})["result"]), ""))


def approve_flow(action, args_retry=None, tamper=False):
    first = rq("tools/call", {"name": "delete_user", "arguments": {"user_id": 9}})["result"]
    state = first["requestState"] + ("x" if tamper else "")
    return rq("tools/call", {"name": "delete_user", "arguments": args_retry or {"user_id": 9},
                             "inputResponses": {"confirm": {"action": action}}, "requestState": state}, rid=2)


t("5 retry with accept + same requestState -> runs once", lambda: (
    (lambda r: r["result"]["isError"] is False and DELETED == [9])(approve_flow("accept")), str(DELETED)))
t("5 retry with decline -> isError 'declined', handler not run", lambda: (
    (lambda r: r["result"]["isError"] is True and "declined" in r["result"]["content"][0]["text"] and DELETED == [9])(
        approve_flow("decline")), ""))
t("5 approval is bound to the arguments: approve user 9, retry with user 1 -> -32602", lambda: (
    code(approve_flow("accept", args_retry={"user_id": 1})) == -32602 and DELETED == [9], str(DELETED)))
t("5 forged requestState -> -32602", lambda: (code(approve_flow("accept", tamper=True)) == -32602, ""))
t("5 stateless: a second replica (same secret) accepts the first replica's requestState", lambda: (
    (lambda st: demo().handle(make_request(3, "tools/call", {"name": "delete_user", "arguments": {"user_id": 9},
                                                             "inputResponses": {"confirm": {"action": "accept"}},
                                                             "requestState": st}))["result"]["isError"] is False)(
        rq("tools/call", {"name": "delete_user", "arguments": {"user_id": 9}})["result"]["requestState"]), ""))

# ---- 6 HTTP headers ----
B = make_request(1, "tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}})
H = {"MCP-Protocol-Version": PROTOCOL_VERSION, "Mcp-Method": "tools/call", "Mcp-Name": "add"}
t("6 matching headers (any capitalisation) -> None", lambda: (
    check_headers(H, B) is None and check_headers({k.lower(): v for k, v in H.items()}, B) is None, str(check_headers(H, B))))
t("6 Mcp-Name mismatch -> (400, -32020)", lambda: (
    (lambda r: r is not None and r[0] == 400 and r[1]["error"]["code"] == -32020)(check_headers({**H, "Mcp-Name": "delete_user"}, B)), ""))
t("6 missing Mcp-Method -> -32020; version header mismatch -> -32020", lambda: (
    check_headers({k: v for k, v in H.items() if k != "Mcp-Method"}, B)[1]["error"]["code"] == -32020
    and check_headers({**H, "MCP-Protocol-Version": "2025-11-25"}, B)[1]["error"]["code"] == -32020, ""))
t("6 Mcp-Name only required for name methods (tools/list without it -> None)", lambda: (
    check_headers({"MCP-Protocol-Version": PROTOCOL_VERSION, "Mcp-Method": "tools/list"}, make_request(1, "tools/list")) is None, ""))

# ---- 7 stdio loop ----


def stdio(lines):
    out, err = io.StringIO(), io.StringIO()
    serve_stdio(S, io.StringIO("".join(x + "\n" for x in lines)), out, err)
    return [json.loads(x) for x in out.getvalue().splitlines()], err.getvalue()


t("7 one response line per request, none for a notification or blank line", lambda: (
    (lambda o: [r["id"] for r in o[0]] == [1, 2])(stdio([json.dumps(make_request(1, "tools/list")), "",
                                                          json.dumps({"jsonrpc": "2.0", "method": "x", "params": {}}),
                                                          json.dumps(make_request(2, "server/discover"))])), ""))
t("7 bad JSON -> -32700 with id null on stdout, diagnostic on stderr, loop keeps going", lambda: (
    (lambda o: o[0][0]["error"]["code"] == -32700 and o[0][0]["id"] is None and o[1].strip() != "" and o[0][1]["id"] == 3)(
        stdio(["{not json", json.dumps(make_request(3, "tools/list"))])), ""))

# ---- 8 + 9 real subprocess: StdioClient + MCPToolRegistry against sec_server.py ----
SERVER = [sys.executable, os.path.join(HERE, "sec_server.py")]


def client_checks():
    with StdioClient(SERVER) as c:
        d = c.request("server/discover")
        names = [x["name"] for x in c.request("tools/list")["tools"]]
        try:
            c.request("tools/list", {"cursor": 1}) if False else c.request("nope/nope")
            err = None
        except MCPError as e:
            err = e.code
        ids = c.next_id
    return d, names, err, ids


t("8 StdioClient: discover sec-filings over a real subprocess, ids increase, errors raise MCPError(code)", lambda: (
    (lambda r: r[0]["_meta"][SERVER_INFO_KEY]["name"] == "sec-filings" and r[1][0] == "delete_watchlist" and r[2] == -32601
     and r[3] == 3)(client_checks()), str(client_checks())))


def registry_checks():
    asked = []
    with StdioClient(SERVER) as c:
        reg = MCPToolRegistry(c, approve=lambda name, args: (asked.append((name, args)), False)[1])
        sch = reg.schemas()
        r1 = reg.call("get_financial", {"company": "Orlis Foods", "fiscal_year": 2024, "metric": "net_income"})
        r2 = reg.call("get_financial", {"company": "Orlis Foods", "fiscal_year": "2024", "metric": "net_income"})
        r3 = reg.call("get_financial", {"company": "Acme", "fiscal_year": 2024, "metric": "revenue"})
        r4 = reg.call("delete_watchlist", {"name": "default"})
        r5 = reg.call("get_watchlist", {"name": "default"})
        r6 = reg.call("launch_rockets", {})
    return sch, r1, r2, r3, r4, r5, r6, asked, reg.approvals


t("9 MCPToolRegistry.schemas(): Ollama function format from tools/list", lambda: (
    (lambda r: r[0][1] == {"type": "function", "function": {"name": "get_financial", "description": r[0][1]["function"]["description"],
                                                             "parameters": r[0][1]["function"]["parameters"]}}
     and r[0][1]["function"]["parameters"]["required"] == ["company", "fiscal_year", "metric"])(registry_checks()), ""))
t("9 call -> parsed JSON dict on success", lambda: (registry_checks()[1]["value_usd_millions"] == 49, str(registry_checks()[1])))
t("9 isError -> {'error': 'TOOL_ERROR', 'message': ...} (bad type, unknown company); never raises", lambda: (
    (lambda r: r[2]["error"] == "TOOL_ERROR" and "must be integer" in r[2]["message"] and r[3]["error"] == "TOOL_ERROR"
     and "Acme" in r[3]["message"])(registry_checks()), str(registry_checks()[2:4])))
t("9 destructive: host approve() asked once, decline -> TOOL_ERROR, watchlist still there", lambda: (
    (lambda r: r[7] == [("delete_watchlist", {"name": "default"})] and r[4]["error"] == "TOOL_ERROR"
     and r[5]["companies"] == ["Halcyon Robotics", "Orlis Foods"]
     and r[8] == [{"name": "delete_watchlist", "args": {"name": "default"}, "approved": False}])(registry_checks()),
    str(registry_checks()[4:])))
t("9 unknown tool name from the model -> UNKNOWN_TOOL, no request sent", lambda: (registry_checks()[6]["error"] == "UNKNOWN_TOOL", ""))

print(f"\n{sum(ok)}/{len(ok)} checks passed")
