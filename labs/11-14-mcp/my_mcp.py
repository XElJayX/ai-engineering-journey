# Lesson 11/14 Model Context Protocol: a stateless MCP server (2026-07-28 request contract), its stdio transport, a
# stdio client, and a host-side adapter that turns an MCP server into a registry YOUR 11/09 run_loop can drive.
# Stdlib only, so every JSON-RPC envelope is visible. Spec: https://modelcontextprotocol.io/specification/2026-07-28
# Run the self-checks: python3 labs/11-14-mcp/check_mcp.py   (no LLM; the last group spawns sec_server.py)
# Simplified on purpose: one inputRequest shape ("confirm"), no pagination, no SSE, no auth.
import hashlib
import hmac
import json
import os
import subprocess
import sys
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
PRACTICE = os.environ.get("PRACTICE_DIR", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(PRACTICE, "11-09-function-calling"))
from my_tools import validate_args  # noqa: E402   YOUR 11/09 validator: validate_args(schema, args) -> [error strings]

# ---------------------------------------------------------------------------
# Given
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "2026-07-28"
SUPPORTED_VERSIONS = [PROTOCOL_VERSION]
PROTOCOL_KEY = "io.modelcontextprotocol/protocolVersion"
CAPS_KEY = "io.modelcontextprotocol/clientCapabilities"
CLIENT_INFO_KEY = "io.modelcontextprotocol/clientInfo"
SERVER_INFO_KEY = "io.modelcontextprotocol/serverInfo"
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
UNSUPPORTED_VERSION, HEADER_MISMATCH = -32022, -32020
NAME_METHODS = {"tools/call": "name", "resources/read": "uri", "prompts/get": "name"}   # method -> param in Mcp-Name


class RPCError(Exception):
    """Raise inside the server to send a JSON-RPC error; the client raises it when it receives one."""
    def __init__(self, code, message, data=None):
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


MCPError = RPCError


def error_response(request_id, code, message, data=None):
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": err}


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    handler: object
    destructive: bool = False


@dataclass
class Resource:
    uri: str
    name: str
    description: str
    handler: object       # handler() -> str


@dataclass
class Prompt:
    name: str
    description: str
    arguments: list       # argument names, all required
    handler: object       # handler(**arguments) -> str


# ---------------------------------------------------------------------------
# Your TODOs: the client side of a request
# ---------------------------------------------------------------------------

def request_meta(version=PROTOCOL_VERSION, capabilities=None, client_name="practice-client", client_version="1.0.0"):
    # TODO 1a: the per-request metadata dict:
    #   {PROTOCOL_KEY: version, CAPS_KEY: capabilities (or {} if None), CLIENT_INFO_KEY: {"name": ..., "version": ...}}
    return {PROTOCOL_KEY: version, CAPS_KEY: capabilities if capabilities is not None else {}, CLIENT_INFO_KEY: {"name":client_name, "version":client_version}}


def make_request(request_id, method, params=None, **meta_kw):
    # TODO 1b: {"jsonrpc": "2.0", "id": request_id, "method": method, "params": {...params, "_meta": request_meta(**meta_kw)}}
    #   Copy params: never add "_meta" into the dict the caller passed in.
    if params is not None:
        new = {**params}
    else:
        new={}
    meta = request_meta(**meta_kw)
    new["_meta"] = meta
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": new}


# ---------------------------------------------------------------------------
# Your TODOs: the server
# ---------------------------------------------------------------------------

def validate_meta(params):
    # TODO 2: raise RPCError if params["_meta"] is not acceptable; return None if it is.
    #   _meta missing or not a dict                               -> INVALID_PARAMS
    #   PROTOCOL_KEY missing or not a str                         -> INVALID_PARAMS  (malformed)
    #   CAPS_KEY missing or not a dict                            -> INVALID_PARAMS
    #   CLIENT_INFO_KEY present but not {"name": str, "version": str, ...} -> INVALID_PARAMS   (absent is fine)
    #   version is a str but not in SUPPORTED_VERSIONS            -> UNSUPPORTED_VERSION,
    #        data = {"supported": list(SUPPORTED_VERSIONS), "requested": <the version>}
    meta = params.get("_meta")

    if not isinstance(meta, dict):
        raise RPCError(INVALID_PARAMS, "Invalid metadata")

    version = meta.get(PROTOCOL_KEY)

    if not isinstance(version, str):
        raise RPCError(INVALID_PARAMS, "Invalid protocol version")
    
    capabilities = meta.get(CAPS_KEY)
    if not isinstance(capabilities, dict):
        raise RPCError(INVALID_PARAMS, "Invalid Capabilities")

    if CLIENT_INFO_KEY in meta:
            info = meta[CLIENT_INFO_KEY]

            if not isinstance(info, dict):
                raise RPCError(INVALID_PARAMS, "Invalid Client Info")

            if not isinstance(info.get("name"), str):
                raise RPCError(
                    INVALID_PARAMS,
                    "Invalid Client Info: name missing or not a string"
                )

            if not isinstance(info.get("version"), str):
                raise RPCError(
                    INVALID_PARAMS,
                    "Invalid Client Info: version missing or not a string"
                )

    if version not in SUPPORTED_VERSIONS:
        raise RPCError(
            UNSUPPORTED_VERSION,
            "Unsupported Version",
            {
            "supported": list(SUPPORTED_VERSIONS),
            "requested": version
            }
        )

    return None
    

    



class MCPServer:
    # ---- given: registration + helpers ----
    def __init__(self, name, version="1.0.0", secret=None, ttl_ms=60_000):
        self.server_info = {"name": name, "version": version}
        self.secret = secret if secret is not None else os.urandom(32)   # replicas must share it (config/secret store)
        self.ttl_ms = ttl_ms
        self.tools, self.resources, self.prompts = {}, {}, {}

    def tool(self, name, description, input_schema, destructive=False):
        def deco(fn):
            self.tools[name] = Tool(name, description, input_schema, fn, destructive)
            return fn
        return deco

    def resource(self, uri, name, description):
        def deco(fn):
            self.resources[uri] = Resource(uri, name, description, fn)
            return fn
        return deco

    def prompt(self, name, description, arguments):
        def deco(fn):
            self.prompts[name] = Prompt(name, description, list(arguments), fn)
            return fn
        return deco

    def complete(self, payload, cache_scope=None):
        """A finished result: resultType + payload + serverInfo; list/read results also get ttlMs + cacheScope."""
        r = {"resultType": "complete", **payload, "_meta": {SERVER_INFO_KEY: self.server_info}}
        if cache_scope:
            r["ttlMs"], r["cacheScope"] = self.ttl_ms, cache_scope
        return r

    def approval_state(self, name, args):
        """Opaque requestState for an approval: an HMAC of (tool, args) under the server secret. The server stores
        nothing; any replica with the same secret can verify it, and it can't be reused for different arguments."""
        payload = json.dumps([name, args], sort_keys=True).encode()
        return hmac.new(self.secret, payload, hashlib.sha256).hexdigest()

    # ---- your TODOs ----
    def handle(self, message):
        # TODO 3: one parsed JSON message in -> one response dict out (or None for a notification).
        #   not a dict                                   -> error_response(None, INVALID_REQUEST, ...)
        #   no "id" key                                  -> None   (a notification: never answered)
        #   id not str/int (check with type(), so True doesn't count as int) -> error_response(None, INVALID_REQUEST, ...)
        #   jsonrpc != "2.0" or method not a str         -> error_response(id, INVALID_REQUEST, ...)
        #   params = message.get("params", {}); not a dict -> error_response(id, INVALID_PARAMS, ...)
        #   then inside try:
        #     validate_meta(params)
        #     look the method up in {"server/discover": self.discover, "tools/list": self.tools_list,
        #       "tools/call": self.tools_call, "resources/list": ..., "resources/read": ..., "prompts/list": ...,
        #       "prompts/get": ...}; unknown -> raise RPCError(METHOD_NOT_FOUND, ...)
        #     return {"jsonrpc": "2.0", "id": id, "result": fn(params)}
        #   except RPCError as e  -> error_response(id, e.code, e.message, e.data)
        #   except Exception      -> error_response(id, INTERNAL_ERROR, "internal error")   (don't leak internals)
        if not isinstance(message,dict):
            return error_response(None, INVALID_REQUEST, "Invalid message")
        
        if "id" not in message:
            return None
        
        req_id= message.get("id")
        if not type(req_id) in (str,int):
            return error_response(None,INVALID_REQUEST,"Invalid id")
        
        if message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str):
            return error_response(req_id,INVALID_REQUEST,"Invalid JsonRPC version or method")

        params = message.get("params", {})

        if not isinstance(params,dict):
            return error_response(req_id,INVALID_PARAMS, "Invalid Params")
        
        try:
            validate_meta(params)
            method_dict = {"server/discover": self.discover, "tools/list": self.tools_list,
                "tools/call": self.tools_call, "resources/list": self.resources_list, "resources/read": self.resources_read, "prompts/list": self.prompts_list,
                "prompts/get": self.prompts_get}
                
            fn = method_dict.get(message["method"])

            if fn is None:
                raise RPCError(METHOD_NOT_FOUND, "Invalid Method")

            
            result = fn(params)


            return {"jsonrpc": "2.0", "id": req_id, "result":result}
        
        except RPCError as e:
            return error_response(req_id,e.code,e.message,e.data)
        except Exception as e:
            return error_response(req_id,INTERNAL_ERROR,"internal Error")


    def discover(self, params):
        # TODO 4a: self.complete({"supportedVersions": [...], "capabilities": {"tools": {}, ...}}, "public")
        #   Advertise only the primitives this server actually has (a server with no prompts omits "prompts").
        capabilities = {}
        if self.tools:
            capabilities["tools"] = {}
        if self.resources:
            capabilities["resources"] = {}
        if self.prompts:
            capabilities["prompts"]={}
        return self.complete({"supportedVersions": list(SUPPORTED_VERSIONS), "capabilities":capabilities},cache_scope="public")
        
    def tools_list(self, params):
        tools = []

        sorted_tools = sorted(
            self.tools.values(),
            key=lambda tool: tool.name
        )

        for obj in sorted_tools:
            tools.append({
                "name": obj.name,
                "description": obj.description,
                "inputSchema": obj.input_schema,
                "annotations": {
                    "destructiveHint": obj.destructive
                }
            })

        return self.complete({"tools": tools}, "public")

    def resources_list(self, params):
        # TODO 4c: sorted by uri, each {"uri", "name", "description"} -> self.complete({"resources": [...]}, "public")
        resources = []
        sorted_resources = sorted(self.resources.values(), key = lambda resource: resource.uri )
        for obj in sorted_resources:
            resources.append({
                "uri": obj.uri,
                "name": obj.name,
                "description": obj.description
            })
        return self.complete({"resources": resources},"public" )


    def prompts_list(self, params):
        # TODO 4d: sorted by name, each {"name", "description", "arguments": [{"name": a, "required": True}, ...]}
        #   -> self.complete({"prompts": [...]}, "public")
        prompts = []
        sorted_prompts = sorted(self.prompts.values(), key = lambda prompt: prompt.name)
        for obj in sorted_prompts:
            prompts.append({
                "name": obj.name,
                "description": obj.description,
                "arguments": [{"name": a, "required": True} for a in obj.arguments]
            })
        return self.complete({"prompts": prompts}, "public")

    def resources_read(self, params):
        # TODO 4e: unknown or missing uri -> RPCError(INVALID_PARAMS). Else
        #   self.complete({"contents": [{"uri", "mimeType": "text/plain", "text": handler()}]}, "private")
        uri = params.get("uri")
        if not isinstance(uri, str) or uri not in self.resources:
              raise RPCError(INVALID_PARAMS,"invalid uri")
        obj = self.resources[uri]
        text = obj.handler()

        contents = [{
            "uri":uri,
            "mimeType": "text/plain",
            "text": text
        }]
        return self.complete({"contents":contents},"private")

    def prompts_get(self, params):
        # TODO 4f: unknown name -> INVALID_PARAMS; arguments not a dict -> INVALID_PARAMS;
        #   a declared argument missing -> INVALID_PARAMS ("missing argument 'x'").
        #   -> self.complete({"messages": [{"role": "user", "content": {"type": "text", "text": handler(**args)}}]})
        name = params.get("name")
        arguments = params.get("arguments",{})
        if not isinstance(name,str) or name not in self.prompts or not isinstance(arguments,dict):
            raise RPCError(INVALID_PARAMS,"invalid parameters")

        obj = self.prompts[name]
        req_args = obj.arguments

        for arg in req_args:
            if arg not in arguments:
                raise RPCError(INVALID_PARAMS, f"missing argument '{arg}'")
        text = obj.handler(**arguments)
        messages = [{
            "role": "user",
            "content": {
                "type": "text",
                "text": text
            }
        }]
        return self.complete({"messages":messages})

    def tools_call(self, params):
        # TODO 5: two kinds of failure, on purpose:
        #   PROTOCOL errors (raise RPCError) = the request itself is wrong: unknown/missing tool name, arguments not a dict.
        #   TOOL errors (a normal result with "isError": True) = the model can read it and fix its next call:
        #       tool_error(text) = self.complete({"content": [{"type": "text", "text": text}], "isError": True})
        #     validate_args(tool.input_schema, args) returns errors -> tool_error("; ".join(errors))
        #     handler raises e                                    -> tool_error(f"{type(e).__name__}: {e}")
        #   Destructive tools need a human (Multi Round-Trip Request):
        #     no "inputResponses" in params -> return (handler NOT run)
        #         {"resultType": "input_required",
        #          "inputRequests": {"confirm": {"type": "confirmation", "message": f"Allow {name}(...)?"}},
        #          "requestState": self.approval_state(name, args), "_meta": {SERVER_INFO_KEY: self.server_info}}
        #     retry: params["requestState"] must equal approval_state(name, args)  (use hmac.compare_digest)
        #         else raise RPCError(INVALID_PARAMS, ...)      <- approval for user 9 can't delete user 1
        #       inputResponses["confirm"]["action"] != "accept" -> tool_error("declined by user")
        #   Success -> self.complete({"content": [{"type": "text", "text": json.dumps(output)}], "isError": False})
        #     (no cache_scope: a call's output depends on current state)
        name = params.get("name")
        arguments = params.get("arguments",{})
        if not isinstance(name,str) or name not in self.tools or not isinstance(arguments,dict):
            raise RPCError(INVALID_PARAMS,"invalid parameters")
        
        obj = self.tools[name]
        schema = obj.input_schema

        def tool_error(text):
            return self.complete({"content":[{"type":"text","text":text}],"isError":True})
        
        errors = validate_args(schema,arguments)

        if errors:
            return tool_error("; ".join(errors))
        
        if obj.destructive:
            if "inputResponses" not in params:
                return {"resultType": "input_required",
                        "inputRequests": {"confirm": {"type": "confirmation", "message": f"Allow {name}(...)?"}},
                        "requestState": self.approval_state(name,arguments),
                        "_meta": {SERVER_INFO_KEY:self.server_info}
                }
            received_state = params.get("requestState")
            expected_state = self.approval_state(name, arguments)

            if (
                not isinstance(received_state, str)
                or not received_state.isascii()
                or not hmac.compare_digest(expected_state, received_state)
            ):
                raise RPCError(INVALID_PARAMS, "invalid requestState")

            input_responses = params.get("inputResponses")

            if not isinstance(input_responses, dict):
                raise RPCError(INVALID_PARAMS, "invalid inputResponses")

            confirm = input_responses.get("confirm", {})

            if not isinstance(confirm, dict):
                raise RPCError(INVALID_PARAMS, "invalid confirmation")

            action = confirm.get("action")

            if action != "accept":
                return tool_error("declined by user")


        try:
            output = obj.handler(**arguments)
            return self.complete({"content": [{"type": "text", "text": json.dumps(output)}], "isError": False})
        except Exception as e:
            return tool_error(f"{type(e).__name__}: {e}")



def check_headers(headers, body):

    header = {
        key.lower(): value
        for key, value in headers.items()
    }

    req_id = body.get("id") if isinstance(body, dict) else None

    def mismatch(message):
        return (
            400,
            error_response(req_id, HEADER_MISMATCH, message)
        )

    if not isinstance(body, dict):
        return mismatch("invalid body")

    method = body.get("method")
    params = body.get("params", {})

    if not isinstance(params, dict):
        return mismatch("invalid params")

    meta = params.get("_meta", {})

    if not isinstance(meta, dict):
        return mismatch("invalid metadata")

    version = meta.get(PROTOCOL_KEY)

    # Protocol version validation
    if (
        not isinstance(version, str)
        or header.get("mcp-protocol-version") != version
    ):
        return mismatch("protocol version mismatch")

    # Method validation
    if (
        not isinstance(method, str)
        or header.get("mcp-method") != method
    ):
        return mismatch("method mismatch")

    # Target name validation
    if method in NAME_METHODS:

        expected_name = params.get(NAME_METHODS[method])

        if (
            not isinstance(expected_name, str)
            or header.get("mcp-name") != expected_name
        ):
            return mismatch("name mismatch")

    return None




def serve_stdio(server, inp=None, out=None, err=None):

    inp = sys.stdin if inp is None else inp
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err

    for line in inp:

        if not line.strip():
            continue

        try:
            message = json.loads(line)

        except json.JSONDecodeError:
            err.write("Invalid JSON received\n")
            err.flush()

            resp = error_response(
                None,
                PARSE_ERROR,
                "parse error"
            )

        else:
            resp = server.handle(message)

        if resp is not None:
            out.write(json.dumps(resp) + "\n")
            out.flush()
        
    


# ---------------------------------------------------------------------------
# Your TODOs: the host side
# ---------------------------------------------------------------------------

class StdioClient:
    """One MCP client = one server subprocess. Diagnostics from the server's stderr go straight to your terminal."""
    def __init__(self, cmd, **meta_kw):
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.meta_kw, self.next_id = meta_kw, 0

    def request(self, method, params=None):
        # TODO 8: self.next_id += 1; write json.dumps(make_request(self.next_id, method, params, **self.meta_kw)) + "\n"
        #   to self.proc.stdin and flush; read one line from self.proc.stdout ("" -> the server died: raise RPCError).
        #   Response id != the id you sent -> raise RPCError(INTERNAL_ERROR, ...).
        #   "error" in it -> raise RPCError(code, message, data). Else return resp["result"].
        self.next_id+=1
        message = make_request(
                self.next_id,
                method,
                params,
                **self.meta_kw
            )
        self.proc.stdin.write(json.dumps(message)+"\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if line == "":
            raise RPCError(INTERNAL_ERROR,"server terminated")
        try:
            resp = json.loads(line)

        except json.JSONDecodeError:
            raise RPCError(
                INTERNAL_ERROR,
                "invalid JSON response"
        )
        resp_id = resp.get("id")
        if (
            type(resp_id) is not int
            or resp_id != self.next_id
        ):
            raise RPCError(
                INTERNAL_ERROR,
                "response id mismatch"
            )
        
        if "error" in resp:
            error = resp.get("error")
            raise RPCError(error.get("code"), error.get("message"), error.get("data"))
        return resp["result"]


    def close(self):
        if self.proc.stdin:
            self.proc.stdin.close()      # EOF -> the server's `for line in stdin` loop ends
        self.proc.wait(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class MCPToolRegistry:
    """Looks like YOUR 11/09 ToolRegistry (schemas() + call()), so run_loop can drive any MCP server unchanged."""
    def __init__(self, client, approve):
        self.client, self.approve = client, approve      # approve(name, args) -> bool: the HOST asks the human
        self.tools = {t["name"]: t for t in client.request("tools/list")["tools"]}   # discovered at runtime
        self.approvals = []                              # [{"name", "args", "approved"}]

    def schemas(self):
        # TODO 9a: [{"type": "function", "function": {"name", "description", "parameters": tool["inputSchema"]}}, ...]
        #   in the server's order
        schema = []

        for tool in self.tools.values():
            schema.append({
                "type": "function",
                "function": {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["inputSchema"]
                }
            })
        return schema

    def call(self, name, args):

        try:

            # 9B.1: Tool lookup and initial request

            if not isinstance(name, str) or name not in self.tools:
                message = ", ".join(self.tools)

                return {
                    "error": "UNKNOWN_TOOL",
                    "message": f"Unknown tool '{name}'; available: {message}"
                }

            res = self.client.request(
                "tools/call",
                {
                    "name": name,
                    "arguments": args
                }
            )

            # 9B.2: Human approval and retry

            if res["resultType"] == "input_required":

                ok = bool(self.approve(name, args))

                self.approvals.append({
                    "name": name,
                    "args": args,
                    "approved": ok
                })

                res = self.client.request(
                    "tools/call",
                    {
                        "name": name,
                        "arguments": args,
                        "inputResponses": {
                            "confirm": {
                                "action": "accept" if ok else "decline"
                            }
                        },
                        "requestState": res["requestState"]
                    }
                )

            # 9B.3: Extract response content
            # IMPORTANT: Outside the approval block

            texts = []

            for item in res["content"]:
                if item["type"] == "text":
                    texts.append(item["text"])

            text = "\n".join(texts)

            if res["isError"]:
                return {
                    "error": "TOOL_ERROR",
                    "message": text
                }

            # 9B.4: Deserialize output

            try:
                output = json.loads(text)

                if isinstance(output, dict):
                    return output
                else:
                    return {"result": output}

            except json.JSONDecodeError:
                return {"text": text}

        # 9B.5: Exception handling

        except RPCError as e:
            return {
                "error": "PROTOCOL_ERROR",
                "message": f"{e.code} {e.message}"
            }

        except Exception as e:
            return {
                "error": "INTERNAL_ERROR",
                "message": f"{type(e).__name__}: {e}"
            }
