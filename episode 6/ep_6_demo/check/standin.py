"""Local stand-in for the Messages API. For testing the demo only; never shipped."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer

USAGE = {"input_tokens": 412, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
         "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
         "output_tokens": 36, "service_tier": "standard"}


def message(n, blocks, stop, category=None, model="claude-haiku-5-5"):
    m = {"id": f"msg_{n}", "type": "message", "role": "assistant", "model": model,
         "content": blocks, "stop_reason": stop, "stop_sequence": None, "usage": USAGE}
    if stop == "refusal":
        m["stop_details"] = {"type": "refusal", "category": category, "explanation": "stand-in refusal"}
    return m


class Server:
    """script[i] says what call number i (0-based) answers: ("tool", query), ("final", text),
    ("refusal", category) or ("error", code, type). Past the script, every call is a final answer."""

    def __init__(self, script):
        self.script, self.calls = list(script), []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("content-length", 0)))
                body = json.loads(raw)
                n = len(outer.calls)
                outer.calls.append({"path": self.path, "body": body, "headers": {k.lower(): v for k, v in self.headers.items()}})
                step = outer.script[n] if n < len(outer.script) else ("final", "I could not find that in the help centre.")
                if step[0] == "tool" and not body.get("tools"):
                    step = ("final", "I cannot check that right now.")     # no tools offered: no tool call comes back
                if step[0] == "error":
                    code, err = step[1], step[2]
                    payload = {"type": "error", "error": {"type": err, "message": f"stand-in {err}"}}
                else:
                    code = 200
                    if step[0] == "tool":
                        payload = message(n, [{"type": "text", "text": "Let me check."},
                                              {"type": "tool_use", "id": f"toolu_{n:02d}", "name": "search_help_centre",
                                               "input": {"query": step[1]}}], "tool_use", model=body["model"])
                    elif step[0] == "refusal":
                        payload = message(n, [], "refusal", step[1], model=body["model"])
                    else:                       # ("final", text) or ("final", text, stop)
                        payload = message(n, [{"type": "text", "text": step[1]}], step[2] if len(step) > 2 else "end_turn", model=body["model"])
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("request-id", f"req_{n + 1:04d}")
                self.send_header("anthropic-organization-id", "org_stand-in")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self): self.srv.shutdown()
