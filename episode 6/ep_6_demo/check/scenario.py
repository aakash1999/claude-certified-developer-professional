"""One run of the demo against the stand-in, in a fresh process.
usage: scenario.py <demo path> <script json> <key|nokey> <cases file json|->   (<cases file json>: [path, seed json] or "-" to use the shipped file)"""
import importlib.util, json, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from standin import Server
DEMO, script, key, cases = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3], sys.argv[4]
srv = Server([tuple(x) for x in script])
os.environ["ANTHROPIC_BASE_URL"] = srv.url
os.environ.pop("ANTHROPIC_API_KEY", None)
if key == "key": os.environ["ANTHROPIC_API_KEY"] = "sk-test"
if cases != "-":                      # a private copy of the regression cases, so a check never touches the shipped file
    path, seed = json.loads(cases)
    with open(path, "w") as f: json.dump(seed, f)
    os.environ["REGRESSION_CASES"] = path
if os.environ.get("STORY_CLOCK"):      # only the build's terminal picture sets it: the log line then shows the incident's time, not the build's
    import time
    _strftime = time.strftime
    time.strftime = lambda fmt: os.environ["STORY_CLOCK"] if fmt == "%H:%M:%S" else _strftime(fmt)
spec = importlib.util.spec_from_file_location("demo", DEMO)   # LAST_GOOD is read from the cases file at import
demo = importlib.util.module_from_spec(spec); spec.loader.exec_module(demo)
saved, runs, orig_clear = [], [], demo.exporter.clear
def clear():                          # keep every request's spans before the next request clears the exporter
    spans = demo.exporter.get_finished_spans()
    if spans: runs.append(spans)
    orig_clear()
demo.exporter.clear = clear
status = "ok"
try:
    demo.main()
except SystemExit as e:
    print("SystemExit:", e); status = "exit"
except Exception as e:
    import traceback; traceback.print_exc()
    status = "exception"
clear()                              # the last request's spans are still in the exporter
keys = ("helpcentre.hits", "helpcentre.page_version", "tool_result.cut", "tool_result.chars", "anthropic.message.stop_reason",
        "anthropic.message.stop_details.category", "error.type", "gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens",
        "gen_ai.request.model", "gen_ai.response.model", "anthropic.request.id", "http.response.status_code",
        "http.request.resend_count", "gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.system_instructions")
print("SPANS " + json.dumps([[{"name": s.name, "status": s.status.status_code.value, "id": format(s.context.trace_id, "032x"),
                               "sid": format(s.context.span_id, "016x"), "parent": format(s.parent.span_id, "016x") if s.parent else None,
                               "a": {k: v for k, v in s.attributes.items() if k in keys}} for s in run] for run in runs]))
print("HTTP " + json.dumps(len(srv.calls)))
print("REQ " + json.dumps([{k: c["body"].get(k) for k in ("model", "thinking", "output_config", "max_tokens", "tools")} for c in srv.calls]))
print("STATUS " + status)
srv.close()
