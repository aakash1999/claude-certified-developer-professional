"""Every branch of the demo, each in a fresh process, against a local stand-in for the Messages API.

Run it from anywhere, with the Python that runs the demo, after any change to the demo file:

  python3 test_demo.py python3 ../incident_response_demo.py

standin.py answers the Messages API from a script, on localhost. It is for these checks only.
"""
import importlib.util, json, os, subprocess, sys, tempfile
PY, DEMO = sys.argv[1], sys.argv[2]
HERE = __file__.rsplit("/", 1)[0]
CASES = os.path.join(os.path.dirname(os.path.abspath(DEMO)), "regression_cases.json")

os.environ.pop("ANTHROPIC_API_KEY", None)
spec = importlib.util.spec_from_file_location("demo", DEMO)             # imported once, without a key, for its constants
demo = importlib.util.module_from_spec(spec); spec.loader.exec_module(demo)
SEED = json.load(open(CASES))                                            # the shipped cases; every run uses a private copy


def run(script, key="key"):
    tmp = tempfile.mkdtemp()
    cases = json.dumps([os.path.join(tmp, "cases.json"), SEED])
    out = subprocess.run([PY, f"{HERE}/scenario.py", DEMO, json.dumps(script), key, cases],
                         capture_output=True, text=True, timeout=240)
    pick = lambda tag: next((l[len(tag):] for l in out.stdout.splitlines() if l.startswith(tag)), None)
    return dict(text=out.stdout, runs=json.loads(pick("SPANS ") or "[]"), http=pick("HTTP ") or "?",
                req=json.loads(pick("REQ ") or "[]"), err=out.stderr, status=pick("STATUS "),
                cases=json.load(open(os.path.join(tmp, "cases.json"))))


ok = failed = 0
def check(name, cond, text=""):
    global ok, failed
    ok, failed = ok + bool(cond), failed + (not cond)
    print(("PASS  " if cond else "FAIL  ") + name + ("" if cond else f"\n      {str(text)[-900:]}"))


flat = lambda runs: [s for run in runs for s in run]
tools = lambda runs: [s for s in flat(runs) if s["name"] == "search_help_centre"]
models = lambda runs: [s for s in flat(runs) if s["name"] == "anthropic.messages.create"]
R30 = "You can return it within 30 days of purchase."
FULL = [["tool", "returns"], ["final", "I could not find the return window in the help centre."],
        ["tool", "returns"], ["final", R30],
        ["tool", "shipping"], ["final", "I cannot check that right now."], ["final", "I cannot check that right now."],
        ["tool", "shipping"], ["final", "Orders reach you in two to fourteen days."],
        ["tool", "shipping"], ["final", "Orders reach you in two to four days."],
        ["tool", "returns"], ["final", R30]]

r = run(FULL)
FULL_RUN = r
print(r["text"].split("SPANS ")[0])
check("no stderr noise, clean exit", "Traceback" not in r["err"] and r["status"] == "ok", r["err"][-800:])
check("eight requests, each with its own trace id", len(r["runs"]) == 8 and len({run[0]["id"] for run in r["runs"]}) == 8, str(len(r["runs"])))
first = r["runs"][0]
check("the incident's trace: loop, model, tool, model", [s["name"] for s in first] == ["anthropic.messages.create", "search_help_centre", "anthropic.messages.create", "answer_question"], str([s["name"] for s in first]))
root = first[-1]
check("the other three are children of the loop span", all(s["parent"] == root["sid"] for s in first[:3]))
check("all four spans share one trace id", len({s["id"] for s in first}) == 1)
check("the log line: answer.done, status ok, the trace id, a duration", all(x in r["text"] for x in ('"event": "answer.done"', '"status": "ok"', f'"trace": "{root["id"][:8]}"', '"ms":')))
check("the release wrote its cut on the tool span: cut, and 200 characters", first[1]["a"].get("tool_result.cut") is True and first[1]["a"].get("tool_result.chars") == 200, json.dumps(first[1]["a"]))
check("the tool span carries the hit count and the page version", first[1]["a"].get("helpcentre.hits") == 1 and first[1]["a"].get("helpcentre.page_version") == demo.version(demo.GOOD_PAGE))
check("the origin is read: agent harness", "where from:     agent harness: the code cut the tool result to 200 characters" in r["text"])
check("the first move follows the origin", "first move:     roll back the release" in r["text"])
check("after the move the same question passes", "after the move: PASS, the trace is clean" in r["text"])
check("the second run has no cut on its tool span", "tool_result.cut" not in r["runs"][1][1]["a"])
check("learn: the question is now a regression case with the page version it passes with",
      [c["question"] for c in r["cases"]] == [demo.SHIPPING_QUESTION, demo.QUESTION] and r["cases"][1]["page_version"] == demo.version(demo.GOOD_PAGE), json.dumps(r["cases"]))
check("learn: the missing alert and the postmortem questions are named", "alert to add:   the share of tool results that were cut" in r["text"] and "postmortem:     what happened, why a customer saw it before an alarm did" in r["text"])
check("a tool that fails: status error on its span, and the log still says ok", r["runs"][2][1]["status"] == 2 and "where from:     tools: the tool itself failed" in r["text"])
check("its first move switches the tool off: the next request offers no tool", r["req"][6]["tools"] == [] and "first move:     switch the tool off" in r["text"])
check("a page that changed: the version differs from the case's, then matches after the page is put back",
      r["runs"][4][1]["a"]["helpcentre.page_version"] != SEED[0]["page_version"] and r["runs"][5][1]["a"]["helpcentre.page_version"] == SEED[0]["page_version"] and "where from:     data: the page changed since this question last passed" in r["text"])
refusal = models([r["runs"][6]])[0]["a"]
check("a refusal, staged at the HTTP layer: the SDK parsed it, stop reason on the span", refusal.get("anthropic.message.stop_reason") == "refusal" and refusal.get("anthropic.request.id") == "req_staged" and "where from:     model output: the model declined to answer: a refusal" in r["text"], json.dumps(refusal))
check("the staged call never reached the API: thirteen requests did", r["http"] == "13", r["http"])
check("spend printed from the responses, the staged call left out", "model calls:    13, 2 on the fallback · $0.0030 at list prices" in r["text"])
settings = all(q["thinking"] is None and q["output_config"] == {"effort": "low"} and q["max_tokens"] == 300 for q in r["req"])
check("every request sends no thinking field at low effort, so one request is valid on Haiku 5.5 and on the fallback (Haiku takes disabled, Sonnet answers it with a 400)",
      settings, json.dumps(r["req"][:2]))
check("the refusal is answered on the fallback model, never resent to the same one", [q["model"] for q in r["req"][-2:]] == ["claude-sonnet-5-5"] * 2 and all(q["model"] == "claude-haiku-5-5" for q in r["req"][:11]), json.dumps([q["model"] for q in r["req"]]))
long = [l for l in r["text"].split("SPANS ")[0].splitlines() if len(l) > 80]
check("every printed line fits in 80 columns, except the log line's JSON, which is shown whole on its own line", len(long) == r["text"].count("  the log line:") and all(l.startswith('  {"time": "') for l in long), str(long[:3]))
check("default spans carry no prompt, answer or tool text", not any(k in s["a"] for s in flat(r["runs"]) for k in ("gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.system_instructions")))
check("the shipped regression cases match the page they were made from", SEED[0]["page_version"] == demo.version(demo.GOOD_SHIPPING_PAGE) and SEED[0]["question"] == demo.SHIPPING_QUESTION)

r = run([["error", 400, "invalid_request_error"]])
check("a 400 on the first call: logged as answer.failed, an API error on the span, named an outage, no traceback",
      '"event": "answer.failed"' in r["text"] and '"status": "error"' in r["text"] and "where from:     an API error: the call itself failed" in r["text"]
      and models(r["runs"])[0]["a"].get("error.type") == "invalid_request_error" and "Traceback" not in r["err"], r["text"][-700:] + r["err"][-300:])

r = run([["error", 529, "overloaded_error"]] + FULL)
check("a 529 the SDK retried: resend count on the span, and the incident is still found",
      models(r["runs"])[0]["a"].get("http.request.resend_count") == 1 and "where from:     agent harness" in r["text"] and "HTTP" not in r["text"][-40:], r["text"][:900])

r = run([["final", R30], ["final", R30]])
check("Claude answers without searching: nothing on the trace, no first move for it, no crash",
      "where from:     nothing on the trace" in r["text"] and "first move:     roll back the release" not in r["text"] and r["status"] == "ok" and tools(r["runs"]) == [], r["text"][-600:])

r = run([["tool", "upi"], ["final", "The help centre has nothing on payments."]] * 2 + FULL)
check("a page that is missing: zero hits, origin data", "where from:     data: the help centre has nothing on this question" in r["text"] and r["runs"][0][1]["a"].get("helpcentre.hits") == 0 and "helpcentre.page_version" not in r["runs"][0][1]["a"])
first = r["text"][r["text"].index("1 to 3."):r["text"].index("4. LEARN")]
check("putting a page back does not write a missing one: still FAIL, and it says so", first.count("after the move: FAIL, still data") == 1, first)

r = run([["refusal", "general_harms"], ["final", R30], ["final", R30]])
ref = models(r["runs"])[0]["a"]
check("a refusal as the API itself sends one: stop reason and category on the span, origin model output",
      ref.get("anthropic.message.stop_reason") == "refusal" and ref.get("anthropic.message.stop_details.category") == "general_harms"
      and "where from:     model output: the model declined to answer: a refusal" in r["text"], json.dumps(ref))

r = run([["tool", "returns"]] * 9)
check("nine searches wanted: the loop stops at six calls, the log says gave up, the cut is still found",
      '"status": "gave up"' in r["text"] and len(models([r["runs"][0]])) == 6 and "where from:     agent harness" in r["text"], r["text"][-500:])

r = run([], key="nokey")
check("no key: nothing is called, the run says so, no traceback", "SKIPPED: no key" in r["text"] and r["http"] == "0" and "Traceback" not in r["err"], r["text"] + r["err"][-300:])

# find_origin on real spans, built here with the same tracer, for the branches the run above cannot reach alone
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
box = InMemorySpanExporter(); provider = TracerProvider(); provider.add_span_processor(SimpleSpanProcessor(box))
t = trace.get_tracer("check", tracer_provider=provider)
def spans(attrs=(), tool=None):
    box.clear()
    with t.start_as_current_span("answer_question"):
        with t.start_as_current_span("anthropic.messages.create", attributes=dict(attrs)): pass
        if tool is not None:
            with t.start_as_current_span("search_help_centre", attributes=dict(tool[0])) as s:
                if tool[1]: s.set_status(Status(StatusCode.ERROR))
    return box.get_finished_spans()
check("a cut-off answer is the model's: max_tokens", demo.find_origin(spans({"anthropic.message.stop_reason": "max_tokens"}), "q")[0] == "model output")
check("the tool is checked before the model: a cut tool result and a refusal name the harness",
      demo.find_origin(spans({"anthropic.message.stop_reason": "refusal"}, ({"tool_result.cut": True, "tool_result.chars": 200}, False)), "q")[0] == "agent harness")
check("a question that was never in the regression cases cannot show a changed page",
      demo.find_origin(spans(tool=({"helpcentre.hits": 1, "helpcentre.page_version": "00000000"}, False)), "never asked before") == (None, demo.find_origin([], "x")[1]))
check("a question in the cases, answered with no search at all, reads clean and not 'page changed' (no tool span: nothing to compare)",
      demo.find_origin(spans({"anthropic.message.stop_reason": "end_turn"}), demo.SHIPPING_QUESTION) == (None, demo.find_origin([], "x")[1]))
block = FULL_RUN["text"].split("A TOOL THAT FAILS")[1].split("A PAGE THAT CHANGED")[0]
check("no tool span and no tool offered: the rerun after the tool is switched off is clean, and the API never returned a tool call",
      "after the move: PASS, the trace is clean" in block and FULL_RUN["req"][6]["tools"] == [] and len(FULL_RUN["runs"][3]) == 2, block)
check("a clean trace reads clean", demo.find_origin(spans({"anthropic.message.stop_reason": "end_turn"}, ({"helpcentre.hits": 1}, False)), "q")[0] is None)

print(f"\n{ok} passed, {failed} failed")
sys.exit(1 if failed else 0)
