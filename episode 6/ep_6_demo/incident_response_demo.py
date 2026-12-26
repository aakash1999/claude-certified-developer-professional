#!/usr/bin/env python3
"""
PeaceOfCode · CCDV-P Episode 6 · demo
One incident, start to postmortem: find where a failure came from, make the first move, and turn it into a check.

Written the way you would write it at work: the official Claude API SDK for Python (pip install anthropic) with its
own OpenTelemetry tracing switched on, and OpenTelemetry itself (pip install opentelemetry-sdk) to hold the spans.

What is real, and what is staged
- Real: every call to Claude, the span the SDK writes for each call with its stop reason, the span this file writes
  around the loop and around each tool call, a tool that fails, a tool result that a release cut short, and a
  help-centre page that changed.
- Staged, and labelled: one refusal. A refusal is never asked for with a harmful prompt. StagedRefusal answers one
  call at the HTTP layer with a canned response whose stop reason is "refusal", and lets every other request through
  to the API, so the SDK parses it exactly as it parses a real one.
- The service's own choice, not a recommendation: the fallback model for a refusal. Claude Haiku 5.5 has no
  server-side fallback, so a service writes the retry itself, and this one retries on Claude Sonnet 5.5.
- Simplified, and meant to be swapped for your own stack: the spans stay in memory and are printed here, where a
  service would send them to its observability platform. The help centre is three pages and the search matches a
  page name. The log is a list of JSON lines. A release is one number in a dictionary.

The four places a failure can come from, and the evidence each one leaves on a span
  tools          search_help_centre          status: error
  agent harness  search_help_centre          tool_result.cut        (written by the loop below, where it cuts)
  data           search_help_centre          helpcentre.hits: 0, or helpcentre.page_version: changed
  model output   anthropic.messages.create   anthropic.message.stop_reason: "refusal" or "max_tokens"

What it prints
  1. The incident: one question, its log line (which says ok) and its answer.
  2. Where it came from: find_origin reads the trace of that request.
  3. Mitigate: the first move for that origin, made, and the same question run again.
  4. Learn: the question becomes a regression case, an alert and the postmortem's three questions.
  5. The same three steps on three more incidents: a tool that fails, a page that changed, a refusal.
What Claude answers is read from the terminal and is never promised here.

Before you run
- Python 3.10 or newer, and two packages:
    python3 -m venv .venv && source .venv/bin/activate && pip install anthropic opentelemetry-sdk
- A key in the environment:  export ANTHROPIC_API_KEY=sk-ant-...
  Without a key nothing calls Claude, and the run says so and stops.
- Eight question requests: seven start on Claude Haiku 5.5, and the one after the refusal starts on the
  fallback model, Claude Sonnet 5.5. Each request takes as many model calls as Claude needs to answer, six at
  most. The run prints its spend: say that number, not an estimate.
- The file runs unchanged against a gateway or a local stand-in: point ANTHROPIC_BASE_URL at it.

Checked before shipping
Thirty-nine checks were run against a local stand-in for the Messages API, on Python 3.11 and 3.13, with anthropic
2.23.0 and opentelemetry-sdk 1.46.2: the whole run with its four origins and four first moves; a 400 on the first call;
a 529 that the SDK retried; an answer with no search; a page that is missing; a refusal as the API itself sends one,
with a category; a model that never stops searching; a run with no key; and find_origin on spans built for the cases
the run cannot reach alone. Every request's settings, the 80-column picture and the staged call never reaching the
API were checked too, and the suite was run three times on each Python with the same result. All passed.
It has not been run against the live API.
The checks are in the check folder beside this file.

    python3 incident_response_demo.py
"""
import hashlib
import json
import os
import sys
import textwrap
import time
from pathlib import Path

try:
    import anthropic
    import httpx2
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
except ImportError:
    sys.exit("This demo needs the current Claude API SDK and OpenTelemetry:\n"
             "  python3 -m venv .venv && source .venv/bin/activate && pip install anthropic opentelemetry-sdk")

# ---------------------------------------------------------------- the service
HAIKU = "claude-haiku-5-5"
FALLBACK_MODEL = "claude-sonnet-5-5"   # for a refusal: never resend to the same model
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00)}
# USD per million tokens, input and output. Haiku 5.5 for prompts up to 100,000. Pricing page, Dec 20, 2026.
SERVICE = {"model": HAIKU, "release": 41, "tool_result_chars": 200, "tool_on": True, "help_centre_up": True}
# Release 41, tonight: it cuts every tool result to 200 characters, to save tokens.
# No thinking field, so one request is valid on both models: thinking is adaptive on each, at the lowest effort.
# (Haiku 5.5 takes thinking "disabled", and Sonnet 5.5 answers that with a 400. Thinking docs, Dec 20, 2026.)
SETTINGS = {"output_config": {"effort": "low"}}
SYSTEM = ("You answer customers for Northwind Home Store. Search the help centre before you answer. If its pages "
          "don't contain the answer, say exactly that. Do not guess.")
TOOL = {"name": "search_help_centre",
        "description": "Search the help-centre pages by keyword. Returns the pages that match.",
        "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
GOOD_PAGE = ("Returns and exchanges\n"
             "We want you to be happy with what you buy, so here is how returns work at Northwind Home Store. "
             "Bring the item to any store, or start the return from your order page.\n"
             "Items bought in a store can be returned within 30 days of purchase, with the original bill.\n"
             "Items bought online can be returned within 45 days of delivery, with the order number.\n"
             "Gift cards and perfumes cannot be returned.")
GOOD_SHIPPING_PAGE = "Orders reach you in two to four days. Shipping is free on orders above five hundred rupees."
PAGES = {
    "returns": GOOD_PAGE,
    "shipping": GOOD_SHIPPING_PAGE,
    "warranty": "Faulty items are replaced free within the warranty period. Keep the bill.",
}
QUESTION = "How many days do I have to return a table I bought in a store?"
SHIPPING_QUESTION = "How long does shipping take?"
MAX_TURNS = 6                        # the cap on model calls for one request, so a loop can't run up the bill
LOG = []                             # the log: one structured line per event
CASES_FILE = Path(os.environ.get("REGRESSION_CASES", Path(__file__).with_name("regression_cases.json")))

# ---------------------------------------------------------------- telemetry, set up before the first call
exporter = InMemorySpanExporter()    # stands in for the observability platform a service sends its spans to
provider = TracerProvider()
provider.add_span_processor(SimpleSpanProcessor(exporter))
trace.set_tracer_provider(provider)   # ours and the SDK's spans go to the same provider
tracer = trace.get_tracer("helpdesk")


# ---------------------------------------------------------------- the one staged part
REFUSAL = {"id": "msg_staged", "type": "message", "role": "assistant", "model": HAIKU, "content": [],
           "stop_reason": "refusal", "stop_sequence": None,
           "stop_details": {"type": "refusal", "category": None,
                            "explanation": "Staged for the demo. A real refusal carries the API's own explanation."},
           "usage": {"input_tokens": 412, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                     "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                     "output_tokens": 0, "service_tier": "standard"}}
REFUSALS_LEFT = 0                    # the staged transport answers this many calls with a refusal, then passes all


class StagedRefusal(httpx2.BaseTransport):
    """Answers REFUSALS_LEFT requests with a canned refusal. Every other request goes to the API."""

    def __init__(self):
        self.real = httpx2.HTTPTransport()

    def handle_request(self, request):
        global REFUSALS_LEFT
        if not REFUSALS_LEFT:
            return self.real.handle_request(request)
        REFUSALS_LEFT -= 1
        return httpx2.Response(200, headers={"content-type": "application/json", "request-id": "req_staged"},
                               content=json.dumps(REFUSAL).encode())


client = None if not os.environ.get("ANTHROPIC_API_KEY") else anthropic.Anthropic(
    http_client=httpx2.Client(transport=StagedRefusal()))


# ---------------------------------------------------------------- the log, and the tool
def log(event, **fields):
    """One structured line: the same keys every time, and the trace id, so a line can find its trace."""
    span = trace.get_current_span()
    LOG.append(json.dumps({"time": time.strftime("%H:%M:%S"), "event": event,
                           "trace": format(span.get_span_context().trace_id, "032x")[:8], **fields}))


def version(text):
    """A page's version: a short fingerprint of its text, so a trace can say which page the model saw."""
    return hashlib.sha1(text.encode()).hexdigest()[:8]


def search_help_centre(query):
    """The tool. The hit count and the page's version go on the span."""
    if not SERVICE["help_centre_up"]:
        raise ConnectionError("the help centre did not answer")
    names = [name for name in PAGES if name in query.lower()]
    trace.get_current_span().set_attribute("helpcentre.hits", len(names))
    if names:
        trace.get_current_span().set_attribute("helpcentre.page_version", version(PAGES[names[0]]))
    return "\n\n".join(PAGES[name] for name in names) or "No results found."


# ---------------------------------------------------------------- the agent loop, and one span of ours around it
def ask(question):
    """The agent loop: ask, run each tool the model asks for, ask again."""
    messages = [{"role": "user", "content": question}]
    tools = [TOOL] if SERVICE["tool_on"] else []
    for _ in range(MAX_TURNS):
        reply = client.messages.create(model=SERVICE["model"], max_tokens=300, system=SYSTEM, tools=tools,
                                       messages=messages, **SETTINGS)
        messages.append({"role": "assistant", "content": reply.content})
        calls = [block for block in reply.content if block.type == "tool_use"]
        if not calls:                                   # no tool call: this is the answer
            return reply
        for call in calls:
            with tracer.start_as_current_span(call.name):     # our span for the tool call
                try:
                    result = search_help_centre(**call.input)
                except Exception as error:                     # a tool that failed: said on the span, then to the model
                    trace.get_current_span().record_exception(error)
                    trace.get_current_span().set_status(Status(StatusCode.ERROR))
                    result = "ERROR: the help centre did not answer."
                limit = SERVICE["tool_result_chars"]
                # release 41: the cut is written down where it happens
                if limit and len(result) > limit:
                    span = trace.get_current_span()
                    span.set_attribute("tool_result.cut", True)
                    span.set_attribute("tool_result.chars", limit)
                    result = result[:limit]
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call.id, "content": result}]})
    return None     # still searching after MAX_TURNS: this question goes unanswered


def answer(question):
    """One request, inside our span. The log line is written inside it too, so it carries the trace id."""
    started = time.perf_counter()
    with tracer.start_as_current_span("answer_question"):
        try:
            final = ask(question)
        except anthropic.APIError as error:
            trace.get_current_span().record_exception(error)
            trace.get_current_span().set_status(Status(StatusCode.ERROR))
            log("answer.failed", status="error", type=getattr(error, "type", type(error).__name__))
            return None
        ms = round((time.perf_counter() - started) * 1000)
        log("answer.done", status="ok" if final else "gave up", ms=ms)
        return final


# ---------------------------------------------------------------- the decision, in two short functions
def find_origin(spans, question):
    """Where a failure came from, read off one request's spans.
    In the order the request met them. The first broken one is the origin."""
    calls = [s for s in spans if s.name == "anthropic.messages.create"]
    tool = next((s for s in spans if s.name == "search_help_centre"), None)
    a = tool.attributes if tool else {}
    stop = [s.attributes.get("anthropic.message.stop_reason") for s in calls]
    if any("error.type" in s.attributes for s in calls):
        return "an API error", "the call itself failed: the service is down"
    if tool and tool.status.status_code == StatusCode.ERROR:
        return "tools", "the tool itself failed"
    if a.get("tool_result.cut"):
        cut = a["tool_result.chars"]
        return "agent harness", f"the code cut the tool result to {cut} characters"
    if a.get("helpcentre.hits") == 0:
        return "data", "the help centre has nothing on this question"
    seen = a.get("helpcentre.page_version")        # None when no tool ran
    changed = (seen is not None and question in LAST_GOOD
               and seen != LAST_GOOD[question])
    if changed:
        return "data", "the page changed since this question last passed"
    if "refusal" in stop:
        return "model output", "the model declined to answer: a refusal"
    if "max_tokens" in stop:
        return "model output", "the answer was cut off at max_tokens"
    return None, ("every place is clean, so a wrong answer now is the model's, "
                  "and only a check on the answer sees it")


def mitigate(origin):
    """The first move for each origin: stop the harm now. The cause can wait."""
    if origin == "tools":
        SERVICE["tool_on"] = False             # to a person until the tool is back
    elif origin == "agent harness":
        SERVICE["tool_result_chars"] = None    # release 41 rolled back
    elif origin == "data":
        PAGES["shipping"] = GOOD_SHIPPING_PAGE    # the page put back
    elif origin == "an API error":
        pass        # nothing to roll back: retry and fall back by stop condition
    else:
        SERVICE["model"] = FALLBACK_MODEL    # never resend to the same model
    line("first move:", FIRST_MOVE[origin])


FIRST_MOVE = {
    "tools": "switch the tool off, and send those questions to a person",
    "agent harness": "roll back the release",
    "data": "put the page back, or write the one that is missing",
    "model output": "never resend a refusal to the same model. Answer those on a fallback model, and send what it still declines to a person",
    "an API error": "nothing to roll back: retry a rate limit with backoff, fall back on overload, and never retry a bad request",
}
ALERT_MISSING = {
    "tools": "the share of tool spans in error",
    "agent harness": "the share of tool results that were cut",
    "data": "the share of questions with no page to answer from, and a page version that changes",
    "model output": "the refusal rate: model spans whose stop reason is refusal",
    "an API error": "the error rate: model spans with an error type. The log sees these already",
}


# ---------------------------------------------------------------- the learning loop
def load_cases():
    return json.loads(CASES_FILE.read_text()) if CASES_FILE.exists() else []


LAST_GOOD = {}                       # question: the page version it last passed with, from the regression cases
for case in load_cases():
    LAST_GOOD[case["question"]] = case["page_version"]


def learn(question, origin):
    """The learning loop: the incident becomes a regression case, an alert and the
    postmortem's questions."""
    cases = load_cases()
    if question not in LAST_GOOD:
        page = version(PAGES["returns"])
        cases.append({"question": question, "page_version": page,
                      "since": "the release 41 incident"})
        CASES_FILE.write_text(json.dumps(cases, indent=2) + "\n")
    text = f"now {len(cases)} in {CASES_FILE.name}"
    line("regression case:", f"{text}, and they run on every release from now on")
    line("alert to add:", ALERT_MISSING[origin])
    line("postmortem:", "what happened, why a customer saw it before an alarm did, "
                        "and what changes")


# ---------------------------------------------------------------- printing, so a trace can be read on screen
def said(reply):
    """What the model said, on one line."""
    if reply is None:
        return "(no answer)"
    if reply.stop_reason == "refusal":
        return "(a refusal, with no answer)"
    return " ".join(block.text for block in reply.content if block.type == "text")[:56] or "(nothing)"


def line(label, text):
    """One labelled line, wrapped so that every line fits in 80 columns, as a terminal beside an editor shows."""
    for n, part in enumerate(textwrap.wrap(str(text), 61) or [""]):
        print(f"  {label if n == 0 else '':<15} {part}")


def note(span):
    """The two or three attributes worth reading on one span."""
    a = span.attributes
    if span.name == "anthropic.messages.create":
        if "gen_ai.usage.input_tokens" not in a:       # a call that failed reports no usage
            return f"error {a.get('error.type')}"
        return f"stop {a.get('anthropic.message.stop_reason')} · {a['gen_ai.usage.input_tokens']} in · {a['gen_ai.usage.output_tokens']} out"
    bits = [f"hits {a['helpcentre.hits']}"] if "helpcentre.hits" in a else []
    if "helpcentre.page_version" in a:
        bits.append(f"page {a['helpcentre.page_version']}")
    if a.get("tool_result.cut"):
        bits.append(f"cut {a['tool_result.chars']}")
    if span.status.status_code == StatusCode.ERROR:
        bits.append("error")
    return " · ".join(bits)


def show(spans):
    """One trace as a waterfall: each span under its parent, with a bar as long as it took. Lines fit in 80 columns."""
    root = min(spans, key=lambda s: s.start_time)
    total = max(1, (root.end_time - root.start_time) / 1e6)

    def walk(span, depth=0):
        ms = (span.end_time - span.start_time) / 1e6
        bar = " " + "─" * max(1, round(ms / total * 7))
        name = ("└ " if depth else "") + span.name
        print(f"  {name:<27}{bar:<8} {ms:4.0f} ms  {note(span)}".rstrip())
        kids = [s for s in spans if s.parent and s.parent.span_id == span.context.span_id]
        for kid in sorted(kids, key=lambda s: s.start_time):
            walk(kid, depth + 1)

    walk(root)


def spend(spans):
    """Every model call of the run, costed from the usage the responses report, at the price of the
    model that answered. The staged call is not billed. A call that failed reports no usage."""
    calls = [s.attributes for s in spans if s.name == "anthropic.messages.create"]
    cost, on_fallback, real = 0.0, 0, 0
    for a in calls:
        if a.get("anthropic.request.id") == "req_staged":
            continue                                             # staged, so never sent and never billed
        real += 1
        if "gen_ai.usage.input_tokens" not in a:
            continue                                             # the call failed
        model = a.get("gen_ai.response.model")
        if model not in PRICE:
            sys.exit(f"{model} answered, and PRICE has no row for it. Add it, from the pricing page.")
        on_fallback += model == FALLBACK_MODEL
        cost += (a["gen_ai.usage.input_tokens"] * PRICE[model][0]
                 + a["gen_ai.usage.output_tokens"] * PRICE[model][1]) / 1e6
    return real, on_fallback, cost


# ---------------------------------------------------------------- one incident, start to check
def run(question):
    """One request and its spans, with the log and the spans cleared first."""
    LOG.clear()
    exporter.clear()
    reply = answer(question)
    return reply, exporter.get_finished_spans()


def incident(title, question, stage, trace=False):
    """One incident, start to check: stage it, find the origin, make the first move, run the question again."""
    stage()
    reply, spans = run(question)
    origin, why = find_origin(spans, question)
    print(f"\n{title}")
    print("  the log line:")                                       # the JSON whole on its own line, as a log viewer shows it
    print(f"  {LOG[-1] if LOG else '(none)'}")
    line("the answer:", said(reply))
    if trace:
        print("  the trace:")
        show(spans)
    line("where from:", f"{origin or 'nothing on the trace'}: {why}")
    every = list(spans)
    if origin:
        mitigate(origin)
        reply, spans = run(question)
        origin, why = find_origin(spans, question)
        line("after the move:", "PASS, the trace is clean" if origin is None else f"FAIL, still {origin}: {why}")
        line("the answer now:", said(reply))
        every += spans
    REFUSALS_LEFT = 0
    return origin, every


def stage_baseline():
    """The service as it ran before tonight: no cut, the tool on, the help centre up, the page as it was."""
    global REFUSALS_LEFT
    SERVICE.update(tool_result_chars=None, tool_on=True, help_centre_up=True, model=HAIKU)
    PAGES["shipping"] = GOOD_SHIPPING_PAGE
    REFUSALS_LEFT = 0


def stage_release_41():
    stage_baseline()
    SERVICE["tool_result_chars"] = 200


def stage_tool_down():
    stage_baseline()
    SERVICE["help_centre_up"] = False


def stage_page_changed():
    stage_baseline()
    PAGES["shipping"] = "Orders reach you in two to fourteen days. Shipping is free on orders above five hundred rupees."


def stage_refusal():
    global REFUSALS_LEFT
    stage_baseline()
    REFUSALS_LEFT = 1


def main():
    if not client:
        print("\nSKIPPED: no key in ANTHROPIC_API_KEY, so no request was made. Parts 1 to 5 call Claude.")
        return
    print(f"Real calls to {HAIKU}. One call is staged: the refusal in part 5.")
    print(f"\nTHE QUESTION: {QUESTION}")
    origin, every = incident("1 to 3. THE INCIDENT: RELEASE 41 IS LIVE", QUESTION, stage_release_41, trace=True)
    print("\n4. LEARN")
    learn(QUESTION, origin or "agent harness")     # if Claude answered without searching, the cut never happened
    print("\n5. THE SAME THREE STEPS ON THREE MORE INCIDENTS")
    for title, question, stage in (("A TOOL THAT FAILS", SHIPPING_QUESTION, stage_tool_down),
                                   ("A PAGE THAT CHANGED", SHIPPING_QUESTION, stage_page_changed),
                                   ("A REFUSAL, STAGED", QUESTION, stage_refusal)):
        _, spans = incident(title, question, stage)
        every += spans
    calls, on_fallback, cost = spend(every)
    print()
    line("model calls:", f"{calls}, {on_fallback} on the fallback · ${cost:.4f} at list prices, as the responses report")
    print("\nMeasured on this run. The origin is read off the trace. The first move follows.")


if __name__ == "__main__":
    main()
