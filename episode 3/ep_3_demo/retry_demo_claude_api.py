#!/usr/bin/env python3
"""
PeaceOfCode · CCDV-P Episode 3 · demo, the real-SDK version
Split a naive retry loop by stop condition, and watch the cost drop.

retry_demo.py, written the way you would write it at work: the official Claude API SDK for
Python (pip install anthropic), with real calls, real stop reasons and real usage.

What is real, and what is staged
- Real: every healthy call, and the cut-off answer. The service sends a small max_tokens, the
  API really stops with stop_reason "max_tokens", and the raised budget really fixes it.
- Staged: a rate limit (429), an overloaded service (529), the monthly spend cap (a 429 that
  carries an error code) and a refusal (a 200 with stop_reason "refusal"). Nobody can order
  those on demand, and hammering the API to provoke them would not be a demo. So `Faults`,
  below, answers those requests on your machine and lets every other request through. The
  SDK parses them exactly as it parses the real ones, so the code meets the same classes it
  would meet in production. Staged responses use no tokens.

What it prints
One line per call as it happens: the stop reason or the error, with its tokens. Then a table
that compares the two policies on calls, tokens, spend, and what each customer got.

Before you run
- Python 3.10 or newer, and the current SDK:
      python3 -m venv .venv && source .venv/bin/activate && pip install anthropic
- A key in the environment:  export ANTHROPIC_API_KEY=sk-ant-...
- It makes one warm-up call, then fourteen calls in the demo if the API behaves, and costs a
  few cents. The run prints the exact spend.

    python3 retry_demo_claude_api.py
"""
import random
import sys
import time
from collections import Counter, namedtuple

try:
    import anthropic
    import httpx2                     # the SDK's own HTTP library, installed with it
except ImportError:
    sys.exit("This demo needs the current Claude API SDK on Python 3.10 or newer:\n"
             "  python3 -m venv .venv && source .venv/bin/activate && pip install -U anthropic")

# ---------------------------------------------------------------- the service
MODEL = "claude-sonnet-5-5"
SMALL_BUDGET = 200          # the max_tokens this service sends with every request
BIG_BUDGET = 1000           # what the careful policy allows a cut-off answer
NAIVE_RETRIES = 3           # the one rule: one try plus three retries, whatever went wrong
TRANSIENT_RETRIES = 2       # the careful policy: a hiccup gets two retries, then give up honestly
PRICE_IN, PRICE_OUT = 2.0, 10.0      # USD per million tokens, December 2026. Re-check before you trust the bill.

SYSTEM = ("You answer customer questions from the returns policy. Answer from the policy only. "
          "Keep it to two sentences, unless the customer asks for a longer explanation.")
POLICY = """
Returns policy, Northwind Home Store
1. Items bought in a store can be returned within 30 days. Items bought online within 45 days of delivery.
2. Sale items can be returned, unless the ticket says final sale.
3. Bring the original bill, or the order number for online buys. Without it, we can offer a store credit only.
4. Large appliances carry a restocking fee of ten percent, and must be returned within 14 days.
5. Return shipping is free for damaged or faulty items. In every other case the customer pays it.
6. A late return, up to 15 days past the window, is accepted at the store manager's discretion.
"""

# One morning of requests: what happens to each one, and the customer's question.
Job = namedtuple("Job", "name fault question")
REQUESTS = [
    Job("healthy", "", "How many days do I have to return something I bought in a store?"),
    Job("healthy", "", "Can I return an item that was on sale?"),
    Job("rate limit", "rate-limit", "Do I need the bill to return something?"),
    Job("overloaded", "overloaded", "Is there a fee for returning a large appliance?"),
    Job("spend cap", "spend-limit", "Who pays for return shipping?"),
    Job("cut off", "", "Explain our whole returns policy to a new customer, step by step, in about 250 words."),
    # An ordinary question, on purpose. A real refusal comes from a safety classifier and
    # cannot be asked for, so its response is staged and this text is never sent.
    Job("refusal", "refusal", "What should I do if my return is late?"),
]

# ---------------------------------------------------------------- the staged failures
ERRORS = {                  # status, error type, error.details, headers
    "rate-limit": (429, "rate_limit_error", None, {"retry-after": "1"}),
    "overloaded": (529, "overloaded_error", None, {}),
    "spend-limit": (429, "rate_limit_error", {"error_code": "enforced_spend_limit_reached"}, {}),
}
MESSAGES = {
    "rate-limit": "This request would exceed your organization's rate limit. Please try again later.",
    "overloaded": "The API is temporarily overloaded.",
    "spend-limit": "You have reached your organization's API usage limits.",
}
REFUSAL = {                 # the shape a real refusal has, with no token counts behind it
    "id": "msg_demo_refusal",
    "type": "message",
    "role": "assistant",
    "model": MODEL,
    "content": [],
    "stop_reason": "refusal",
    "stop_sequence": None,
    "stop_details": {"type": "refusal", "category": None, "explanation": None},
    "usage": {"input_tokens": 0, "output_tokens": 0},
}


class Faults(httpx2.BaseTransport):
    """The real API, plus the responses a live run cannot order on demand."""

    def __init__(self):
        self.real = httpx2.HTTPTransport()
        self.tripped = set()

    def handle_request(self, request):
        fault = request.headers.pop("x-demo-fault", None)
        if fault == "refusal":                           # every time: the model declines on purpose
            return httpx2.Response(200, json=REFUSAL)
        if fault in ERRORS:
            every_time = fault == "spend-limit"          # a hiccup clears on its own. A monthly cap does not
            if every_time or fault not in self.tripped:
                self.tripped.add(fault)
                return self.error_response(fault)
        return self.real.handle_request(request)

    def error_response(self, fault):
        status, kind, details, headers = ERRORS[fault]
        error = {"type": kind, "message": MESSAGES[fault]}
        if details:
            error["details"] = details
        return httpx2.Response(status, headers=headers,
                               json={"type": "error", "error": error, "request_id": "req_demo"})


def new_client():
    """The SDK would retry a 429 or a 5xx twice on its own. max_retries=0 switches that off,
    so the loop below is the one deciding."""
    return anthropic.Anthropic(max_retries=0, http_client=anthropic.DefaultHttpxClient(transport=Faults()))


ledger = Counter()          # every call lands here: calls, input tokens, output tokens


def trace(text):
    print("      " + text, flush=True)


def call_model(client, job, max_tokens):
    ledger["calls"] += 1                               # a failed attempt is a call too
    try:
        r = client.messages.create(
            model=MODEL,
            max_tokens=max_tokens,
            system=SYSTEM + POLICY,
            messages=[{"role": "user", "content": job.question}],
            thinking={"type": "between_tools"},         # text only, no thinking tokens, so the bill is readable
            extra_headers={"x-demo-fault": job.fault},  # read by Faults. It never reaches the API
        )
    except anthropic.APIStatusError as e:
        trace(f"error        {e.status_code} {e.type}" + (f" ({e.error_code})" if e.error_code else ""))
        raise
    trace(f"{r.stop_reason:<12} in {r.usage.input_tokens:>4}  out {r.usage.output_tokens:>4}")
    ledger["input"] += r.usage.input_tokens
    ledger["output"] += r.usage.output_tokens
    return r


def warm_up():
    """One real call before the demo, so a missing key, a wrong key or a wrong model fails here, plainly."""
    client = new_client()
    try:
        client.messages.create(model=MODEL, max_tokens=1, system=SYSTEM + POLICY,
                               messages=[{"role": "user", "content": "Ready?"}],
                               thinking={"type": "between_tools"})
    finally:
        client.close()


def wait_before_retry(e, attempt):
    """Wait what the API asked for. Otherwise a little longer each time, with a little randomness."""
    asked = e.response.headers.get("retry-after")
    time.sleep(float(asked) if asked else min(8.0, 0.5 * 2 ** attempt) + random.uniform(0, 0.5))


# ---------------------------------------------------------------- policy 1: the one rule
def one_retry_path(client, job):
    """Any failed request is retried, unchanged, three times, with backoff. Whatever went wrong."""
    for attempt in range(1 + NAIVE_RETRIES):
        r = None
        try:
            r = call_model(client, job, SMALL_BUDGET)
        except anthropic.APIStatusError as e:           # not even looked at. Wait, then ask again
            if attempt < NAIVE_RETRIES:                # no point waiting after the last try
                wait_before_retry(e, attempt)
            continue
        if r.stop_reason == "end_turn":
            return "full"
    if r is None:                                       # every try came back as an error
        return "errored"
    return "cut off" if r.stop_reason == "max_tokens" else "refused"


# ---------------------------------------------------------------- policy 2: classify first
def retry_transient(client, job, max_tokens, attempts=1 + TRANSIENT_RETRIES):
    """A rate limit or an overloaded service is a real hiccup: wait, then try again. Nothing else is."""
    for attempt in range(attempts):
        try:
            return call_model(client, job, max_tokens)
        except anthropic.EnforcedSpendLimitReachedError:
            raise                                      # the monthly spend cap: the same 429, not a hiccup
        except (anthropic.RateLimitError, anthropic.InternalServerError) as e:
            if attempt < attempts - 1:                 # 429, 529, 500: a little longer each time
                wait_before_retry(e, attempt)
    return None                                        # still failing after the retries


def split_by_stop_condition(client, job):
    """Read the failure class first, then do the one thing that fits it."""
    try:
        r = retry_transient(client, job, SMALL_BUDGET)
    except anthropic.EnforcedSpendLimitReachedError:
        return "stopped"                               # waiting cannot fix it until next month, or a higher tier
    if r is None:
        return "errored"                               # still down after the retries: say so
    if r.stop_reason == "max_tokens":                  # cut off: raise the budget, once
        r = retry_transient(client, job, BIG_BUDGET)
    if r is None:
        return "errored"
    # The exam's answer (Sample 1): a refusal leaves the retry loop for a safety-handling path.
    # The API docs also describe a deliberate second chance on another model for a refused
    # request (the fallbacks parameter, or the SDK's refusal-fallback middleware). Either way
    # it is a decision made on purpose, ahead of time. Never a blind retry.
    if r.stop_reason == "refusal":
        return "safety path"
    return "full" if r.stop_reason == "end_turn" else "cut off"


# ---------------------------------------------------------------- run both
def run(title, policy):
    ledger.clear()
    client = new_client()                              # a fresh client, so the staged hiccups trip again
    outcomes = Counter()
    print(f"\n{title}")
    try:
        for job in REQUESTS:
            print(f"  {job.name}")
            outcomes[policy(client, job)] += 1
    finally:
        client.close()
    # No prompt caching in this demo, so input plus output is the whole bill
    spend = (ledger["input"] * PRICE_IN + ledger["output"] * PRICE_OUT) / 1_000_000
    return outcomes, ledger["calls"], ledger["input"], ledger["output"], spend


def main():
    print("Real calls to " + MODEL + ". Staged, with no tokens: rate limit, overloaded, spend cap, refusal.")
    warm_up()

    one = run("Policy 1: one retry path. Anything that fails is retried, unchanged.", one_retry_path)
    two = run("Policy 2: split by stop condition. Classify first, then act.", split_by_stop_condition)
    full1, calls1, in1, out1, spend1 = one
    full2, calls2, in2, out2, spend2 = two

    def change(a, b):
        return f"{(b - a) / a * 100:+.0f}%"

    print(f"\n{len(REQUESTS)} requests · the same failures go in · only the policy changes · real calls\n")
    print(f"{'':38}{'one retry path':>18}{'split by stop':>16}{'':>8}")
    print(f"{'':38}{'':>18}{'condition':>16}{'':>8}")
    print("-" * 80)
    print(f"{'model calls':38}{calls1:>18,}{calls2:>16,}{change(calls1, calls2):>8}")
    print(f"{'input tokens':38}{in1:>18,}{in2:>16,}{change(in1, in2):>8}")
    print(f"{'output tokens':38}{out1:>18,}{out2:>16,}{change(out1, out2):>8}")
    print(f"{'spend (USD)':38}{spend1:>18.4f}{spend2:>16.4f}{change(spend1, spend2):>8}")
    print("-" * 80)
    print(f"{'users who got a full answer':38}{full1['full']:>18,}{full2['full']:>16,}")
    print(f"{'users who got a cut-off answer':38}{full1['cut off']:>18,}{full2['cut off']:>16,}")
    print(f"{'refusals, each retried three times':38}{full1['refused']:>18,}{0:>16,}")
    print(f"{'refusals sent to a safety path':38}{0:>18,}{full2['safety path']:>16,}")
    print(f"{'still failing when the retries ran out':38}{full1['errored']:>18,}{full2['errored']:>16,}")
    print(f"\nSame failures went in. {calls1} calls became {calls2}, and {full1['full']} full answers became "
          f"{full2['full']}. Classify before you act.")


if __name__ == "__main__":
    main()
