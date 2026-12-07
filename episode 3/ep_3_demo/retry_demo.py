#!/usr/bin/env python3
"""
PeaceOfCode · CCDV-P Episode 3 · demo
Split a naive retry loop by stop condition, and watch the cost drop.

This is a simulation. No API calls, no keys, fixed seed, so the numbers are the same on
every run. The request mix, the token counts and the prices are ILLUSTRATIVE.

    python3 retry_demo.py
"""
import random
from collections import Counter

# ---------------------------------------------------------------- the illustrative world
N_REQUESTS = 1000
INPUT_TOKENS = 2000          # the prompt riding on every call
FULL_ANSWER = 1200           # output tokens of a complete answer
SMALL_BUDGET = 1000          # the max_tokens the service sends (too small since the update)
BIG_BUDGET = 2000            # the raised max_tokens
PRICE_IN, PRICE_OUT = 3.0, 15.0        # USD per million tokens

# What the first call returns. The model update made answers longer and refusals more common,
# which is the cost spike in the exam's Sample 1.
MIX = [("ok", 600), ("rate_limit", 80), ("overloaded", 40), ("max_tokens", 180), ("refusal", 100)]

ledger = Counter()           # every model call lands here: calls, input tokens, output tokens


class ApiError(Exception):
    def __init__(self, status, kind, retry_after=None):
        super().__init__(f"{status} {kind}")
        self.status, self.kind, self.retry_after = status, kind, retry_after


class Response:
    def __init__(self, stop_reason, output_tokens):
        self.stop_reason, self.output_tokens = stop_reason, output_tokens


def call_model(request, max_tokens):
    ledger["calls"] += 1
    ledger["input"] += INPUT_TOKENS
    kind = request["kind"]
    if kind == "rate_limit" and not request["waited"]:
        raise ApiError(429, "rate_limit_error", retry_after=2)     # too fast: wait, then ask again
    if kind == "overloaded" and random.random() < 0.2:
        raise ApiError(529, "overloaded_error")                   # temporary, on the provider's side
    if kind == "refusal":
        return Response("refusal", 0)                             # declined, on purpose, every time
    if kind == "max_tokens" and max_tokens < FULL_ANSWER:
        ledger["output"] += max_tokens
        return Response("max_tokens", max_tokens)                 # cut off at the budget
    ledger["output"] += FULL_ANSWER
    return Response("end_turn", FULL_ANSWER)


def backoff_and_wait(request, attempt):
    """Exponential backoff with jitter: wait 1, 2, 4 seconds, plus a little randomness."""
    request["waited"] = True                                    # the rate limit clears while we wait
    return 2 ** attempt + random.uniform(0, 0.5)


def retry_transient(request, max_tokens, attempts=3):
    """A rate limit or an overloaded service is a real hiccup: wait a little longer, then retry."""
    last = None
    for attempt in range(attempts):
        try:
            return call_model(request, max_tokens)
        except ApiError as e:
            if e.status not in (429, 529):
                raise                                           # not transient: surface it
            last = e
            backoff_and_wait(request, attempt)
    raise last                                                  # still failing: give up honestly


# ---------------------------------------------------------------- policy 1: the one rule
def one_retry_path(request):
    """Any failed request is retried on a fallback model with backoff, three times. Unchanged."""
    r = None
    for attempt in range(4):                                    # one try plus three retries
        try:
            r = call_model(request, SMALL_BUDGET)
        except ApiError:
            backoff_and_wait(request, attempt)                  # exponential backoff, as before
            continue                                            # then ask again, same request
        if r.stop_reason == "end_turn":
            return "ok"
    if r is None:
        return "errored"
    return "cut_off" if r.stop_reason == "max_tokens" else "refused"


# ---------------------------------------------------------------- policy 2: classify first
def split_by_stop_condition(request):
    """Read the failure class first, then do the one thing that fits it."""
    try:
        r = retry_transient(request, SMALL_BUDGET)               # 429 / 529: wait, then retry
    except ApiError:
        return "errored"                                        # still down after the retries: say so
    if r.stop_reason == "max_tokens":                           # cut off: raise the budget, once
        r = call_model(request, BIG_BUDGET)
    if r.stop_reason == "refusal":                              # declined: leave the retry loop
        return "safety_path"
    return "ok"


# ---------------------------------------------------------------- run both
def run(policy):
    ledger.clear()
    random.seed(7)                                              # identical failures for both policies
    outcomes = Counter(policy({"kind": kind, "waited": False}) for kind, n in MIX for _ in range(n))
    cost = (ledger["input"] * PRICE_IN + ledger["output"] * PRICE_OUT) / 1_000_000
    return outcomes, ledger["calls"], ledger["output"], cost


def main():
    one, calls1, out1, cost1 = run(one_retry_path)
    two, calls2, out2, cost2 = run(split_by_stop_condition)

    def change(a, b):
        return f"{(b - a) / a * 100:+.0f}%"

    print(f"{N_REQUESTS} requests · the same failures go in · only the policy changes"
          f"   [ILLUSTRATIVE FIGURES]\n")
    print(f"{'':38}{'one retry path':>18}{'split by stop':>16}{'':>8}")
    print(f"{'':38}{'':>18}{'condition':>16}{'':>8}")
    print("-" * 80)
    print(f"{'model calls':38}{calls1:>18,}{calls2:>16,}{change(calls1, calls2):>8}")
    print(f"{'output tokens':38}{out1:>18,}{out2:>16,}{change(out1, out2):>8}")
    print(f"{'cost (USD, illustrative prices)':38}{cost1:>18.2f}{cost2:>16.2f}{change(cost1, cost2):>8}")
    print("-" * 80)
    print(f"{'users who got a full answer':38}{one['ok']:>18,}{two['ok']:>16,}")
    print(f"{'users who got a cut-off answer':38}{one['cut_off']:>18,}{two['cut_off']:>16,}")
    print(f"{'refusals, each retried three times':38}{one['refused']:>18,}{0:>16,}")
    print(f"{'refusals sent to a safety path':38}{0:>18,}{two['safety_path']:>16,}")
    print("\nSame failures. Different bill. Classify before you act.")


if __name__ == "__main__":
    main()
