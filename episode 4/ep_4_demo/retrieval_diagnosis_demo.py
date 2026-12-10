#!/usr/bin/env python3
"""
PeaceOfCode · CCDV-P Episode 4 · demo
A wrong answer from a knowledge-grounded assistant is lost at one stage of the retrieval pipeline.
Measure every stage, name the one that lost it, and fix only that one.

Written the way you would write it at work: the official Claude API SDK for Python (pip install anthropic),
with real calls, a real tool loop, and real citations on the answers.

What is real, and what is simplified
- Real: every call to Claude, the search tool loop, the citations that come back on each answer, and the usage.
  Nothing in this file is staged.
- Simplified, and meant to be swapped for your own stack: the search is keyword-only, a BM25 written out below.
  A production index adds embeddings to it, and the two together are hybrid search. The reranker is a Claude
  call with a JSON schema, so the demo needs only an Anthropic key; production usually puts a reranker model there.

The pipeline, and the number each stage is measured by
  chunking    Does one passage hold the whole answer?           the answer's phrases sit together on one passage
  retrieval   Does the search bring that passage back at all?   its rank among the candidates
  reranking   Does it survive the cut to the top k?             its rank after the rerank, against k
  generation  Does the answer cite it?                          a citation that points at that passage

What it prints
Two runs over the same four questions. Before: passages cut every 160 characters, keyword search, the top three
straight to the model. After: one passage per policy section, a reranker, and Claude running the search tool
itself. For each question, one line per stage up to and including the one that lost the answer, the answer's
text, and the verdict. At the end, a table, and the calls, tokens and spend of each run.
The first run's stage lines come from this file's own index, so they are the same on every run. What the second
run finds depends on what Claude searches for.

Before you run
- Python 3.10 or newer, and the current SDK:
      python3 -m venv .venv && source .venv/bin/activate && pip install anthropic
- A key in the environment:  export ANTHROPIC_API_KEY=sk-ant-...
- One warm-up call, then four calls in the first run and up to seven per question in the second, depending on
  how many searches Claude makes. That costs a few cents, and the run prints the exact spend.
- The file runs unchanged against a gateway or a local stand-in: point ANTHROPIC_BASE_URL at it.

Checked before shipping
Every branch, including a 400, a 401, a 404, a 429, a 500 and a 529 from the API, was run end to end with
anthropic 2.17.0 on Python 3.11 and 3.13 against a local stand-in for the Messages API. It has not been run
against the live API.

    python3 retrieval_diagnosis_demo.py
"""
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Optional

try:
    import anthropic
except ImportError:
    sys.exit("This demo needs the current Claude API SDK on Python 3.10 or newer:\n"
             "  python3 -m venv .venv && source .venv/bin/activate && pip install -U anthropic")

# ---------------------------------------------------------------- the service
MODEL = "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50   # USD per million tokens, claude-haiku-5-5, December 2026. Re-check before you trust the bill.
CHUNK_SIZE = 160                     # before: passages are cut every 160 characters, wherever the cut falls
N_CANDIDATES = 8                     # the search brings back eight passages ...
TOP_K = 3                            # ... and only the best three reach the model
MAX_SEARCHES = 3                     # Claude may search three times for one question

# The lowest thinking setting and the lowest effort this model accepts. It has no temperature to lower,
# and it refuses a forced tool call, so `auto` is the only tool choice and the prompt says when to search.
SETTINGS = {"thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}}

ANSWER_RULES = ("Answer in one or two sentences, and only from the help-centre pages. If they do not contain "
                "the answer, say exactly that. Do not guess.")
SYSTEM_RAG = "You answer customers for Northwind Home Store. " + ANSWER_RULES
SYSTEM_AGENT = ("You answer customers for Northwind Home Store. Search the help centre before you answer, and "
                "search again with different words if the first pages do not help. " + ANSWER_RULES)
SEARCH_TOOL = {
    "name": "search_knowledge_base",
    "description": "Search the help-centre pages by keyword. Returns the best-matching passages with their titles.",
    "input_schema": {"type": "object",
                     "properties": {"query": {"type": "string", "description": "Keywords to search for"}},
                     "required": ["query"], "additionalProperties": False},
    "strict": True,
}

# ---------------------------------------------------------------- the knowledge base, and the questions
# Eight help-centre pages of Northwind Home Store. A line that starts with "## " opens a policy section.
HELP_CENTRE = {
    "kb://returns": ("Returns policy", """## Return windows
Items bought in a store can be returned within 30 days.
Items bought online can be returned within 45 days of delivery.
## What you need
Bring the original bill, or the order number for online buys.
Without it, we can offer a store credit only.
## Restocking fee
A restocking fee applies to large appliances and to televisions.
It is ten percent of the price, taken off the refund.
## Non-returnable items
Perfumes, innerwear, and gift cards cannot be returned."""),
    "kb://exchanges": ("Exchanges", """## Exchange window
An item can be exchanged at any store within its return window.
Bring the bill or the order number.
## Without the bill
Without the bill or the order number, we cannot exchange an item.
Our staff can look up an online order by phone number."""),
    "kb://faulty": ("Faulty and damaged items", """## Faulty items
Damaged or faulty items are replaced free of charge within the warranty period.
After the warranty, repairs are charged at cost.
## Report a problem
Tell us within 48 hours of delivery, with photos.
We send a replacement or arrange a repair."""),
    "kb://shipping": ("Shipping and delivery", """## Return shipping
Return shipping is free for damaged or faulty items.
In every other case the customer pays for it.
## Tracking
You get a tracking number when the parcel leaves our warehouse.
## Dispatch times
We send out orders within two working days.
## Shipping charges
Shipping is free for orders above five hundred rupees.
Smaller orders pay forty rupees.
## Delayed parcels
A parcel that has arrived more than seven days late gets a voucher of one hundred rupees."""),
    "kb://warranty": ("Warranty", """## Warranty period
Large appliances carry a warranty of twenty-four months.
Everything else carries a warranty of six months.
## Making a claim
Call the support line with the bill or the order number.
You pay nothing for a repair that the warranty covers."""),
    "kb://gift": ("Gift receipts", """## Gift receipts
Ask for a gift receipt at the billing counter.
The price is not printed on it.
## Returning a gift
A gift can be exchanged or credited for its value.
Refunds go to the original payment method only."""),
    "kb://credit": ("Store credit", """## When we issue credit
Store credit is given for returns without a bill.
It is valid for one year in all our stores.
## Using credit
Credit can be combined with one other offer.
The remaining balance stays on the card."""),
    "kb://refunds": ("Payments and refunds", """## Refund timing
Refunds reach the card in five to seven working days.
Cash refunds are given only at the billing counter.
## Part payments
Items bought partly with a gift card are refunded to the card and as credit."""),
}


@dataclass
class Question:
    name: str
    text: str
    answer_in: str            # a phrase that appears in the passage that answers it
    together: list            # phrases that must sit on ONE passage for the answer to be complete


# Each question is lost somewhere else: nowhere, at chunking, at retrieval, at reranking.
QUESTIONS = [
    Question("return window", "How many days do I have to return something I bought online?",
             "45 days of delivery", ["45 days of delivery"]),
    Question("restocking fee", "Is there a restocking fee, and how much is it?",
             "ten percent", ["restocking fee", "ten percent", "large appliances"]),
    Question("stopped working", "My mixer-grinder stopped working two weeks after delivery. What can I do?",
             "replaced free of charge", ["replaced free of charge"]),
    Question("broken on arrival", "My order arrived broken. Do I have to pay to send it back?",
             "customer pays", ["customer pays"]),
]


# ---------------------------------------------------------------- stage 1: chunking
@dataclass
class Passage:
    source: str               # a stable id. The citation that comes back carries it
    title: str
    lines: list               # one text block per line: the smallest unit Claude can cite

    @property
    def text(self):
        return " ".join(self.lines)


def by_section(page, title, body):
    """After: one passage per policy section, its heading kept with its lines."""
    passages, heading, lines = [], "", []
    for line in body.splitlines():
        if line.startswith("## "):                     # a new heading: close the section above it
            if lines:
                passages.append(Passage(f"{page}#{slug(heading)}", f"{title} · {heading}", lines))
            heading, lines = line[3:], []
        else:
            lines.append(line)
    passages.append(Passage(f"{page}#{slug(heading)}", f"{title} · {heading}", lines))
    return passages


def slug(heading):
    return heading.lower().replace(" ", "-")


def by_size(page, title, body):
    """Before: the page cut every CHUNK_SIZE characters, wherever the cut falls. Headings are only words here."""
    text = " ".join(line.strip().replace("## ", "") for line in body.splitlines())
    cuts = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE)]
    return [Passage(f"{page}#cut-{n}", f"{title} (cut {n} of {len(cuts)})", [cut])
            for n, cut in enumerate(cuts, 1)]


def holds_whole_answer(passages, question):
    """Stage 1, measured: does any one passage hold every phrase the answer needs?"""
    return any(all(phrase in p.text.lower() for phrase in question.together) for p in passages)


def cut_apart(passages, question):
    """The evidence for a split: which two phrases no single passage holds together."""
    for first in question.together:
        for second in question.together:
            if not any(first in p.text.lower() and second in p.text.lower() for p in passages):
                return f'"{first}" is on one passage, "{second}" on another'


# ---------------------------------------------------------------- stage 2: retrieval
STOP_WORDS = set("""a an the is are was were be been being am to of in on at for from by with and or if it its this
that these those there here do does did done can could will would should shall may might must have has had i you he
she we they me my your our us them their what which who whom whose when where why how as not no yes after before
within over under into about than then so also just only any all some more most other another up down out off per
via""".split())


def keywords(text):
    """Lower-case words without the empty ones, a trailing s dropped: the cheapest stem there is."""
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w
            for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP_WORDS]


class KeywordIndex:
    """Stage 2: keyword search, the word-matching half of hybrid search, scored as a BM25."""

    def __init__(self, passages):
        self.passages = passages
        self.pages = [keywords(f"{p.title} {p.text}") for p in passages]
        self.average = sum(map(len, self.pages)) / len(self.pages)
        pages_with = Counter(word for page in self.pages for word in set(page))
        # A word found on few pages says more than a word found on many: its inverse document frequency
        self.weight = {w: math.log(1 + (len(self.pages) - n + 0.5) / (n + 0.5)) for w, n in pages_with.items()}

    def search(self, query, n):
        """Up to n passages that share a word with the query, best match first. No word in common: not a candidate."""
        wanted = set(keywords(query))
        scored = []
        for i, page in enumerate(self.pages):
            seen = Counter(word for word in page if word in wanted)
            if seen:
                length = 0.25 + 0.75 * len(page) / self.average      # a short page saying it once beats a long one
                scored.append((sum(self.weight[w] * c * 2.2 / (c + 1.2 * length) for w, c in seen.items()), i))
        return [i for _, i in sorted(scored, key=lambda s: (-s[0], s[1]))][:n]


# ---------------------------------------------------------------- every call to Claude, counted
client = anthropic.Anthropic()      # reads ANTHROPIC_API_KEY, and ANTHROPIC_BASE_URL when a gateway sits in front
ledger = Counter()                  # every call lands here: calls, input tokens, output tokens


class CallFailed(Exception):
    """The API answered with an error. The status and type travel with it."""


def create(**request):
    """One call to the Messages API, counted. An error from the API is raised to the question that made the call."""
    ledger["calls"] += 1
    try:
        response = client.messages.create(model=MODEL, **(SETTINGS | request))     # the request's own settings win
    except anthropic.APIStatusError as e:
        raise CallFailed(f"{e.status_code} {e.type}") from e
    ledger["input"] += response.usage.input_tokens
    ledger["output"] += response.usage.output_tokens
    return response


def warm_up():
    """One real call before the demo, so a missing key, a wrong key or a wrong model fails here, plainly."""
    try:
        client.messages.create(model=MODEL, max_tokens=1, messages=[{"role": "user", "content": "Ready?"}], **SETTINGS)
    except (anthropic.APIError, TypeError) as e:        # a TypeError here is the SDK finding no key
        sys.exit(f"The warm-up call failed, so the demo stops here. {type(e).__name__}: {e}")


# ---------------------------------------------------------------- stages 2 to 4, as one pipeline
@dataclass
class Result:
    question: Question
    whole: bool = False                 # stage 1: one passage holds the whole answer
    candidate_rank: Optional[int] = None    # stage 2: the answering passage's rank among the candidates
    final_rank: Optional[int] = None        # stage 3: its rank once the list that goes to the model is final
    cited: list = None                  # stage 4: the passages the answer cites
    covered: float = 0.0                # stage 4: the share of the answer's text that sits under a citation
    answer: str = ""
    note: str = ""                      # why there is no answer, when there is none


def lost_at(result):
    """The decision: name the first stage that lost the answer."""
    if not result.whole:
        return "chunking"           # no passage holds the whole answer
    if result.candidate_rank is None:
        return "retrieval"          # the search never brought that passage back
    if result.final_rank > TOP_K:
        return "reranking"          # cut before the model saw it
    if not result.cited:
        return "generation"         # seen, and the answer doesn't cite it
    return "grounded"


class Pipeline:
    """One configuration of the four stages, and a measurement for each."""

    def __init__(self, chunker, rerank=False, agent=False):
        self.passages = [p for page, (title, body) in HELP_CENTRE.items() for p in chunker(page, title, body)]
        self.index = KeywordIndex(self.passages)
        self.with_rerank, self.agent = rerank, agent
        self.question = ""                      # the customer's question, for the reranker
        self.given, self.ranks = [], []         # passages given to the model, in order · (candidates, final) per search

    def search_knowledge_base(self, query):
        """Stages 2 and 3, and what the search tool returns: the top k passages as search_result blocks,
        so that Claude can cite them. Nothing found is said in plain text, not raised as an error."""
        candidates = self.index.search(query, N_CANDIDATES)
        if not candidates:
            return [{"type": "text", "text": "No results found."}]
        final = self.rerank(candidates) if self.with_rerank and len(candidates) > 1 else candidates
        self.ranks.append((candidates, final))
        self.given.extend(final[:TOP_K])
        # the few that reach the model, in blocks Claude can cite
        best = [self.passages[i] for i in final[:TOP_K]]
        return [{"type": "search_result", "source": p.source, "title": p.title,
                 "content": [{"type": "text", "text": line} for line in p.lines],
                 "citations": {"enabled": True}} for p in best]

    def rerank(self, candidates):
        """Stage 3: a stronger reader puts the candidates in order of how well they answer the customer's
        question, best first. The keywords only find candidates; the question decides their order.
        If its call is refused or cut off, the search's own order stands."""
        listing = "\n\n".join(f"[{n}] {self.passages[i].title}\n{self.passages[i].text}"
                              for n, i in enumerate(candidates))
        order = {"type": "object",
                 "properties": {"order": {"type": "array", "items": {"type": "integer",
                                                                     "minimum": 0, "maximum": len(candidates) - 1}}},
                 "required": ["order"], "additionalProperties": False}
        response = create(max_tokens=200, system="A customer asked a store's help centre a question. Give the "
                           "numbers of the passages that help answer it, best first. Leave out the rest.",
                           messages=[{"role": "user", "content": f"{self.question}\n\n{listing}"}],
                           output_config={"effort": "low", "format": {"type": "json_schema", "schema": order}})
        best = []
        if response.stop_reason == "end_turn":
            text = "".join(block.text for block in response.content if block.type == "text")
            try:
                best = [candidates[n] for n in json.loads(text)["order"] if n in range(len(candidates))]
            except (KeyError, TypeError, ValueError):       # not the JSON asked for: keep the search's order
                best = []
        return list(dict.fromkeys(best)) + [i for i in candidates if i not in best]

    def answer_once(self, question):
        """One-shot RAG: search once, put the top passages in the question, and ask once."""
        found = self.search_knowledge_base(question)
        content = found + [{"type": "text", "text": question}]
        return create(max_tokens=600, system=SYSTEM_RAG,
                      messages=[{"role": "user", "content": content}])

    def answer_by_searching(self, question):
        """Agentic search: Claude runs the search tool itself, reads what comes back, and searches again with
        new words if the first pages do not help. The loop stops at MAX_SEARCHES."""
        messages = [{"role": "user", "content": question}]
        for _ in range(MAX_SEARCHES):
            response = create(max_tokens=600, system=SYSTEM_AGENT, tools=[SEARCH_TOOL],
                              tool_choice={"type": "auto"}, messages=messages)
            calls = [block for block in response.content if block.type == "tool_use"]
            if not calls:                                   # no tool call: this is the answer
                return response
            messages.append({"role": "assistant", "content": response.content})     # thinking blocks too, unchanged
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call.id,
                 "content": self.search_knowledge_base(call.input["query"])} for call in calls]})
        return None                                         # still searching: this question goes unanswered

    def measure(self, question):
        """Run the stages for one question and write down what each did."""
        self.question = question.text
        self.given, self.ranks = [], []
        response = self.answer_by_searching(question.text) if self.agent else self.answer_once(question.text)
        result = Result(question, whole=holds_whole_answer(self.passages, question))
        if response is None:                                # the loop ran out of searches
            result.note = f"no answer after {MAX_SEARCHES} searches"
            return result
        answering = {i for i, p in enumerate(self.passages) if question.answer_in.lower() in p.text.lower()}
        found = [(candidates.index(i) + 1, final.index(i) + 1)          # ranks count from 1
                 for candidates, final in self.ranks for i in answering if i in final]
        if found:
            result.candidate_rank, result.final_rank = min(found)
        result.cited, result.covered, result.answer = read_citations(response, self.given)
        if response.stop_reason != "end_turn":
            result.note = f"the answer stopped early: stop reason {response.stop_reason}"
        return result


def read_citations(response, given):
    """Stage 4, measured: which passages the answer cites, how much of its text sits under a citation,
    and the text itself. A citation's search_result_index counts the search_result blocks of the request in order."""
    cited, under, total, text = [], 0, 0, ""
    for block in response.content:
        if block.type != "text" or not block.text.strip():
            continue
        text += block.text + " "
        total += len(block.text)
        if block.citations:
            under += len(block.text)
            cited += [given[c.search_result_index] for c in block.citations if c.type == "search_result_location"]
    return sorted(set(cited)), (under / total if total else 0.0), text


# ---------------------------------------------------------------- show it
def verdict(result):
    return "not answered" if result.note else lost_at(result)


def show(pipeline, result):
    """One line per stage, up to and including the one that lost the answer."""
    if result.note:
        print(f"      {result.note}")
        return
    sent = result.final_rank is not None and result.final_rank <= TOP_K
    stages = [
        ("chunking", "ok" if result.whole else "SPLIT",
         "the whole answer sits on one passage" if result.whole else cut_apart(pipeline.passages, result.question)),
        ("retrieval", "ok" if result.candidate_rank else "MISS",
         f"the answering passage is candidate {result.candidate_rank} of {N_CANDIDATES}" if result.candidate_rank
         else f"none of the {N_CANDIDATES} candidates holds the answer"),
        ("reranking", "ok" if sent else "CUT",
         f"it goes to the model: rank {result.final_rank} of the top {TOP_K}" if sent
         else f"it was cut at rank {result.final_rank}: only the top {TOP_K} go to the model"),
        ("generation", "ok" if result.cited else "UNCITED",
         f"the answer cites {', '.join(pipeline.passages[i].title for i in result.cited)}, "
         f"{result.covered:.0%} of its text under a citation" if result.cited else "the answer cites no passage"),
    ]
    for stage, status, evidence in stages:
        print(f"      {stage:<11} {status:<8} {evidence}")
        if stage == lost_at(result):
            break


def run(title, **config):
    pipeline = Pipeline(**config)
    ledger.clear()
    results = []
    print(f"\n{title}")
    for question in QUESTIONS:
        print(f"  {question.text}")
        try:
            result = pipeline.measure(question)
        except CallFailed as e:
            result = Result(question, note=f"not answered: the API returned {e}")
        show(pipeline, result)
        if result.answer:
            print(f"      answer      {result.answer.strip()[:150]}")
        print(f"      -> {verdict(result).upper()}")
        results.append(result)
    return results, ledger.copy()      # a Counter, so a run with no successful call reports zeros


def spend(tokens):
    """No prompt caching in this demo, so input plus output is the whole bill."""
    return (tokens["input"] * PRICE_IN + tokens["output"] * PRICE_OUT) / 1e6


def main():
    print(f"Real calls to {MODEL}. Nothing is staged. Four questions, two runs, one knowledge base.")
    warm_up()
    before, b = run(f"BEFORE · passages cut every {CHUNK_SIZE} characters · keyword search · the top {TOP_K} "
                    "straight to the model", chunker=by_size)
    after, a = run("AFTER · one passage per section · a reranker · Claude runs the search",
                   chunker=by_section, rerank=True, agent=True)

    lost = Counter(verdict(r) for r in before)
    fixed = sum(verdict(r) == "grounded" for r in after)
    rows = [(first.question.name, verdict(first), verdict(second)) for first, second in zip(before, after)]
    rows += [("answers citing it", f"{lost['grounded']} of {len(before)}", f"{fixed} of {len(after)}"),
             ("model calls", b["calls"], a["calls"]),
             ("input tokens", f"{b['input']:,}", f"{a['input']:,}"),
             ("output tokens", f"{b['output']:,}", f"{a['output']:,}"),
             ("spend (USD)", f"{spend(b):.4f}", f"{spend(a):.4f}")]
    print("\nSUMMARY")
    print(f"  {'':20}{'before':<22}after")
    for name, first, second in rows:
        print(f"  {name:20}{first:<22}{second}")
    where = ", ".join(f"{n} at {stage}" for stage, n in lost.items() if stage != "grounded")
    print(f"\nMeasured on this run. Before: {len(before) - lost['grounded']} of {len(before)} answers did not "
          f"cite the passage that holds the answer ({where}). After: {fixed} of {len(after)} cite it, on "
          f"{a['calls']} calls against {b['calls']}. Find the stage that lost it, then fix that stage.")


if __name__ == "__main__":
    main()
