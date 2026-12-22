"""
A scripted stand-in for Claude: no key, no package, no network. It follows the obvious routine:
ask for candidates, simulate them, fully check the ones that pass the screen, repeat.
Token counts are estimated from text length, so cost figures from it are only rough.
"""
import json

import numpy as np

from agent.llm import Reply
from agent.suggest import KNOBS
from surrogate import dataset_v2 as dv

# Characters per token, measured on the first paid run (Haiku 5.5, easy sheet, 2026-12-19): the
# prompt and tools came to 2,218 tokens, the first candidates and the reply before them to 1,178.
PROMPT_CHARS = 2.1
MESSAGE_CHARS = 1.87                 # mostly numbers, so more tokens per character


def tokens(*things, per=MESSAGE_CHARS):
    return int(sum(len(json.dumps(t)) for t in things) / per)


class ScriptedLLM:
    who = "the script"                   # the stop reason reads "the script stopped", not "the agent stopped"

    def __init__(self, per_round=4, every=range(45), thinking_tokens=0, cheap_first=False, own=False, rounds=10):
        self.per_round, self.every, self.thinking = per_round, list(every), thinking_tokens
        self.cheap_first = cheap_first                    # full checks of one reply: lowest screening power first
        self.cached = self.n = 0
        self.knobs = {}                                   # tool call id -> knobs it simulated
        # own=True: a test stand-in for --no-surrogate, not a benchmark method. Instead of asking the
        # surrogate it simulates random buildable designs, `rounds` batches of per_round, from a fixed seed.
        self.own, self.rounds, self.rng = own, rounds, np.random.default_rng(0)

    def count(self, system, tools, messages):
        return tokens(system, tools, per=PROMPT_CHARS) + tokens(messages)

    def send(self, system, tools, messages, timeout):
        calls = self._next(messages)
        content = [{"type": "text", "text": "Next step of the fixed routine."}]
        for name, args in calls:
            self.n += 1
            content.append({"type": "tool_use", "id": f"call_{self.n}", "name": name, "input": args})
            if name == "simulate":
                self.knobs[f"call_{self.n}"] = {k: args[k] for k in KNOBS}
        total = self.count(system, tools, messages)
        usage = {"input": 0, "cache_write": total - self.cached, "cache_read": self.cached,
                 "output": tokens(content) + self.thinking}
        self.cached = total
        return Reply(content, "tool_use" if calls else "end_turn", usage)

    def _next(self, messages):
        last = messages[-1]["content"]
        suggest = self._own() if self.own else [("surrogate_suggest", {"n": self.per_round})]
        if isinstance(last, str):                         # the first message, or a nudge
            return suggest if len(messages) == 1 else []
        results = [(b["tool_use_id"], json.loads(b["content"])) for b in last]
        if self.cheap_first:
            results.sort(key=lambda x: x[1].get("specs", {}).get("power_uW", {}).get("worst") or 0)
        full = [("simulate", {**self.knobs[i], "conditions": self.every}) for i, r in results
                if r.get("passes_screen") and r["verdict"] == "INCOMPLETE" and "note" not in r]
        if full:
            return full
        fresh = [c for _, r in results for c in r.get("candidates", [])]
        if fresh:
            return [("simulate", {**c["knobs"], "conditions": []}) for c in fresh]
        if any("error" in r for _, r in results):
            return []
        return suggest

    def _own(self):
        if self.rounds <= 0:
            return []
        self.rounds -= 1
        out = []
        while len(out) < self.per_round:
            d = dv.from_unit(self.rng.random(12))
            if dv.reject_reason(d) is None:
                out.append(("simulate", {**{k: round(d[k], 4) for k in KNOBS}, "conditions": []}))
        return out
