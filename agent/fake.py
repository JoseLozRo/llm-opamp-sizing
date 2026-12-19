"""
A scripted stand-in for Claude: no key, no package, no network. It follows the obvious routine:
ask for candidates, simulate them, fully check the ones that pass the screen, repeat.
Token counts are estimated from text length, so cost figures from it are only rough.
"""
import json

from agent.llm import Reply
from agent.suggest import KNOBS

CHARS_PER_TOKEN = 2.5                # compact JSON full of numbers; a guess until a real count is made


def tokens(*things):
    return int(sum(len(json.dumps(t)) for t in things) / CHARS_PER_TOKEN)


class ScriptedLLM:
    def __init__(self, per_round=4, every=range(45), thinking_tokens=0):
        self.per_round, self.every, self.thinking = per_round, list(every), thinking_tokens
        self.cached = self.n = 0
        self.knobs = {}                                   # tool call id -> knobs it simulated

    def count(self, system, tools, messages):
        return tokens(system, tools, messages)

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
        suggest = [("surrogate_suggest", {"n": self.per_round})]
        if isinstance(last, str):                         # the first message, or a nudge
            return suggest if len(messages) == 1 else []
        results = [(b["tool_use_id"], json.loads(b["content"])) for b in last]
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
