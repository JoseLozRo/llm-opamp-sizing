"""
Calls to Claude, with the cost checked before every call.

The anthropic package and the key are needed only when ClaudeLLM is created. The key comes from the
environment variable ANTHROPIC_API_KEY only, and is removed from the environment once the client has
it, so ngspice and other child processes never see it. It is never printed or logged.
"""
import os
from dataclasses import dataclass, field

from agent import config as cfg


class CostCap(Exception):
    """The next call could take the run over its cost cap."""


class LLMError(Exception):
    """A call failed. There are no retries: the run stops and the call counts at its worst case."""


@dataclass
class Reply:
    content: list                    # blocks as dicts, for reading and logging
    stop_reason: str
    usage: dict                      # input, cache_write, cache_read, output tokens
    raw: object = None               # what goes back into the conversation, unchanged
    extra: dict = field(default_factory=dict)


class CostMeter:
    def __init__(self, model, cap=cfg.MAX_COST_USD):
        if model not in cfg.PRICES:
            raise ValueError(f"no price known for model {model!r}; add it to agent/config.py")
        self.model, self.price, self.cap = model, cfg.PRICES[model], cap
        self.spent, self.calls = 0.0, []

    def worst(self, tokens):
        """Highest possible cost of a call: all input as a cache write, the reply at full length."""
        return (tokens * cfg.COUNT_SLACK * self.price["cache_write"] + cfg.MAX_TOKENS * self.price["output"]) / 1e6

    def check(self, tokens):
        limit = cfg.MAX_PROMPT.get(self.model)
        if limit and tokens * cfg.COUNT_SLACK > limit:
            raise CostCap(f"prompt of about {tokens} tokens is over the {limit} limit for {self.model}")
        if self.spent + self.worst(tokens) > self.cap:
            raise CostCap(f"spent ${self.spent:.4f}; the next call could cost ${self.worst(tokens):.4f}, "
                          f"over the ${self.cap:.2f} cap")

    def cost(self, usage):
        return sum(usage[k] * self.price[k] for k in ("input", "cache_write", "cache_read", "output")) / 1e6

    def add(self, usage):
        c = self.cost(usage)
        self.spent += c
        self.calls.append({**usage, "usd": c})
        return c

    def add_failed(self, tokens):
        self.spent += self.worst(tokens)
        self.calls.append({"failed": True, "usd": self.worst(tokens)})


def ask(llm, meter, system, tools, messages, timeout):
    """One paid call: count (free), check the cap, send, book the real cost."""
    try:
        tokens = llm.count(system, tools, messages)
    except Exception as e:
        raise LLMError(f"token count failed: {type(e).__name__}") from e
    meter.check(tokens)
    try:
        reply = llm.send(system, tools, messages, timeout)
    except Exception as e:
        meter.add_failed(tokens)
        raise LLMError(f"{type(e).__name__} (status {getattr(e, 'status_code', None)})") from e
    meter.add(reply.usage)
    return reply


def check_paid_allowed(env=None):
    """Stop unless this is a terminal of Jose's own that has the key."""
    env = os.environ if env is None else env
    if env.get("CLAUDECODE") or env.get("CLAUDE_CODE_ENTRYPOINT"):
        raise SystemExit("Refused: this shell belongs to Claude Code. Run the paid agent from a separate terminal.")
    if not env.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set. In this terminal run:\n"
                         "  read -rs ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY")


class ClaudeLLM:
    def __init__(self, model=cfg.MODEL):
        check_paid_allowed()
        try:
            import anthropic
        except ImportError:
            raise SystemExit('The anthropic package is missing:\n'
                             '  python3 -m pip install --user --break-system-packages "anthropic==2.23.0"')
        self.model = model
        # max_retries=0: the package would otherwise repeat a failed call by itself, unseen by the meter
        self.client = anthropic.Anthropic(api_key=os.environ.pop("ANTHROPIC_API_KEY"), max_retries=0)

    def _request(self, system, tools, messages):
        return dict(model=self.model, system=system, tools=tools, messages=messages,
                    tool_choice={"type": "auto"}, thinking={"type": "adaptive", "display": "summarized"},
                    output_config={"effort": cfg.EFFORT})

    def count(self, system, tools, messages):
        return self.client.messages.count_tokens(**self._request(system, tools, messages)).input_tokens

    def send(self, system, tools, messages, timeout):
        r = self.client.messages.create(**self._request(system, tools, messages), max_tokens=cfg.MAX_TOKENS,
                                        cache_control={"type": "ephemeral"}, timeout=timeout)
        u = r.usage
        usage = {"input": u.input_tokens, "cache_write": u.cache_creation_input_tokens or 0,
                 "cache_read": u.cache_read_input_tokens or 0, "output": u.output_tokens}
        return Reply([b.model_dump(mode="json") for b in r.content], r.stop_reason, usage, raw=r.content)
