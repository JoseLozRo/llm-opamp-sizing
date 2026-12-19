"""
One agent run: Claude chooses designs with the four tools, the program enforces the limits and
writes the verdict.

Paid run, ONLY from a separate terminal that has the key (never from Claude Code):
  python3 -m agent.run --sheet medium --seed 1 --paid
  python3 -m agent.run --sheet easy --seed 1 --paid --model claude-haiku-5-5     (debugging)
Free rehearsal with a scripted stand-in for Claude and real simulations (no key, no package):
  python3 -m agent.run --sheet medium --seed 1 --fake
Out: results/phase4/agent/<sheet>_seed<N>_<paid|fake>_<time>/{summary.json, log.jsonl}
"""
import argparse
import json
import os
import sys
import time

from agent import config as cfg
from agent.llm import ClaudeLLM, CostCap, CostMeter, LLMError, ask, check_paid_allowed
from agent.suggest import BOX, GRID, KNOBS, Suggester
from agent.tools import Session, ToolError, schemas
from spec.check_spec import cond_str
from spec.screening import screening_limits

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/phase4/agent")
MAX_NUDGES = 2

SYSTEM = """You size a two-stage Miller op-amp in the SKY130 process so that it meets a spec sheet at every condition. You work only through the tools. The program keeps the budget and decides the verdict.

Circuit: NMOS input pair M1/M2, PMOS mirror M3/M4, NMOS tail M5, PMOS second stage M6, NMOS sink M7, bias MB. Load 2 pF.
Knobs:
- gmid_in, L_in: gm/ID and length of M1/M2. gmid_mir, L_mir: M3/M4. gmid_tail, L_tail: M5, MB and M7. gmid_6, L_6: M6.
- Itail: tail current. ratio: second-stage current / Itail. Cc: Miller capacitor. Rz: resistor in series with Cc, 0 = none.
Useful relations: GBW ~ gm1/(2 pi Cc), slew ~ Itail/Cc (also limited by M7 into the load), power ~ VDD Itail (2 + ratio), phase margin improves with gm6, gain and CMRR/PSRR improve with longer L and higher gm/ID. High gmid_in lowers VGS1 and can push M5 out of saturation, which hurts CMRR.

How to work:
- A good round: ask surrogate_suggest for a few candidates, simulate them, then use the real results to choose the next step: another round, narrower bounds, or your own change to a design.
- A design runs first at the screening conditions. List all conditions (a full check) only when it passes the screen. Full checks are limited.
- Predictions are optimistic for CMRR, PSRR and PM near the limits. Trust simulations.
- You may send several simulate calls in one reply.
- Before each group of tool calls write one short sentence with your reason.
- The run ends by itself when a design passes every condition. If you think the sheet can't be met, keep testing until about half the budget is used, then say so without calling a tool."""


def first_message(session):
    s = session
    other = [c for c in s.every if c not in s.hard]
    L = [f"Spec sheet '{s.spec['name']}'. Every limit must hold at every condition:",
         "  " + ", ".join(f"{l['key']} {l['text']}" for l in s.spec["limits"]),
         "Condition numbers: " + ", ".join(f"{i}={cond_str(GRID[i])}" for i in s.every)]
    if s.screened:
        extra = [f"{l['key']} {l['op']}{l['limit']:g}" for l, m in zip(screening_limits(s.sheet), s.spec["limits"])
                 if l["limit"] != m["limit"]]
        L += [f"Screening conditions: {', '.join(map(str, s.hard))}. The screen uses the sheet's limits, except {', '.join(extra)}.",
              f"Full check = also {len(other)} other conditions."]
    L += [f"Budget: {json.dumps(s.left())}, and ${cfg.MAX_COST_USD:.2f} for your own tokens. "
          f"{s.reserve} more simulations are kept for the closing report."]
    return "\n".join(L)


def run(llm, session, meter, clock=time.time, log=lambda e: None, deadline=None):
    """The loop. Returns (why it stopped, number of replies, tool calls without a reason)."""
    tools, messages = schemas(), [{"role": "user", "content": first_message(session)}]
    nudges = replies = no_reason = 0
    while True:
        left = deadline - clock() if deadline else cfg.MAX_TIME_S
        if left < cfg.CLOSING_S:
            return "time cap", replies, no_reason
        if session.sims_left() < len(session.hard):
            return "simulation cap", replies, no_reason
        t = clock()
        try:
            r = ask(llm, meter, SYSTEM, tools, messages, timeout=max(10.0, left - cfg.CLOSING_S))
        except CostCap as e:
            log({"event": "cost cap", "detail": str(e)})
            return "cost cap", replies, no_reason
        except LLMError as e:
            log({"event": "error", "detail": str(e)})
            return f"error: {e}", replies, no_reason
        replies += 1
        calls = [b for b in r.content if b["type"] == "tool_use"]
        said = " ".join(b.get("text") or b.get("thinking") or "" for b in r.content if b["type"] in ("text", "thinking")).strip()
        if calls and not said:
            no_reason += 1
        log({"event": "reply", "n": replies, "stop_reason": r.stop_reason, "reason": said or "no reason given",
             "usage": r.usage, "spent_usd": round(meter.spent, 5), "llm_s": round(clock() - t, 2)})
        if r.stop_reason == "refusal":
            return "error: the model declined the request", replies, no_reason
        messages.append({"role": "assistant", "content": r.raw if r.raw is not None else r.content})
        if not calls:
            if r.stop_reason != "max_tokens":
                nudges += 1
                if nudges > MAX_NUDGES:
                    return "the agent stopped", replies, no_reason
            messages.append({"role": "user", "content": "Your reply was cut off. Be brief and call a tool."
                             if r.stop_reason == "max_tokens" else
                             f"No design has passed yet. Left: {json.dumps(session.left())}. Continue with the tools if any useful "
                             f"test remains; otherwise reply again without a tool call to end the run."})
            continue
        blocks = []
        for b in calls:
            t = clock()
            try:
                if r.stop_reason == "max_tokens":
                    raise ToolError("the reply was cut off, so no tool was run; send the calls again, briefly")
                if deadline and deadline - clock() < cfg.CLOSING_S:
                    raise ToolError("time is up")
                out, bad = session.call(b["name"], b["input"]), False
            except ToolError as e:
                out, bad = {"error": str(e)}, True
            log({"event": "tool", "tool": b["name"], "input": b["input"], "result": out, "s": round(clock() - t, 2),
                 "sims": session.sims})
            blocks.append({"type": "tool_result", "tool_use_id": b["id"], "is_error": bad,
                           "content": json.dumps(out, separators=(",", ":"))})
            if session.passed is not None:
                return "pass", replies, no_reason
        if r.stop_reason != "max_tokens":
            nudges = 0
        messages.append({"role": "user", "content": blocks})


def finish(session, why, log=lambda e: None):
    """Closing report and the verdict. Only check_spec on real results can give PASS."""
    best = session.closing()
    rep = session.report(best) if best is not None else None
    b, s = session.budget, session
    half = s.sims >= b["sims"] / 2 or s.rounds >= b["rounds"] / 2
    optimistic = None
    if rep and rep["verdict"] == "PASS":
        verdict = "PASS"
    elif why.startswith("error"):
        verdict = "ERROR"
    else:
        verdict = "NOT FOUND"
        if half:
            s.suggester.update(s._new)
            s._new = []
            optimistic = s.suggester.optimistic_best([s.designs[i]["sizes"] for i in s.ranked()[:3]])
            if optimistic <= 0:
                verdict = "CANNOT MEET"
    out = {"verdict": verdict, "stopped_by": why, "best_design": best, "optimistic_score": optimistic,
           "sims": s.sims, "sims_at_pass": s.sims_at_pass, "rounds": s.rounds, "full_checks": s.full_checks,
           "designs": len(s.designs)}
    if rep:
        out.update(knobs=s.designs[best]["sizes"], conditions=rep["n_simulated"], specs=s._worst(best))
        fails = {k: v for k, v in out["specs"].items() if v["margin_pct"] is None or rep["specs"][k]["n_fail"]}
        if fails:
            k = min(fails, key=lambda k: -1e9 if fails[k]["margin_pct"] is None else fails[k]["margin_pct"])
            out["blocking"] = {"spec": k, "condition": cond_str(GRID[fails[k]["at"]]), "failing_specs": sorted(fails)}
    if verdict in ("CANNOT MEET", "NOT FOUND"):
        out["meaning"] = "not with this topology, these ranges and this budget; not a proof"
    log({"event": "end", **out})
    return out


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sheet", default="medium")
    p.add_argument("--seed", type=int, default=1)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--paid", action="store_true", help="real Claude, costs money")
    g.add_argument("--fake", action="store_true", help="scripted stand-in, free")
    p.add_argument("--model", choices=sorted(cfg.PRICES), default=cfg.MODEL,
                   help="default %(default)s; with --fake it only sets the prices of the estimate")
    return p.parse_args(argv)


def main():
    a = parse()
    if a.paid:
        check_paid_allowed()
        llm = ClaudeLLM(a.model)
    else:
        from agent.fake import ScriptedLLM
        llm = ScriptedLLM()
    start = time.time()
    folder = os.path.join(OUT, f"{a.sheet}_seed{a.seed}_{'paid' if a.paid else 'fake'}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(folder)
    with open(os.path.join(folder, "log.jsonl"), "w") as f:
        def log(e):
            f.write(json.dumps({"t": round(time.time() - start, 1), **e}) + "\n")
            f.flush()
            if e["event"] == "tool":
                print(f"{time.time() - start:6.0f} s  {e['tool']}: "
                      f"{e['result'].get('error') or e['result'].get('verdict') or 'ok'}, {e['sims']} sims", flush=True)
            elif e["event"] == "reply":
                print(f"{time.time() - start:6.0f} s  reply {e['n']}, ${e['spent_usd']:.4f}: {e['reason'][:150]}", flush=True)
        log({"event": "start", "sheet": a.sheet, "seed": a.seed, "paid": a.paid, "model": a.model if a.paid else "scripted"})
        meter = CostMeter(a.model)
        deadline = start + cfg.MAX_TIME_S
        session = Session(a.sheet, Suggester(a.sheet, seed=a.seed), lambda: deadline - time.time())
        why, replies, no_reason = run(llm, session, meter, log=log, deadline=deadline)
        out = finish(session, why, log)
    out.update(sheet=a.sheet, seed=a.seed, paid=a.paid, model=a.model if a.paid else "scripted", replies=replies,
               replies_without_reason=no_reason, usd=meter.spent if a.paid else 0.0, calls=meter.calls, wall_s=time.time() - start)
    if not a.paid:
        out["note"] = "scripted stand-in: token counts are estimates from text length, nothing was paid"
        out["estimated_usd_of_these_tokens"] = meter.spent
        out["estimated_at_prices_of"] = a.model
    with open(os.path.join(folder, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n{out['verdict']} ({out['stopped_by']}): {out['sims']} sims, {out['rounds']} rounds, {out['full_checks']} full checks, "
          f"{replies} replies, ${out['usd']:.4f}, {out['wall_s'] / 60:.1f} min\n{folder}")


if __name__ == "__main__":
    sys.exit(main())
