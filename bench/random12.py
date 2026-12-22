"""
Random search on the 12 v2 knobs, a Phase 5 method (PLAN_PHASE4.md 7.9).

Designs are drawn like the training data (surrogate.dataset_v2.from_unit: log-uniform over the box, Rz = 0
for a third, else 0-15 kOhm), from numpy's default_rng(seed), WITHOUT the M5 headroom filter: that rule was
fitted on simulations, so plain random search does not get it. A design that can't be built is drawn again
at no cost. Every design goes through the agent's Session: the screen first, a full check only if the screen
passes, the same refusals, pre-check, caps, closing report, verdict and final test (PLAN_PHASE4.md 7.2, 7.3).

    python3 -m bench.random12 --sheet medium --seed 51
Out: results/phase5/random12/<sheet>_seed<N>_<time>/{summary.json, log.jsonl}
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from agent import config as cfg
from agent.suggest import KNOBS, Suggester
from agent.tools import Session, ToolError
from bench import phase5
from bench.record import finish, report_columns, result_text, write_summary
from surrogate import dataset_v2 as dv

METHOD = "random search (12 knobs)"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/phase5/random12")
MAX_ERRORS = 20                          # tool errors in a row before the run gives up


class LazySuggester:
    """The surrogate, loaded only when something asks for it: here only the program's final test for
    CANNOT MEET does. Saves a minute and about 3 GB on runs that never need it."""

    def __init__(self, sheet, seed, make=Suggester):
        self._args, self._make, self._real = (sheet,), make, None
        self._seed = seed

    def __getattr__(self, name):
        if self._real is None:
            self._real = self._make(*self._args, seed=self._seed)
        return getattr(self._real, name)


def draw(rng):
    """One buildable design and how many unbuildable ones were drawn before it."""
    redrawn = 0
    while True:
        d = dv.from_unit(rng.random(12))
        if dv.reject_reason(d) is None:
            return {k: float(d[k]) for k in KNOBS}, redrawn
        redrawn += 1


def search(session, rng, clock=time.time, deadline=None, log=lambda e: None):
    """Draw and simulate until a cap. Returns (why it stopped, designs redrawn because they can't be built)."""
    s, redrawn, errors = session, 0, 0
    deadline = clock() + cfg.MAX_TIME_S if deadline is None else deadline
    try:
        return _search(s, rng, clock, deadline, log, redrawn, errors)
    except (Exception, KeyboardInterrupt) as e:
        if not s.passes:
            raise
        why = "stopped by the user" if isinstance(e, KeyboardInterrupt) else f"error: {type(e).__name__}"
        log({"event": "crash", "detail": why})                 # a PASS found before it is never lost (7.3)
        return why, s.redrawn


def _search(s, rng, clock, deadline, log, redrawn, errors):
    while True:
        s.redrawn = redrawn
        if deadline - clock() < cfg.CLOSING_S:
            return "time cap", redrawn
        if s.sims_left() < len(s.hard):
            return "simulation cap", redrawn
        if s.screened and s.full_checks >= s.full_check_limit():
            return "no full checks left", redrawn          # no further design could become a PASS
        d, r = draw(rng)
        redrawn += r
        s.redrawn = redrawn
        try:
            out = s.simulate({**d, "conditions": list(s.every)})
            errors = 0
        except ToolError as e:
            out, errors = {"error": str(e)}, errors + 1
        log({"event": "tool", "tool": "simulate", "input": d, "result": out, "sims": s.sims})
        for p in s.passes:                                 # the same fields as the agent's PASS list
            if "usd" not in p:
                p.update(usd=0.0, minutes=round((cfg.MAX_TIME_S - (deadline - clock())) / 60, 2))
        if errors >= MAX_ERRORS:
            return f"error: {MAX_ERRORS} tool errors in a row", redrawn


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sheet", default="medium")
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args(argv)
    with phase5.lock(f"{a.sheet} seed {a.seed} {METHOD}", folder=os.path.dirname(OUT)):
        return _main(a)


def _main(a):
    run_stamp = phase5.stamp()                                   # the code the run starts with, before any simulation
    start = time.time()
    folder = os.path.join(OUT, f"{a.sheet}_seed{a.seed}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(folder)
    with open(os.path.join(folder, "log.jsonl"), "w") as f:
        def log(e):
            f.write(json.dumps({"t": round(time.time() - start, 1), **e}) + "\n")
            f.flush()
            if e["event"] == "tool":
                print(f"{time.time() - start:6.0f} s  {e['result'].get('error') or e['result'].get('verdict')}, {e['sims']} sims", flush=True)
        log({"event": "start", "method": METHOD, "sheet": a.sheet, "seed": a.seed, "continue": True})
        deadline = start + cfg.MAX_TIME_S
        session = Session(a.sheet, LazySuggester(a.sheet, a.seed), lambda: deadline - time.time(),
                          uses_surrogate=False, keep_going=True)
        why, redrawn = search(session, np.random.default_rng(a.seed), deadline=deadline, log=log)
        out = finish(session, why, log)
        wall = time.time() - start
        out.update(method=METHOD, sheet=a.sheet, seed=a.seed, paid=False, model=None, replies=0,
                   replies_without_reason=0, usd=0.0, calls=[], wall_s=wall, redrawn_unbuildable=redrawn)
        out["stamp"] = run_stamp
        write_summary(folder, {**out, "report_columns": "pending"})
        print(f"\n{out['verdict']} ({out['stopped_by']}): {out['sims']} sims, {out['designs']} designs, "
              f"{out['full_checks']} full checks, {wall / 60:.1f} min\n{folder}", flush=True)
        columns = report_columns(session, out["best_design"])
        columns["wall_s"] = round(time.time() - start - wall, 1)
        log({"event": "report_columns", **columns})
        write_summary(folder, {**out, "report_columns": columns})
        print(result_text(session, columns), flush=True)


if __name__ == "__main__":
    sys.exit(main())
