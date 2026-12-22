"""
Textbook gm/ID recipe, a Phase 5 baseline (PLAN_PHASE4.md 7.6, FROZEN 2026-12-20 before any simulation of it).
"Textbook gm/ID recipe, written by Claude Code from textbook rules, approved by Jose before any simulation."

It uses formulas and the gm/ID lookup table only, never the surrogate, and has no randomness: one run per sheet.
Every design goes through the agent's Session (screen, caps, refusals, pre-check, closing report, verdict, final
test), so its summary.json has the same structure as the other methods'.

    python3 -m bench.handgmid --sheet medium --seed 51
Out: results/phase5/handgmid/<sheet>_seed<N>_<time>/{summary.json, log.jsonl}

Where the frozen text left a detail open, Jose decided it before any simulation (PLAN_PHASE4.md 7.6, clarifications);
those places are marked CLARIFICATION.
"""
import argparse
import json
import math
import os
import sys
import time

from agent import config as cfg
from agent.suggest import BOX, KNOBS, tidy
from agent.tools import Session, ToolError
from bench.random12 import LazySuggester
from bench import phase5
from bench.record import finish, report_columns, result_text, write_summary
from sim import gmid
from spec.check_spec import load_spec
from spec.screening import screening_limits

METHOD = "textbook gm/ID recipe, written by Claude Code from textbook rules, approved by Jose before any simulation"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/phase5/handgmid")
CL_PF = 2.0                                  # the testbench load of every sheet (a test checks the yaml files)
STEPS = (0.08, 0.04, 0.02)                   # after the first PASS
FIXED = {"gmid_in": 18.0, "gmid_mir": 14.0, "gmid_6": 14.0, "L_in": 0.5, "L_mir": 0.5, "L_6": 0.5,
         "gmid_tail": 15.0, "L_tail": 1.0}


# ----------------------------------------------------------------------------- first design (7.6 steps 1-9)
def factors(sheet):
    """(GBW factor, slew factor): 1.33 and 1.2 over PVT, 1.1 and 1.1 on a sheet with one condition."""
    one = len(load_spec(sheet)["conditions"]) == 1
    return (1.1, 1.1) if one else (1.33, 1.2)


def limit(sheet, key):
    return next((l["limit"] for l in load_spec(sheet)["limits"] if l["key"] == key), None)


def rz_for(d):
    """Step 8: Rz = 1/gm6, gm6 = gmid_6 x ratio x Itail (uS), in kOhm, inside the box."""
    gm6 = d["gmid_6"] * d["ratio"] * d["Itail"]
    return min(max(1000.0 / gm6, BOX["Rz"][0]), BOX["Rz"][1])


def clip(d):
    """Every knob inside the box. Rz recalculated."""
    d = {k: min(max(d[k], BOX[k][0]), BOX[k][1]) for k in KNOBS if k != "Rz"}
    d["Rz"] = rz_for(d)
    return d


def too_wide(d):
    """None if every transistor fits the models, else the name of the first one that is too wide.
    A transistor too narrow, or a gm/ID the table can't reach, is not "too wide": it raises (no rule fixes it)."""
    try:
        gmid.device_sizes_v2(d)
        return None
    except gmid.SizeError as e:
        msg = str(e)
        lo, hi = gmid.W_LIMITS["n"]               # the message rounds W to 3 digits: 100.2 um reads "100"
        if " needs W = " in msg and float(msg.split("needs W = ")[1].split()[0]) > (lo + hi) / 2:
            return msg.split()[0]
        raise


def fit(d):
    """Step 9: M6 too wide -> gmid_6 and gmid_mir -1 (down to 6); M7 too wide -> gmid_tail -1 (down to 8);
    still too wide -> ratio in 10% steps (down to 1.5), then Itail in 10% steps (down to 5)."""
    d = clip(d)
    while (name := too_wide(d)) is not None:
        if name == "m6" and d["gmid_6"] > 6.0:
            d.update(gmid_6=max(d["gmid_6"] - 1, 6.0), gmid_mir=max(d["gmid_mir"] - 1, 6.0))
        elif name == "m7" and d["gmid_tail"] > 8.0:
            d["gmid_tail"] = max(d["gmid_tail"] - 1, 8.0)
        elif d["ratio"] > BOX["ratio"][0]:
            d["ratio"] = max(d["ratio"] * 0.9, BOX["ratio"][0])
        elif d["Itail"] > BOX["Itail"][0]:
            d["Itail"] = max(d["Itail"] * 0.9, BOX["Itail"][0])
        else:
            raise gmid.SizeError(f"{name} is too wide even at the smallest ratio and Itail")
        d = clip(d)
    return d


def output_slew(itail, ratio, need):
    """Step 6, second half: ratio x Itail >= the M7 current the output slew needs; raise ratio up to 8, then Itail.
    With Cc = 0.22 CL and ratio = 6.43 it always holds (6.43 x 1.2 x 0.44 > 1.2 x 2.44): kept for the record."""
    if ratio * itail < need:
        ratio = min(need / itail, BOX["ratio"][1])
        itail = max(itail, need / ratio)
    return itail, ratio


def first_design(sheet):
    """Steps 1-9 of the frozen recipe. Returns (design, notes) with the hand numbers behind it."""
    kg, ks = factors(sheet)
    cc = 0.22 * CL_PF                                                   # 1
    gbw, slew = limit(sheet, "gbw_MHz") or 0.0, limit(sheet, "slew_V_per_us") or 0.0
    gm1 = 2 * math.pi * gbw * cc * kg                                   # 2, uS (MHz x pF)
    d = dict(FIXED)                                                     # 3, 5, 7
    itail = max(2 * gm1 / d["gmid_in"], ks * slew * cc)                 # 4, uA
    ratio = 10 * d["gmid_in"] / (2 * d["gmid_6"])                       # 6: gm6 = 10 gm1
    need7 = ks * slew * (CL_PF + cc)                                    # 6: output-stage slew, uA in M7
    itail, ratio = output_slew(itail, ratio, need7)
    d.update(Itail=itail, ratio=ratio, Cc=cc)
    d["Rz"] = rz_for(d)                                                 # 8
    notes = {"gm1_uS": gm1, "Itail_hand_uA": itail, "ratio_hand": ratio, "M7_current_uA": ratio * itail,
             "M7_needed_for_slew_uA": need7, "power_hand_uW": itail * (2 + ratio) * 1.89}
    return fit(d), notes                                                # 9


# ----------------------------------------------------------------------------- after a failed simulation
def misses(session, i):
    """How far each spec misses, as a fraction of its limit, over the design's simulated conditions.
    CLARIFICATION: at the screening conditions the screening limits apply (PM 62.5), elsewhere the sheet's;
    a value that could not be measured counts as the largest miss."""
    s, out = session, {}
    sheet_l = {l["key"]: l for l in load_spec(s.sheet)["limits"]}
    screen_l = {l["key"]: l for l in screening_limits(s.sheet)}
    for c, r in s.designs[i]["results"].items():
        lims = screen_l if s.screened and c in s.hard else sheet_l
        for k, l in lims.items():
            v = r.get(k)
            if v is None or not math.isfinite(v):
                m = math.inf
            else:
                m = (l["limit"] - v) / abs(l["limit"]) if l["op"].startswith(">") else (v - l["limit"]) / abs(l["limit"])
            if m > 0:
                out[k] = max(out.get(k, 0.0), m)
    return out


def broken(session, i):
    """A broken bias point (bad_op) anywhere, or M5 not saturated at a condition that otherwise ran.
    CLARIFICATION: a 'fail' (a measurement the simulator could not make) is not a broken bias point; its
    unmeasured specs count as the largest miss instead."""
    res = session.designs[i]["results"].values()
    return any(r["status"] == "bad_op" for r in res) or any(
        r["status"] == "ok" and "not saturated:" in r["warnings"] and
        "m5" in [x.strip() for x in r["warnings"].split("not saturated:")[1].split(";")[0].split(",")] for r in res)


def change(d, problem):
    """The table of 7.6: one change for one problem. Clipped to the box; Rz recalculated."""
    d = dict(d)
    times = lambda keys, f: d.update({k: d[k] * f for k in keys})
    plus = lambda keys, x: d.update({k: d[k] + x for k in keys})
    if problem == "broken":
        plus(("gmid_in", "gmid_tail"), 2.0)
    elif problem == "gain_dB":
        times(("L_in", "L_mir", "L_6"), 1.25)
    elif problem in ("gbw_MHz", "slew_V_per_us"):
        times(("Itail",), 1.15)
    elif problem == "pm_deg":
        if d["ratio"] >= BOX["ratio"][1]:
            times(("Cc", "Itail"), 1.2)
        else:
            times(("ratio",), 1.2)
    elif problem == "swing_V":
        plus(("gmid_tail", "gmid_6", "gmid_mir"), 1.5)
    elif problem == "cmrr_dB":
        times(("L_tail", "L_mir"), 1.25)
    elif problem == "psrr_dB":
        times(("L_mir", "L_6", "L_tail"), 1.25)
    elif problem == "power_uW":
        times(("Itail",), 0.9)
    else:
        raise ValueError(f"no rule for {problem}")
    return clip(d)


def next_design(session, i, tried):
    """After design i failed: the change for its worst problem, then step 9 to make it buildable (clarification B,
    PLAN_PHASE4.md 7.6). The next problem is taken if the change can't move any knob (impossible), if step 9 can't
    make it buildable, or if the result repeats an earlier design. None if nothing is left."""
    d = session.designs[i]["sizes"]
    miss = misses(session, i)
    order = (["broken"] if broken(session, i) else []) + sorted(miss, key=lambda k: -miss[k])
    for problem in order:
        new = change(d, problem)
        if tidy(new) == tidy(d):
            continue                                                    # impossible: no knob can move
        try:
            new = fit(new)                                              # step 9
        except gmid.SizeError:
            continue                                                    # can't be built even after step 9
        if tidy(new) == tidy(d) or tuple(tidy(new).values()) in tried:
            continue                                                    # repeats an earlier design
        return new, problem
    return None, None


# ----------------------------------------------------------------------------- the run
class Stop(Exception):
    pass


def recipe(session, clock=time.time, deadline=None, log=lambda e: None):
    """The whole recipe. Returns why it stopped."""
    s = session
    deadline = clock() + cfg.MAX_TIME_S if deadline is None else deadline

    def sim(d, full):
        if deadline - clock() < cfg.CLOSING_S:
            raise Stop("time cap")
        if s.sims_left() < len(s.hard):
            raise Stop("simulation cap")
        try:
            out = s.simulate({**d, "conditions": list(s.every) if full else []})
        except ToolError as e:
            out = {"error": str(e)}
        log({"event": "tool", "tool": "simulate", "input": d, "result": out, "sims": s.sims})
        for p in s.passes:
            if "usd" not in p:
                p.update(usd=0.0, minutes=round((cfg.MAX_TIME_S - (deadline - clock())) / 60, 2))
        if "error" in out:
            raise Stop(f"error: {out['error']}")
        return out

    try:
        d, notes = first_design(s.sheet)
        log({"event": "first_design", "design": d, **notes})
        tried = set()
        while not s.passes:                                             # until the first PASS
            tried.add(tuple(tidy(d).values()))
            out = sim(d, full=True)
            if s.passes:
                break
            if s.screened and out["passes_screen"] and "no full checks left" in out.get("note", ""):
                return "no full checks left"
            d, problem = next_design(s, out["design_id"], tried)
            log({"event": "change", "problem": problem})
            if d is None:
                return "the recipe ran out of changes"
        out_of_checks = lambda: s.screened and s.full_checks >= s.full_check_limit()
        for step in STEPS:                                              # after the first PASS
            if out_of_checks():
                return "no full checks left"                            # no further design could become a PASS
            best = s.best_pass()
            base, passed = s.designs[best["design_id"]]["sizes"], []
            for knob in ("Itail", "ratio"):
                x = dict(base)
                while True:
                    y = clip({**x, knob: x[knob] * (1 - step)})
                    if tidy(y) == tidy(x):
                        break                                           # at the bottom of its range
                    out = sim(y, full=False)
                    if not out["passes_screen"]:
                        break
                    passed.append((out["specs"]["power_uW"]["worst"], out["design_id"], y))
                    x = y
                base = x                                                # back one step = the last that passed
            for _, i, y in sorted(passed, key=lambda t: t[0]):          # cheapest first
                if s.designs[i]["full"] or not s.screened:
                    continue                                            # on easy the screen is the whole check
                if out_of_checks():
                    return "no full checks left"
                out = sim(y, full=True)
                if s.best_pass()["design_id"] == out["design_id"]:
                    break                                               # a new best PASS; next step size
        return "the recipe ended"
    except Stop as e:
        return str(e)
    except (Exception, KeyboardInterrupt) as e:
        if not s.passes:
            raise
        why = "stopped by the user" if isinstance(e, KeyboardInterrupt) else f"error: {type(e).__name__}"
        log({"event": "crash", "detail": why})                 # a PASS found before it is never lost (7.3)
        return why


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sheet", default="medium")
    p.add_argument("--seed", type=int, default=0, help="the recipe has no randomness: only the final test's surrogate uses it")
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
        why = recipe(session, deadline=deadline, log=log)
        out = finish(session, why, log)
        wall = time.time() - start
        out.update(method=METHOD, sheet=a.sheet, seed=a.seed, paid=False, model=None, replies=0,
                   replies_without_reason=0, usd=0.0, calls=[], wall_s=wall)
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
