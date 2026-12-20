"""
What every Phase 5 method writes at the end of a run (moved out of agent/run.py, 2026-12-20): the verdict
and closing report (finish), the progress of a run that goes on after its first PASS, the two report
columns measured after the verdict, and summary.json. The agent, the scripted stand-in and the methods
in bench/ all use these, so their summaries have the same structure.
"""
import json
import math
import os
import time

from agent import config as cfg
from agent.suggest import GRID
from sim import ngspice_sim as ns
from spec.check_spec import cond_str


def finish(session, why, log=lambda e: None):
    """Closing report and the verdict. Only check_spec on real results can give PASS."""
    best = session.closing()
    rep = session.report(best) if best is not None else None
    s = session
    evidence, test = s.evidence(), None
    if rep and rep["verdict"] == "PASS":
        verdict = "PASS"
    elif why.startswith("error"):
        verdict = "ERROR"
    else:
        verdict = "NOT FOUND"
        if evidence["enough"]:
            t = time.time()
            test = s.final_test()
            test["wall_s"] = round(time.time() - t, 1)
            if test["result"] == "all failed":
                verdict = "CANNOT MEET"
    out = {"verdict": verdict, "stopped_by": why, "best_design": best, "cannot_meet_evidence": evidence, "final_test": test,
           "sims": s.sims, "sims_at_pass": s.sims_at_pass, "rounds": s.rounds, "full_checks": s.full_checks,
           "designs": len(s.designs)}
    if s.keep_going:
        out.update(goal="lowest worst-case power after the first PASS", **progress(s))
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


def margins_of(session, i):
    """Every spec of design i with its worst value and margin, tightest first."""
    w = session._worst(i)
    key = lambda k: -math.inf if w[k]["margin_pct"] is None else w[k]["margin_pct"]
    return {k: w[k] for k in sorted(w, key=key)}


def progress(session):
    """How a run that goes on after its first PASS used its budget."""
    s, marks = session, cfg.CHECKPOINTS.get(session.sheet, cfg.DEFAULT_CHECKPOINTS)
    best = lambda n: min((p["power_uW"] for p in s.passes if p["sims"] <= n), default=None)
    rows = []
    for p in s.passes:
        k, w = next(iter(margins_of(s, p["design_id"]).items()))
        rows.append({**p, "best_so_far": p["power_uW"] <= best(p["sims"]), "tightest": k, "tightest_margin_pct": w["margin_pct"]})
    full = [i for i in s.designs if s.designs[i]["full"]]
    return {"passes": rows, "first_pass": rows[0] if rows else None,
            "best_power_after_sims": {str(n): best(n) for n in marks},    # later marks repeat the final value
            "full_check_use": {"used": s.full_checks, "failed": sum(s.report(i)["verdict"] != "PASS" for i in full), "refused": dict(s.refused),
                               "pre_check_sims": s.precheck_sims}}


def result_text(session, columns):
    """The reported design, with its margins next to the two report columns."""
    if not columns["designs"] or not columns["designs"][0]["reported"]:
        return "no design to report"
    d = columns["designs"][0]
    L = [f"Design {d['design_id']}: {d['verdict']}. Margins at the worst condition, tightest first:"]
    for k, w in d["margins"].items():
        margin = "not measured" if w["margin_pct"] is None else f"{w['margin_pct']:+.1f}%"
        L.append(f"  {k:15s} {str(w['worst']):>8s}  limit {w['limit']:>6s}  {margin:>8s}  {cond_str(GRID[w['at']])}")
    for k, name in (("gain_freq_MHz", "gain x frequency, MHz"), ("settling_ns", "settling (10 mV), ns")):
        w = d[k]
        L.append(f"  {name:24s} " + (f"{w['worst']}  {cond_str(GRID[w['at']])}" if w["worst"] is not None else f"measured at {w['measured']}"))
    return "\n".join(L)


def worst_of(values, pick):
    """Worst case of {condition number: value}. Any missing condition leaves the worst unknown."""
    good = {c: v for c, v in values.items() if v is not None and math.isfinite(v)}
    out = {"worst": None, "at": None, "measured": f"{len(good)} of {len(values)}"}
    if values and len(good) == len(values):
        at = pick(good, key=good.get)
        out.update(worst=float(f"{good[at]:.4g}"), at=at)
    return out


def report_columns(session, best, settle=ns.measure_settling):
    """Two numbers for the Phase 5 table, measured after the verdict (PLAN_PHASE4.md 7.1): true gain x
    frequency and small-signal settling time, for the reported design and every design with a PASS
    (at most MAX_SETTLED, lowest power first). No method sees them and they can't change the verdict."""
    s = session
    power = lambda i: s.report(i)["specs"]["power_uW"]["worst"]["value"]
    passing = sorted((i for i in s.designs if s.designs[i]["results"] and s.report(i)["verdict"] == "PASS"), key=power)
    order = ([best] if best is not None else []) + [i for i in passing if i != best]
    out = {"pass_designs": len(passing), "report_sims": 0, "designs": []}
    for i in order[:cfg.MAX_SETTLED]:
        d = s.designs[i]
        row = {"design_id": i, "reported": i == best, "verdict": s.report(i)["verdict"], "knobs": d["sizes"],
               "margins": margins_of(s, i),
               "gain_freq_MHz": worst_of({c: d["results"].get(c, {}).get("gain_freq_MHz") for c in s.every}, min)}
        out["report_sims"] += len(s.every)                       # counted even if ngspice fails
        try:
            t = settle(d["sizes"], [GRID[c] for c in s.every])
        except Exception as e:                                   # a report column must never cost the run its result
            t, row["settling_error"] = [None] * len(s.every), type(e).__name__
        row["settling_ns"] = worst_of(dict(zip(s.every, t)), max)
        out["designs"].append(row)
    return out


def write_summary(folder, out):
    """Replace summary.json in one step: stopping the program leaves the old file or the new one, never half."""
    path = os.path.join(folder, "summary.json")
    with open(path + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(path + ".tmp", path)
