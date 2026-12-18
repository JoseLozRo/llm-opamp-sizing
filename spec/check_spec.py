"""
Spec checker: judge one design's simulation results against a spec sheet.

    report = check_spec(results, "medium")     # results = list of dicts from sim.simulate
    print(format_report(report))

Verdicts
  PASS        every spec passes at every condition the sheet requires
  FAIL        any spec fails anywhere; NaN values and bad_op / fail results count as failures
  INCOMPLETE  nothing failed, but some required conditions were not simulated

This is the only place allowed to say PASS: the agent must call it on a full-PVT
simulation before it may claim a design meets the sheet.

Margins: value - limit for ">" specs, limit - value for "<" specs; positive = pass.
Relative margin = margin / |limit|, so different specs can be compared on one scale.
"""
import math
import os
import re

import yaml

from sim import ngspice_sim as ns

_HERE = os.path.dirname(os.path.abspath(__file__))

# result key -> the simulator analysis that produces it ("ac" always runs)
MEASURED = {
    "gain_dB": "ac", "gbw_MHz": "ac", "pm_deg": "ac", "power_uW": "ac",
    "cmrr_dB": "cmrr", "psrr_dB": "psrr",
    "slew_V_per_us": "slew", "swing_V": "swing",
    "noise_1k_nV": "noise", "noise_1M_nV": "noise",
}
# sheet keys that are testbench settings, not measurements: must equal the simulator's value
SETTINGS = {"load_pF": ns.LOAD_PF}

_OPS = {">": lambda v, l: v > l, ">=": lambda v, l: v >= l,
        "<": lambda v, l: v < l, "<=": lambda v, l: v <= l}
_LIMIT_RE = re.compile(r"^\s*(>=|<=|>|<)\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*$")


# ----------------------------------------------------------------------------- loading
def parse_limit(text):
    """'>65' -> ('>', 65.0). Raises ValueError on anything else."""
    m = _LIMIT_RE.match(str(text))
    if not m:
        raise ValueError(f"cannot read limit {text!r}: use >x, >=x, <x or <=x")
    return m.group(1), float(m.group(2))


def load_spec(spec):
    """Spec sheet from a name ('easy', 'medium'), a YAML path, or an already-loaded dict.
    Returns a normalized dict; raises ValueError on anything the checker can't judge."""
    if isinstance(spec, dict) and "limits" in spec:
        return spec                                       # already normalized
    if isinstance(spec, str):
        path = spec if os.path.exists(spec) else os.path.join(_HERE, f"specs_{spec}.yaml")
        if not os.path.exists(path):
            raise ValueError(f"no spec sheet {spec!r} (looked for {path})")
        with open(path) as f:
            raw = yaml.safe_load(f)
    else:
        raw = dict(spec)

    limits = []
    for group in ("specs", "constraints"):
        for key, val in (raw.get(group) or {}).items():
            if key in SETTINGS:
                if not math.isclose(float(val), SETTINGS[key]):
                    raise ValueError(f"sheet sets {key} = {val}, but the testbench uses "
                                     f"{SETTINGS[key]}: results would not match the sheet")
                continue
            if key not in MEASURED:
                raise ValueError(f"sheet asks for {key!r}, which the simulator does not "
                                 f"measure; known: {sorted(MEASURED)}")
            op, lim = parse_limit(val)
            limits.append({"key": key, "op": op, "limit": lim, "text": f"{op}{lim:g}"})
    if not limits:
        raise ValueError("sheet has no specs or constraints to check")

    c = raw.get("conditions") or {}
    try:
        conds = ns.pvt_grid(corners=c["corners"], temps=c["temp_C"], vdds=c["vdd"])
    except KeyError as e:
        raise ValueError(f"sheet conditions need corners, temp_C and vdd; missing {e}")
    bad = set(c["corners"]) - set(ns.CORNERS)
    if bad:
        raise ValueError(f"unknown corners {bad}; the simulator has {ns.CORNERS}")

    goal = raw.get("goal")
    if goal:
        m = re.match(r"^(minimize|maximize)\s+(\w+)$", goal.strip())
        if not m or m.group(2) not in MEASURED:
            raise ValueError(f"cannot read goal {goal!r}: use 'minimize <measurement>'")
        goal = {"direction": m.group(1), "key": m.group(2)}

    return {"name": raw.get("name", "unnamed"), "limits": limits, "conditions": conds,
            "goal": goal, "require_saturation": bool(raw.get("require_saturation", False)),
            "knobs": raw.get("knobs")}


def conditions_for(spec):
    """Every condition the sheet requires, as simulator condition dicts."""
    return list(load_spec(spec)["conditions"])


def analyses_for(spec):
    """The simulator analyses needed to measure everything the sheet checks."""
    need = {MEASURED[l["key"]] for l in load_spec(spec)["limits"]} | {"ac"}
    return tuple(a for a in ns.ANALYSES if a in need)


# ----------------------------------------------------------------------------- checking
def _ckey(c):
    return (c["corner"], round(float(c["temp"]), 6), round(float(c["vdd"]), 6))


def cond_str(c):
    return f"{c['corner']} {float(c['temp']):g}C {float(c['vdd']):g}V"


def _num(x):
    """float or None (for NaN / missing), so the report is JSON-friendly."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _rank(row):
    """Sort key: rows with no number count as worse than any real margin."""
    return -math.inf if row["rel_margin"] is None else row["rel_margin"]


def check_spec(results, spec):
    """Judge one design's results (list of dicts from sim.simulate) against a spec sheet.

    Returns a JSON-friendly report dict (see format_report for a readable version).
    Raises ValueError if the results hold more than one design or one condition twice.
    """
    sp = load_spec(spec)
    results = list(results)

    designs = {tuple(sorted(r["sizes"].items())) for r in results}
    if len(designs) > 1:
        raise ValueError(f"results hold {len(designs)} different designs; check one at a time")

    required = {_ckey(c): c for c in sp["conditions"]}
    by_cond, warnings = {}, []
    extra = []
    for r in results:
        k = _ckey(r["cond"])
        if k in by_cond:
            raise ValueError(f"condition {cond_str(r['cond'])} appears twice in the results")
        if k not in required:
            extra.append(r)
            continue
        by_cond[k] = r
    if extra:
        warnings.append(f"{len(extra)} result(s) at conditions not in the sheet were not counted: "
                        + ", ".join(cond_str(r["cond"]) for r in extra[:5])
                        + (" ..." if len(extra) > 5 else ""))
    missing = [c for k, c in required.items() if k not in by_cond]

    # one row per (spec, simulated condition)
    specs = {}
    for lim in sp["limits"]:
        rows = []
        for k, r in by_cond.items():
            val = _num(r.get(lim["key"]))
            row = {"cond": r["cond"], "value": val, "margin": None, "rel_margin": None,
                   "passed": False, "note": ""}
            if r.get("status") in ("bad_op", "fail"):
                row["note"] = f"{r['status']}: {r.get('reason', '')}"
            elif val is None:
                row["note"] = f"no measurement: {r.get('reason') or 'value is NaN'}"
            else:
                m = val - lim["limit"] if lim["op"].startswith(">") else lim["limit"] - val
                row["margin"] = m
                row["rel_margin"] = m / abs(lim["limit"]) if lim["limit"] else m
                row["passed"] = _OPS[lim["op"]](val, lim["limit"])
            rows.append(row)
        specs[lim["key"]] = _summarize(lim["text"], rows)

    # saturation: a failure only when the sheet asks for it, otherwise a warning
    unsat = [(r["cond"], r.get("warnings", "")) for r in by_cond.values()
             if r.get("status") == "ok" and r.get("sat_ok") is False]
    if sp["require_saturation"]:
        rows = []
        for r in by_cond.values():
            ok = r.get("status") == "ok" and r.get("sat_ok") is True
            note = "" if ok else (r.get("warnings") or f"{r.get('status')}: {r.get('reason', '')}")
            rows.append({"cond": r["cond"], "value": None, "margin": None,
                         "rel_margin": 0.0 if ok else None, "passed": ok, "note": note})
        specs["saturation"] = _summarize("all saturated", rows)
    elif unsat:
        warnings.append(f"transistors out of saturation at {len(unsat)} of {len(by_cond)} "
                        f"conditions (not a failure: require_saturation is off): "
                        + "; ".join(f"{cond_str(c)} {w.replace('not saturated: ', '')}"
                                    for c, w in unsat[:5])
                        + (" ..." if len(unsat) > 5 else ""))

    any_fail = any(s["n_fail"] for s in specs.values())
    verdict = "FAIL" if any_fail else ("INCOMPLETE" if missing else "PASS")

    worst = min(specs, key=lambda k: _rank(specs[k]["worst"]) if specs[k]["worst"] else math.inf,
                default=None) if by_cond else None

    objective = None
    if sp["goal"]:
        vals = [(_num(r.get(sp["goal"]["key"])), r["cond"]) for r in by_cond.values()]
        vals = [(v, c) for v, c in vals if v is not None]
        if vals:   # worst case: highest value when minimizing, lowest when maximizing
            pick = max if sp["goal"]["direction"] == "minimize" else min
            v, c = pick(vals, key=lambda t: t[0])
            objective = {"goal": f"{sp['goal']['direction']} {sp['goal']['key']}",
                         "worst_case": v, "at": c}

    sizes = results[0]["sizes"] if results else None
    return {"sheet": sp["name"], "verdict": verdict, "sizes": sizes,
            "n_required": len(required), "n_simulated": len(by_cond), "missing": missing,
            "specs": specs, "worst_spec": worst, "objective": objective, "warnings": warnings}


def _summarize(limit_text, rows):
    fails = [r for r in rows if not r["passed"]]
    worst = min(rows, key=_rank) if rows else None
    return {"limit": limit_text, "n_pass": len(rows) - len(fails), "n_fail": len(fails),
            "passed": bool(rows) and not fails, "worst": worst,
            "failing": sorted(fails, key=_rank), "rows": rows}


# ----------------------------------------------------------------------------- output
def _fmt(x, nd=2):
    return "  n/a" if x is None else f"{x:.{nd}f}"


def format_report(rep, max_failing=4):
    """Readable text version of a check_spec report, for logs and for the agent."""
    out = [f"sheet {rep['sheet']}: {rep['verdict']}   "
           f"({rep['n_simulated']}/{rep['n_required']} required conditions simulated)"]
    if rep["sizes"]:
        out.append("design: " + ", ".join(f"{k}={v:g}" for k, v in rep["sizes"].items()))
    out.append(f"{'spec':15s} {'limit':>8s} {'worst':>9s} {'margin':>8s} {'rel':>7s}  "
               f"{'pass':>6s}  worst at")
    for key, s in rep["specs"].items():
        w = s["worst"] or {}
        rel = "" if w.get("rel_margin") is None else f"{100 * w['rel_margin']:+.1f}%"
        at = cond_str(w["cond"]) if w else ""
        flag = "" if s["passed"] else "  <-- FAIL"
        out.append(f"{key:15s} {s['limit']:>8s} {_fmt(w.get('value')):>9s} "
                   f"{_fmt(w.get('margin')):>8s} {rel:>7s}  "
                   f"{s['n_pass']:>2d}/{s['n_pass'] + s['n_fail']:<3d}  {at}{flag}")
    for key, s in rep["specs"].items():
        if s["failing"]:
            items = [f"{cond_str(r['cond'])} = {_fmt(r['value'])}" + (f" ({r['note']})" if r["note"] else "")
                     for r in s["failing"][:max_failing]]
            more = len(s["failing"]) - max_failing
            out.append(f"  {key} fails at: " + "; ".join(items) + (f"; +{more} more" if more > 0 else ""))
    if rep["missing"]:
        out.append(f"not simulated ({len(rep['missing'])}): "
                   + ", ".join(cond_str(c) for c in rep["missing"][:6])
                   + (" ..." if len(rep["missing"]) > 6 else ""))
    if rep["worst_spec"]:
        out.append(f"tightest spec: {rep['worst_spec']}")
    if rep["objective"]:
        o = rep["objective"]
        out.append(f"objective ({o['goal']}): worst case {o['worst_case']:.2f} at {cond_str(o['at'])}")
    for w in rep["warnings"]:
        out.append(f"warning: {w}")
    return "\n".join(out)
