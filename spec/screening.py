"""
The 5 hard conditions and the screening rule for the v2 knobs on the medium sheet.

FROZEN by Jose 2026-12-18 (PLAN_PHASE4.md 4.5): every method uses exactly these in the benchmark.
A design is screened at the 5 hard conditions first and runs at the other 40 only if it passes.
Passing the screen is never a PASS: that needs check_spec on all 45 conditions.

These conditions show PM about 1.5 deg better than the true worst case on the probe finalists
(2.47% of the limit, over the 2% check), so screening asks for 2.5 deg more PM than the sheet.
"""
from sim import ngspice_sim as ns
from spec.check_spec import _OPS, load_spec

HARD_CONDITIONS = (("fs", -40.0, 1.71), ("fs", -40.0, 1.89), ("fs", 125.0, 1.71),
                   ("sf", -40.0, 1.71), ("sf", 125.0, 1.71))
EXTRA_MARGIN = {"pm_deg": 2.5}       # added to the sheet's limit while screening, never in check_spec
PREDICTION_MARGIN = {"cmrr_dB": 1.4}  # for surrogate predictions only, at any condition: the model reads
                                     # CMRR 1.44 dB too high near the limit (CV, PLAN_PHASE4.md 4.6)


def hard_indices():
    """Positions of the hard conditions in pvt_grid()."""
    grid = [(c["corner"], c["temp"], c["vdd"]) for c in ns.pvt_grid()]
    return [grid.index(h) for h in HARD_CONDITIONS]


def screening_limits(sheet="medium", predicted=False, hard=True):
    """The sheet's limits made stricter: by EXTRA_MARGIN at the hard conditions (hard=True), and by
    PREDICTION_MARGIN when the values are surrogate predictions (predicted=True)."""
    out = []
    for l in load_spec(sheet)["limits"]:
        extra = (EXTRA_MARGIN.get(l["key"], 0.0) if hard else 0.0) + (
            PREDICTION_MARGIN.get(l["key"], 0.0) if predicted else 0.0)
        out.append({**l, "limit": l["limit"] + (extra if l["op"].startswith(">") else -extra)})
    return out


def passes_screen(results, sheet="medium"):
    """True if the results cover the 5 hard conditions and meet every screening limit there."""
    by = {(r["cond"]["corner"], r["cond"]["temp"], r["cond"]["vdd"]): r for r in results}
    if any(h not in by for h in HARD_CONDITIONS):
        raise ValueError("screening needs results at all 5 hard conditions")
    rows = [by[h] for h in HARD_CONDITIONS]
    return all(r["status"] == "ok" for r in rows) and all(      # NaN compares False: fails
        _OPS[l["op"]](r[l["key"]], l["limit"]) for r in rows for l in screening_limits(sheet))
