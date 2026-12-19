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
EXTRA_MARGIN = {"pm_deg": 2.5}       # for the condition set: simulated screening at the 5 hard conditions
                                     # and predicted worst cases
PREDICTED_WORST_MARGIN = {"cmrr_dB": 4.2, "psrr_dB": 4.3}   # for the model's bias: predicted worst cases
                                     # only, never simulated results (PLAN_PHASE4.md 4.6)
# check_spec and any judging of 45 simulated conditions never get a margin.


def hard_indices():
    """Positions of the hard conditions in pvt_grid()."""
    grid = [(c["corner"], c["temp"], c["vdd"]) for c in ns.pvt_grid()]
    return [grid.index(h) for h in HARD_CONDITIONS]


def screening_limits(sheet="medium", predicted=False):
    """The sheet's limits made stricter: by EXTRA_MARGIN, and by PREDICTED_WORST_MARGIN too when
    the values are a surrogate's predicted worst case (predicted=True)."""
    margin = {**EXTRA_MARGIN, **(PREDICTED_WORST_MARGIN if predicted else {})}
    out = []
    for l in load_spec(sheet)["limits"]:
        m = margin.get(l["key"], 0.0)
        out.append({**l, "limit": l["limit"] + (m if l["op"].startswith(">") else -m)})
    return out


def passes_screen(results, sheet="medium"):
    """True if these simulated results cover the 5 hard conditions and meet every screening limit
    there: PM with its 2.5 deg, everything else at the sheet's own limit."""
    by = {(r["cond"]["corner"], r["cond"]["temp"], r["cond"]["vdd"]): r for r in results}
    if any(h not in by for h in HARD_CONDITIONS):
        raise ValueError("screening needs results at all 5 hard conditions")
    rows = [by[h] for h in HARD_CONDITIONS]
    return all(r["status"] == "ok" for r in rows) and all(      # NaN compares False: fails
        _OPS[l["op"]](r[l["key"]], l["limit"]) for r in rows for l in screening_limits(sheet))
