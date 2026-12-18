"""
Shared bookkeeping for optimizer runs (surrogate-only, random search, later the agent).

evaluate_designs() is the ONLY way a run judges a design: simulate it with ngspice at
every condition of the sheet, then check_spec. A run's PASS comes from these verdicts,
never from a model's prediction.

One "simulation" = one ngspice run at one condition (the budget unit for Phase 3).
"""
import numpy as np

from sim import ngspice_sim as ns
from spec.check_spec import analyses_for, check_spec, conditions_for, format_report, load_spec


def sims_per_design(sheet):
    return len(conditions_for(sheet))


def evaluate_designs(designs, sheet, simulate=ns.simulate):
    """Simulate each design at all of the sheet's conditions and check it.

    Returns (entries, results): one entry per design {sizes, verdict, report, objective,
    min_rel_margin, n_sims}, plus the flat list of raw simulator results (for retraining).
    """
    conds, analyses = conditions_for(sheet), analyses_for(sheet)
    results = simulate(designs, conds, analyses=analyses) if designs else []
    entries = []
    for i, d in enumerate(designs):
        res = results[i * len(conds):(i + 1) * len(conds)]
        rep = check_spec(res, sheet)
        rels = [s["worst"]["rel_margin"] if s["worst"] and s["worst"]["rel_margin"] is not None
                else -np.inf for s in rep["specs"].values()]
        entries.append({"sizes": ns.as_sizes(d), "verdict": rep["verdict"], "report": rep,
                        "objective": rep["objective"]["worst_case"] if rep["objective"] else None,
                        "min_rel_margin": float(min(rels)) if rels else -np.inf,
                        "n_sims": len(res),
                        "bad_op": sum(r["status"] == "bad_op" for r in res)})
    return entries, results


def best_entry(entries):
    """Lowest objective among PASS designs; if none passed, the design closest to passing
    (largest smallest relative margin)."""
    passed = [e for e in entries if e["verdict"] == "PASS" and e["objective"] is not None]
    if passed:
        return min(passed, key=lambda e: e["objective"])
    return max(entries, key=lambda e: e["min_rel_margin"]) if entries else None


def make_record(method, sheet, seed, budget, entries, wall_s, extra=None):
    """The per-run report saved to results/.../<method>_seed<N>.json."""
    sims = 0
    first_pass = None
    for e in entries:
        sims += e["n_sims"]
        if e["verdict"] == "PASS" and first_pass is None:
            first_pass = sims
    best = best_entry(entries)
    rec = {
        "method": method, "sheet": load_spec(sheet)["name"], "seed": seed, "budget": budget,
        "sims_used": sims, "designs_tried": len(entries),
        "passed": any(e["verdict"] == "PASS" for e in entries),
        "n_pass_designs": sum(e["verdict"] == "PASS" for e in entries),
        "sims_to_first_pass": first_pass,
        "best_objective": best["objective"] if best and best["verdict"] == "PASS" else None,
        "final_design": best["sizes"] if best else None,
        "final_verdict": best["verdict"] if best else None,
        "final_report_text": format_report(best["report"]) if best else None,
        "final_margins": ({k: (s["worst"] or {}).get("margin") for k, s in best["report"]["specs"].items()}
                          if best else None),
        "bad_op_sims": sum(e["bad_op"] for e in entries),
        "wall_s": wall_s,
        "history": [{"sizes": e["sizes"], "verdict": e["verdict"], "objective": e["objective"],
                     "min_rel_margin": e["min_rel_margin"]} for e in entries],
    }
    rec.update(extra or {})
    assert rec["sims_used"] <= budget, f"budget exceeded: {rec['sims_used']} > {budget}"
    return rec
