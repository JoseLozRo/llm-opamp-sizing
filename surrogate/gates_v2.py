"""
The one-time gates of the v2 surrogate (PLAN_PHASE4.md 4.6).

The test set is opened once. Raw predictions are saved first and the report is made from them, so
the report can be rebuilt (--report) without opening the test set or using the model again.

Run:  python3 -m surrogate.gates_v2            (refuses if the gates have already run)
Out:  results/phase4/gates/{report.txt, report.json, predictions.npz}
"""
import json
import os
import sys
import time

import numpy as np

from sim import ngspice_sim as ns
from spec.check_spec import load_spec
from spec.screening import EXTRA_MARGIN, PREDICTED_WORST_MARGIN
from surrogate import dataset_v2 as dv
from surrogate import hard_conditions as hc
from surrogate import surrogate_v2 as s2
from surrogate.cv_v2 import balanced_accuracy, bootstrap_range
from surrogate.surrogate import TARGETS, UNITS, fwd

OUT = os.path.join(os.path.dirname(dv.HERE), "results/phase4/gates")
MAE_GATES = {"gain_dB": 1.5, "gbw_MHz": 0.05, "pm_deg": 5.0}
SAT_GATE, CMRR_GATE, MIN_INVALID = 0.90, 2.0, 30


def rows_of(designs, conds):
    """Columns for every design x condition."""
    d = {k: np.repeat([s[k] for s in designs], len(conds)) for k in s2.gmid.KNOBS_V2}
    for c in ("corner", "temp", "vdd"):
        d[c] = np.tile([x[c] for x in conds], len(designs))
    return d


def collect(model, test, worst, family, finalists):
    """Simulated and predicted values of every set, as flat arrays."""
    out = {}
    for name, d in (("test", test), ("worst", worst), ("family", family), ("finalists", finalists)):
        X = s2.encode(d)
        for k, (mu, sd) in model.predict(X).items():
            out[f"{name}/mu/{k}"], out[f"{name}/sd/{k}"] = mu, sd
            out[f"{name}/y/{k}"] = fwd(TARGETS[k], np.asarray(d[k], float))
        out[f"{name}/ok"] = d["status"] == "ok"
        out[f"{name}/status"] = np.asarray(d["status"]).astype(str)
        if "part" in d:
            out[f"{name}/part"] = np.asarray(d["part"]).astype(str)
        if "design_id" in d:
            out[f"{name}/design"] = np.asarray(d["design_id"], int)
    out["test/sat"], out["test/sat_pred"] = np.asarray(test["m5_sat"], float), model.saturated(s2.encode(test)).astype(float)
    return out


def family_rows():
    """The held-out family's probe rows, and its 5 finalists at all 45 conditions."""
    everything = s2.probe_rows(held_out=True)
    fin = [p["sizes"] for p in dv.probe_designs() if p["finalist"]]
    d = rows_of([ns.as_sizes(s) for s in fin], hc.GRID)
    vals = hc.load_groups()["finalists"]
    cells = [g[c] for g in vals for c in range(len(hc.GRID))]
    d["status"] = np.array([c[0] for c in cells])
    d.update({k: np.array([c[1][k] for c in cells], float) for k in s2.KEYS})
    d["design_id"] = np.repeat(np.arange(len(fin)), len(hc.GRID))
    return everything, d


def worst_errors(p, name, limits):
    """Per spec: predicted minus simulated worst case, one value per design valid at all conditions."""
    ids = p[f"{name}/design"]
    good = [i for i in np.unique(ids) if p[f"{name}/ok"][ids == i].all()]
    err = {}
    for l in limits:
        f = np.min if l["op"].startswith(">") else np.max
        k = l["key"]
        err[k] = np.array([f(p[f"{name}/mu/{k}"][ids == i]) - f(p[f"{name}/y/{k}"][ids == i]) for i in good])
    return good, err


def make_report(p, out_dir):
    limits = load_spec("medium")["limits"]
    lim = {l["key"]: l["limit"] for l in limits}
    ok, part = p["test/ok"], p["test/part"]
    groups = {"all": ok, "filtered": ok & (part == "filtered"), "unfiltered": ok & (part == "unfiltered")}
    js = {"gates": {}, "test_mae": {}}
    G, L = [], []
    verdict = lambda good: "PASS" if good else "FAIL"

    T = ["2. Test set errors (held-out designs, raw predictions)",
         f"   {'':15s}{'units':>12s}{'all':>10s}{'filtered':>10s}{'unfilt.':>10s}{'near-lim':>10s}{'(rows)':>8s}"
         f"{'bias':>10s}{'bias near':>11s}{'in 1 sd':>9s}{'in 2 sd':>9s}"]
    for k in s2.KEYS:
        y, mu, sd = (p[f"test/{w}/{k}"] for w in ("y", "mu", "sd"))
        e = mu - y
        simulated = 10 ** y if TARGETS[k] == "log" else y
        near = ok & (np.abs(simulated / lim[k] - 1) <= 0.10)
        v = {g: float(np.abs(e[m]).mean()) for g, m in groups.items()}
        z = np.abs(e[ok]) / sd[ok]
        v.update(near_limit=float(np.abs(e[near]).mean()), near_rows=int(near.sum()), bias=float(e[ok].mean()),
                 near_bias=float(e[near].mean()), in1sd=float((z < 1).mean()), in2sd=float((z < 2).mean()))
        js["test_mae"][k] = v
        T.append(f"   {k:15s}{UNITS[k]:>12s}{v['all']:10.4f}{v['filtered']:10.4f}{v['unfiltered']:10.4f}"
                 f"{v['near_limit']:10.4f}{v['near_rows']:8d}{v['bias']:+10.4f}{v['near_bias']:+11.4f}"
                 f"{100 * v['in1sd']:8.1f}%{100 * v['in2sd']:8.1f}%")
        if k in MAE_GATES:
            good = v["all"] < MAE_GATES[k]
            js["gates"][k] = {"value": v["all"], "limit": MAE_GATES[k], "verdict": verdict(good)}
            G.append(f"   {k + ' MAE':34s}{v['all']:9.4f} {UNITS[k]:10s} < {MAE_GATES[k]:<8g}{verdict(good)}")

    S = ["3. Saturation classifier (is M5 saturated at the row's condition?)"]
    known = np.isfinite(p["test/sat"])
    js["saturation"] = {}
    for g, m in (("all", known), ("filtered", known & (part == "filtered")), ("unfiltered", known & (part == "unfiltered"))):
        t, q = p["test/sat"][m], p["test/sat_pred"][m]
        c = [[int(((t == a) & (q == b)).sum()) for b in (0, 1)] for a in (0, 1)]
        r = {"confusion_unsat_first": c}
        if min(sum(c[0]), sum(c[1])):
            r["balanced_accuracy"], r["range95"] = float(balanced_accuracy(t, q)), [float(x) for x in bootstrap_range(t, q)]
            head = f"balanced accuracy {100 * r['balanced_accuracy']:.1f}% (95% range {100 * r['range95'][0]:.1f}-{100 * r['range95'][1]:.1f})"
        else:
            head = "balanced accuracy undefined: only one class present"
        js["saturation"][g] = r
        S += [f"   {g}: {int(m.sum())} rows, {head}",
              f"      {'':24s}{'predicted unsat.':>18s}{'predicted sat.':>16s}{'correct':>10s}"]
        for a, n in ((0, "really unsaturated"), (1, "really saturated")):
            tot = sum(c[a])
            S.append(f"      {n:24s}{c[a][0]:18d}{c[a][1]:16d}" + (f"{100 * c[a][a] / tot:9.1f}%" if tot else f"{'-':>10s}"))
    n = sum(js["saturation"]["filtered"]["confusion_unsat_first"][0])
    S.append(f"   Note: the filtered score rests on only {n} unsaturated rows, so it says very little.")
    a = js["saturation"]["all"]
    ba, (lo, hi) = a["balanced_accuracy"], a["range95"]
    v = verdict(ba > SAT_GATE) + (", uncertain" if lo <= SAT_GATE <= hi else "")
    n0, n1 = (sum(r) for r in a["confusion_unsat_first"])
    js["gates"]["saturation"] = {"value": ba, "range95": [lo, hi], "limit": SAT_GATE, "verdict": v}
    G.append(f"   {'saturation, balanced accuracy':34s}{100 * ba:9.1f} {'%':10s} > {'90':<8s}{v}  "
             f"(95% range {100 * lo:.1f}-{100 * hi:.1f}; {n0} unsaturated, {n1} saturated rows)")

    bad = int((~ok).sum())
    counts = {s: int((p["test/status"] == s).sum()) for s in ("ok", "bad_op", "fail")}
    js["test_status"] = counts
    if bad < MIN_INVALID:
        v = "NOT TESTABLE"
    else:                       # training has 1 invalid row, so the only model is "always valid": 50%
        v = "FAIL"
    js["gates"]["validity"] = {"invalid_rows": bad, "verdict": v}
    G.append(f"   {'validity classifier':34s}{bad:9d} {'bad rows':10s} >={MIN_INVALID:<8d}{v}")

    good, err = worst_errors(p, "worst", limits)
    ids = p["worst/design"]
    wpart = np.array([p["worst/part"][ids == i][0] for i in good])
    b = float(err["cmrr_dB"].mean())
    js["gates"]["worst_cmrr_bias"] = {"value": b, "limit": CMRR_GATE, "verdict": verdict(abs(b) < CMRR_GATE)}
    G.append(f"   {'worst-case CMRR bias':34s}{b:+9.2f} {'dB':10s} +-{CMRR_GATE:<7g}{verdict(abs(b) < CMRR_GATE)}")
    W = [f"4. Worst case over 45 conditions, {len(good)} designs of the worst-case set (predicted - simulated)",
         f"   {'':15s}{'units':>12s}{'bias':>10s}{'MAE':>10s}{'bias filt.':>12s}{'bias unfilt.':>14s}"]
    for k, e in err.items():
        W.append(f"   {k:15s}{UNITS[k]:>12s}{e.mean():+10.4f}{np.abs(e).mean():10.4f}"
                 f"{e[wpart == 'filtered'].mean():+12.4f}{e[wpart == 'unfiltered'].mean():+14.4f}")
    js["worst_case"] = {k: {"bias": float(e.mean()), "mae": float(np.abs(e).mean())} for k, e in err.items()}

    _, fe = worst_errors(p, "finalists", limits)
    fo = p["family/ok"]
    F = [f"5. Held-out family #{dv.HELD_OUT_FAMILY}, information only: {int(fo.sum())} rows, and the worst case of its "
         f"{len(next(iter(fe.values())))} finalists",
         f"   {'':15s}{'units':>12s}{'row MAE':>10s}{'row bias':>10s}{'worst bias':>12s}{'worst MAE':>11s}"]
    js["held_out_family"] = {}
    for k in s2.KEYS:
        e = (p[f"family/mu/{k}"] - p[f"family/y/{k}"])[fo]
        js["held_out_family"][k] = {"mae": float(np.abs(e).mean()), "bias": float(e.mean()),
                                    "worst_bias": float(fe[k].mean()), "worst_mae": float(np.abs(fe[k]).mean())}
        F.append(f"   {k:15s}{UNITS[k]:>12s}{np.abs(e).mean():10.4f}{e.mean():+10.4f}{fe[k].mean():+12.4f}{np.abs(fe[k]).mean():11.4f}")

    added = lambda margin: ", ".join(f"{k} {m:g}" for k, m in margin.items())
    D = ["6. Decision (Jose, 2026-12-18), after seeing these results",
         "   The worst-case CMRR gate stays FAIL. The model is kept: no tuning, no rerun on this test set.",
         f"   Margins for the model's bias, predicted worst cases only: {added(PREDICTED_WORST_MARGIN)}.",
         "   They come from section 4, so this worst-case set can't check them; a fresh set will, before",
         "   the Phase 5 benchmark.",
         f"   Margin for the condition set, simulated screening at the 5 hard conditions and predicted worst",
         f"   cases: {added(EXTRA_MARGIN)}. check_spec never gets a margin.",
         f"   WARNING: for the held-out family's finalists the predicted worst PM is {fe['pm_deg'].mean():+.1f} deg off,"
         f" more than the {EXTRA_MARGIN['pm_deg']:g} deg margin."]

    L = [f"v2 surrogate gates, ONE-TIME test set: {len(ok)} rows "
         f"({counts['ok']} ok, {counts['bad_op']} bad_op, {counts['fail']} fail)",
         "Raw predictions, without screening margins. Bias = predicted - simulated.", "", "1. Gates"] + G
    for block in (T, S, W, F, D):
        L += [""] + block
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(js, f, indent=1)
    return "\n".join(L)


def main():
    saved = os.path.join(OUT, "predictions.npz")
    if "--report" not in sys.argv:
        if os.path.exists(saved):
            sys.exit("the gates have already run; --report rebuilds the report from the saved predictions")
        model = s2.SurrogateV2.load()
        family, finalists = family_rows()
        worst = dv.load("worstcase")
        os.makedirs(OUT, exist_ok=True)
        print(time.strftime("%Y-%m-%d %H:%M:%S ") + "opening the test set", flush=True)
        p = collect(model, dv.load("test", open_sealed=True), worst, family, finalists)
        np.savez_compressed(saved, **p)
    print(make_report(dict(np.load(saved)), OUT))


if __name__ == "__main__":
    main()
