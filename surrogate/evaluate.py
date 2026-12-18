"""
Phase 3 gate numbers for the surrogate (step 3.2). Reads test.csv for the first and only time.

Part 1, gate (held-out test set, 1000 pairs, never used before):
  - MAE of gain (dB), log10 GBW and PM (deg) on the test set's valid rows;
    gate: < 1.5, < 0.05, < 5. Other outputs are reported too, not gated.
  - Same baselines as the CV (training mean, linear regression, 10 nearest neighbours,
    all fitted on the training set) and calibration (within 1 and 2 sd).
  - Validity classifier on all 1000 rows: balanced accuracy (gate > 90%), plain accuracy,
    recall on bad_op / fail / ok, against "always valid".
Part 2, information only (worstcase.csv, 30 designs x 45 conditions):
  - For designs valid at all 45 conditions: predicted worst case (min for '>' specs, max for
    '<' specs, over the medium sheet's conditions) vs the simulated worst case, per spec;
    how often the predicted pass/fail of each spec agrees with the simulation.
  - For designs with a bad_op/fail condition: whether the classifier's lowest P(valid)
    over the 45 conditions flags them (< 0.5).

The surrogate is NOT refitted here: it is the saved model from `python3 -m surrogate.train`.
A second run is refused unless --force, so the test set stays a one-time measurement.

Run:  python3 -m surrogate.evaluate
Out:  results/phase3/gate_report.txt, gate_results.json, parity_test.png, worstcase.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsRegressor

from sim import ngspice_sim as ns
from spec.check_spec import check_spec, load_spec
from surrogate import dataset
from surrogate.cv import GATE, RESULTS_DIR
from surrogate.surrogate import MODEL_DIR, TARGETS, UNITS, Surrogate, encode, fwd

GATE_CLF = 0.90


def _rows_as_results(d, idx):
    """Dataset rows -> the result dicts check_spec expects (one design)."""
    out = []
    for i in idx:
        r = {"sizes": {k: float(d[k][i]) for k in ns.KNOBS},
             "cond": {"corner": str(d["corner"][i]), "temp": float(d["temp"][i]), "vdd": float(d["vdd"][i])},
             "status": str(d["status"][i]), "reason": str(d["reason"][i]),
             "sat_ok": bool(d["sat_ok"][i]), "warnings": str(d["warnings"][i])}
        for k in TARGETS:
            r[k] = float(d[k][i])
        out.append(r)
    return out


def part1(model, train, test):
    Xtr, Xte = encode(train), encode(test)
    ok_tr, ok_te = train["status"] == "ok", test["status"] == "ok"
    pred = model.predict(Xte[ok_te])
    reg = {}
    for key, kind in TARGETS.items():
        y = fwd(kind, test[key][ok_te])
        fin = np.isfinite(y)
        mu, sd = pred[key][0][fin], pred[key][1][fin]
        z = np.abs(y[fin] - mu) / np.maximum(sd, 1e-12)
        ytr = fwd(kind, train[key])
        m = ok_tr & np.isfinite(ytr)
        reg[key] = {
            "mae": float(np.mean(np.abs(y[fin] - mu))), "n": int(fin.sum()),
            "within1": float(np.mean(z <= 1)), "within2": float(np.mean(z <= 2)),
            "baselines": {
                "mean": float(np.mean(np.abs(y[fin] - ytr[m].mean()))),
                "linear": float(np.mean(np.abs(y[fin] - LinearRegression().fit(Xtr[m], ytr[m]).predict(Xte[ok_te][fin])))),
                "knn10": float(np.mean(np.abs(y[fin] - KNeighborsRegressor(10).fit(Xtr[m], ytr[m]).predict(Xte[ok_te][fin])))),
            },
            "_y": y[fin], "_mu": mu}
        if key in GATE:
            reg[key]["gate"] = GATE[key]
            reg[key]["passed"] = reg[key]["mae"] < GATE[key]
    valid = ok_te.astype(int)
    p = model.p_valid(Xte)
    pred_valid = (p >= 0.5).astype(int)
    st = test["status"]
    clf = {"balanced_accuracy": float(balanced_accuracy_score(valid, pred_valid)),
           "accuracy": float(accuracy_score(valid, pred_valid)),
           "recall_bad_op": float(np.mean(pred_valid[st == "bad_op"] == 0)),
           "recall_fail": float(np.mean(pred_valid[st == "fail"] == 0)) if (st == "fail").any() else None,
           "recall_ok": float(np.mean(pred_valid[st == "ok"] == 1)),
           "n": {s: int((st == s).sum()) for s in ("ok", "bad_op", "fail")},
           "baseline_always_valid": {"balanced_accuracy": 0.5, "accuracy": float(valid.mean())},
           "gate": GATE_CLF}
    clf["passed"] = clf["balanced_accuracy"] > GATE_CLF
    return reg, clf


def part2(model, wc, sheet="medium"):
    sp = load_spec(sheet)
    keys = [l["key"] for l in sp["limits"]]
    designs = sorted(set(wc["design_id"].astype(int)))
    per_spec = {k: {"err": [], "agree": [], "same_corner": []} for k in keys}
    flagged, broken = [], 0
    rows = []
    for did in designs:
        idx = np.where(wc["design_id"] == did)[0]
        res = _rows_as_results(wc, idx)
        sizes = res[0]["sizes"]
        pw = model.predict_worst_case([sizes], sheet)[0]
        if any(r["status"] != "ok" for r in res):
            broken += 1
            flagged.append(pw["p_valid_min"] < 0.5)
            continue
        rep = check_spec(res, sheet)
        for k in keys:
            true_w = rep["specs"][k]["worst"]
            pv = pw["specs"][k]
            err = (pv["value"] - true_w["value"])
            if TARGETS[k] == "log":     # compare log outputs in the GP's units (log10)
                err = np.log10(pv["value"]) - np.log10(true_w["value"])
            per_spec[k]["err"].append(err)
            per_spec[k]["agree"].append((pv["margin"] > 0) == rep["specs"][k]["passed"])
            per_spec[k]["same_corner"].append(pv["at"]["corner"] == true_w["cond"]["corner"])
            rows.append((k, true_w["value"], pv["value"]))
    summary = {k: {"mae_worst": float(np.mean(np.abs(v["err"]))) if v["err"] else None,
                   "bias_worst": float(np.mean(v["err"])) if v["err"] else None,
                   "pass_fail_agreement": float(np.mean(v["agree"])) if v["agree"] else None,
                   "same_worst_corner": float(np.mean(v["same_corner"])) if v["same_corner"] else None}
               for k, v in per_spec.items()}
    return {"n_designs": len(designs), "n_valid_everywhere": len(designs) - broken,
            "n_with_bad_conditions": broken,
            "bad_designs_flagged": int(sum(flagged)), "per_spec": summary, "_rows": rows}


def plots(reg, wc_rows, out_dir):
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for a, k in zip(ax, ("gain_dB", "gbw_MHz", "pm_deg")):
        y, mu = reg[k]["_y"], reg[k]["_mu"]
        a.scatter(y, mu, s=5, alpha=0.5)
        lim = [min(y.min(), mu.min()), max(y.max(), mu.max())]
        a.plot(lim, lim, "k--", lw=1)
        a.set(xlabel=f"simulated ({UNITS[k]})", ylabel=f"surrogate ({UNITS[k]})",
              title=f"test set: {k}, MAE {reg[k]['mae']:.3g}")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "parity_test.png"), dpi=110); plt.close()
    keys = sorted({k for k, _, _ in wc_rows})
    if keys:
        fig, ax = plt.subplots(2, (len(keys) + 1) // 2, figsize=(14, 6))
        for a, k in zip(ax.flat, keys):
            t = np.array([r[1] for r in wc_rows if r[0] == k]); p = np.array([r[2] for r in wc_rows if r[0] == k])
            a.scatter(t, p, s=12)
            lim = [min(t.min(), p.min()), max(t.max(), p.max())]
            a.plot(lim, lim, "k--", lw=1)
            a.set(title=f"worst case: {k}", xlabel="simulated", ylabel="predicted")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, "worstcase.png"), dpi=110); plt.close()


def format_report(reg, clf, wc, model_info):
    L = [f"Phase 3 GATE: saved surrogate (PM method {model_info['pm_method']}, "
         f"{model_info['restarts']} restarts, {model_info['n_ok']} ok train rows) on the held-out TEST set",
         "",
         "1. Regression on test valid rows (MAE; baselines fitted on train; calibration)",
         f"{'output':15s} {'units':11s} {'GP MAE':>8s} {'mean':>7s} {'linear':>7s} {'kNN10':>7s}"
         f" {'in 1sd':>7s} {'in 2sd':>7s}  gate"]
    for k, r in reg.items():
        b = r["baselines"]
        gate = f"< {r['gate']:g}  {'PASS' if r['passed'] else 'FAIL'}" if "gate" in r else ""
        L.append(f"{k:15s} {UNITS[k]:11s} {r['mae']:8.3f} {b['mean']:7.3f} {b['linear']:7.3f} "
                 f"{b['knn10']:7.3f} {100 * r['within1']:6.1f}% {100 * r['within2']:6.1f}%  {gate}")
    c, bl = clf, clf["baseline_always_valid"]
    L += ["",
          f"2. Validity classifier on all test rows ({c['n']['ok']} ok, {c['n']['bad_op']} bad_op, {c['n']['fail']} fail)",
          f"   balanced accuracy {100 * c['balanced_accuracy']:.1f}%  (always valid: 50.0%)   "
          f"gate > {100 * c['gate']:.0f}%  {'PASS' if c['passed'] else 'FAIL'}",
          f"   plain accuracy    {100 * c['accuracy']:.1f}%  (always valid: {100 * bl['accuracy']:.1f}%)",
          f"   recall on bad_op  {100 * c['recall_bad_op']:.1f}%",
          f"   recall on fail    " + ("n/a" if c["recall_fail"] is None else f"{100 * c['recall_fail']:.1f}%"),
          f"   recall on ok      {100 * c['recall_ok']:.1f}%",
          "",
          f"3. Worst case over the medium sheet's 45 conditions (information, not gated): "
          f"{wc['n_designs']} designs, {wc['n_valid_everywhere']} valid at all 45",
          f"   designs with a bad_op/fail condition: {wc['n_with_bad_conditions']}, flagged by the "
          f"classifier (lowest P(valid) < 0.5): {wc['bad_designs_flagged']}",
          f"   {'spec':15s} {'MAE':>8s} {'bias':>8s} {'pass/fail agrees':>17s} {'same worst corner':>18s}"]
    for k, s in wc["per_spec"].items():
        if s["mae_worst"] is None:
            continue
        L.append(f"   {k:15s} {s['mae_worst']:8.3f} {s['bias_worst']:+8.3f} "
                 f"{100 * s['pass_fail_agreement']:16.0f}% {100 * s['same_worst_corner']:17.0f}%")
    L.append("   (log outputs in log10 units; bias > 0 = surrogate predicts a higher worst case)")
    gated = [r["passed"] for r in reg.values() if "gate" in r] + [clf["passed"]]
    L += ["", f"Surrogate part of the gate: {'PASS' if all(gated) else 'FAIL'} "
              f"({sum(gated)}/{len(gated)} items). The optimizer part (easy sheet, 4 of 5 runs) is step 3.3."]
    return "\n".join(L)


def main(force=False, out_dir=RESULTS_DIR):
    out_json = os.path.join(out_dir, "gate_results.json")
    if os.path.exists(out_json) and not force:
        sys.exit(f"{out_json} exists: the test set has already been used once. "
                 f"Rerun with --force only if you really mean to.")
    model_path = os.path.join(MODEL_DIR, "surrogate_A.joblib")
    if not os.path.exists(model_path):   # check BEFORE the test set is read
        sys.exit(f"{model_path} missing: run  python3 -m surrogate.train  first "
                 f"(the test set has not been read)")
    model = Surrogate.load(model_path)
    train, test, wc = dataset.load("train"), dataset.load("test"), dataset.load("worstcase")
    reg, clf = part1(model, train, test)
    wcr = part2(model, wc)
    os.makedirs(out_dir, exist_ok=True)
    text = format_report(reg, clf, wcr, model.info)
    # Save and show the numbers first; gate_results.json is the one-time lock, so it is
    # written last: if anything above fails, the test set is not locked without results.
    with open(os.path.join(out_dir, "gate_report.txt"), "w") as f:
        f.write(text + "\n")
    print(text, flush=True)
    plots(reg, wcr["_rows"], out_dir)
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    payload = json.dumps({"regression": {k: strip(v) for k, v in reg.items()}, "classifier": clf,
                          "worstcase": strip(wcr),
                          "model": {k: v for k, v in model.info.items() if k != "kernels"}}, indent=1)
    with open(out_json, "w") as f:
        f.write(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Phase 3 gate numbers on the held-out test set.")
    p.add_argument("--force", action="store_true", help="allow a second use of the test set")
    main(p.parse_args().force)
