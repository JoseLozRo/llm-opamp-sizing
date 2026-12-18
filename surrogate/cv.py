"""
Cross-validation of the surrogate on the TRAINING set only (Phase 3, step 2).

The held-out test set is never loaded here; it is used once, by the step 3 gate script.

  5 folds (shuffled, seed 0). Each fold re-fits every GP's hyperparameters on its own
  training part (1 optimizer start), then predicts the fold's held-out valid rows.
  Reported per output: MAE (GP and three baselines: training mean, linear regression,
  10 nearest neighbours) and calibration (fraction of held-out points within 1 and 2
  predicted standard deviations; ideal 68% and 95%).

PM: candidate A = plain GP; candidate B = PM_phys(GP-predicted GBW, GP-predicted gm6,
Cc, Rz) + GP correction. Rule fixed before running: the lower mean CV MAE wins, but if B
is not better than A by more than PM_TIE_DEG, the simpler A is kept.

Classifier (valid = status ok): 5-fold stratified CV; balanced accuracy (the gate),
plain accuracy, recall on bad_op; baseline "always valid".

Run:  python3 -m surrogate.cv            (about 15 min on 16 cores)
Out:  results/phase3/cv_report.txt, results/phase3/cv_results.json
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsRegressor

from surrogate import dataset
from surrogate.surrogate import (AUX, TARGETS, UNITS, encode, fit_gp, fwd, pm_phys,
                                 predict_gp, run_parallel)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(_ROOT, "results", "phase3")
PM_TIE_DEG = 0.5
GATE = {"gain_dB": 1.5, "gbw_MHz": 0.05, "pm_deg": 5.0}   # checked on the test set in step 3
NEAR_SPEC_GAIN_DB = 55.0


def _fit_predict(Xtr, ytr, Xte, restarts, seed, threads=None):
    gp = fit_gp(Xtr, ytr, restarts, seed, threads)
    mu, sd = predict_gp(gp, Xte, threads=threads)
    return mu, sd, str(gp.kernel_), gp.fit_time_s_


def _scores(y, mu, sd=None):
    s = {"mae": float(np.mean(np.abs(y - mu)))}
    if sd is not None:
        z = np.abs(y - mu) / np.maximum(sd, 1e-12)
        s["within1"], s["within2"] = float(np.mean(z <= 1)), float(np.mean(z <= 2))
    return s


def run(folds=5, restarts=0, n_jobs=3, limit=None, seed=0, out_dir=RESULTS_DIR, verbose=True):
    t_start = time.time()
    d = dataset.load("train")
    if limit:
        d = {k: v[:limit] for k, v in d.items()}
    X, ok, n = encode(d), d["status"] == "ok", len(d["i"])

    ys = {k: fwd(kind, d[k]) for k, kind in {**TARGETS, **AUX}.items()}
    ys["pm_resid"] = d["pm_deg"] - pm_phys(d["gbw_MHz"], d["m6_gm"], d["Cc"], d["Rz"])

    splits = list(KFold(folds, shuffle=True, random_state=seed).split(X))
    jobs, keys = [], []
    for f, (tr, te) in enumerate(splits):
        te_ok = te[ok[te]]
        for key, y in ys.items():
            m = tr[ok[tr] & np.isfinite(y[tr])]
            jobs.append((X[m], y[m], X[te_ok], restarts, seed)); keys.append((f, key))
    if verbose:
        print(f"[cv] {n} train rows ({ok.sum()} ok), {folds} folds, {len(jobs)} GP fits, "
              f"{n_jobs} at a time", flush=True)
    t = time.time()
    res = dict(zip(keys, run_parallel(_fit_predict, jobs, n_jobs)))
    gp_time = time.time() - t

    # ---- regression scores per fold
    per = {k: [] for k in list(TARGETS) + ["pm_deg_B", "m6_gm"]}
    base = {k: {"mean": [], "linear": [], "knn10": []} for k in list(TARGETS) + ["m6_gm"]}
    near = {"pm_deg": [], "pm_deg_B": []}
    pooled = {k: {"y": [], "mu": [], "sd": []} for k in per}
    for f, (tr, te) in enumerate(splits):
        te_ok = te[ok[te]]
        for key in list(TARGETS) + ["m6_gm"]:
            y = ys[key][te_ok]
            fin = np.isfinite(y)
            mu, sd = res[(f, key)][0], res[(f, key)][1]
            per[key].append(_scores(y[fin], mu[fin], sd[fin]))
            for a, b in zip(("y", "mu", "sd"), (y[fin], mu[fin], sd[fin])):
                pooled[key][a].append(b)
            m = tr[ok[tr] & np.isfinite(ys[key][tr])]
            base[key]["mean"].append(_scores(y[fin], np.full(fin.sum(), ys[key][m].mean()))["mae"])
            base[key]["linear"].append(_scores(y[fin], LinearRegression().fit(X[m], ys[key][m])
                                               .predict(X[te_ok][fin]))["mae"])
            base[key]["knn10"].append(_scores(y[fin], KNeighborsRegressor(10).fit(X[m], ys[key][m])
                                              .predict(X[te_ok][fin]))["mae"])
        # PM candidate B, built from the GP-PREDICTED GBW and gm6 of the held-out rows
        gbw_mu, gm6_mu = res[(f, "gbw_MHz")][0], res[(f, "m6_gm")][0]
        r_mu, r_sd = res[(f, "pm_resid")][0], res[(f, "pm_resid")][1]
        pm_b = pm_phys(10 ** gbw_mu, 10 ** gm6_mu, d["Cc"][te_ok], d["Rz"][te_ok]) + r_mu
        y = d["pm_deg"][te_ok]
        per["pm_deg_B"].append(_scores(y, pm_b, r_sd))
        for a, b in zip(("y", "mu", "sd"), (y, pm_b, r_sd)):
            pooled["pm_deg_B"][a].append(b)
        hi = d["gain_dB"][te_ok] >= NEAR_SPEC_GAIN_DB
        near["pm_deg"].append(_scores(y[hi], res[(f, "pm_deg")][0][hi])["mae"])
        near["pm_deg_B"].append(_scores(y[hi], pm_b[hi])["mae"])

    reg = {}
    for key, rows in per.items():
        maes = [r["mae"] for r in rows]
        reg[key] = {"mae": float(np.mean(maes)), "mae_fold_std": float(np.std(maes)),
                    "within1": float(np.mean([r["within1"] for r in rows])),
                    "within2": float(np.mean([r["within2"] for r in rows]))}
        bk = "pm_deg" if key == "pm_deg_B" else key
        if bk in base:
            reg[key]["baselines"] = {b: float(np.mean(v)) for b, v in base[bk].items()}
    for k in near:
        reg[k]["mae_near_spec"] = float(np.mean(near[k]))

    a, b = reg["pm_deg"]["mae"], reg["pm_deg_B"]["mae"]
    pm_choice = "B" if b < a - PM_TIE_DEG else "A"

    # ---- classifier
    valid = ok.astype(int)
    pred = np.zeros(n, int)
    bal_folds = []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, valid):
        clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed,
                                             max_iter=300).fit(X[tr], valid[tr])
        pred[te] = clf.predict(X[te])
        bal_folds.append(balanced_accuracy_score(valid[te], pred[te]))
    st = d["status"]
    clf_res = {
        "balanced_accuracy": float(balanced_accuracy_score(valid, pred)),
        "balanced_accuracy_fold_std": float(np.std(bal_folds)),
        "accuracy": float(accuracy_score(valid, pred)),
        "recall_bad_op": float(np.mean(pred[st == "bad_op"] == 0)) if (st == "bad_op").any() else None,
        "recall_fail": float(np.mean(pred[st == "fail"] == 0)) if (st == "fail").any() else None,
        "recall_ok": float(np.mean(pred[st == "ok"] == 1)),
        "n": {s: int((st == s).sum()) for s in ("ok", "bad_op", "fail")},
        "baseline_always_valid": {"balanced_accuracy": 0.5, "accuracy": float(valid.mean()),
                                  "recall_bad_op": 0.0},
    }

    out = {"folds": folds, "restarts": restarts, "n_rows": n, "n_ok": int(ok.sum()),
           "gp_fit_wall_s": gp_time, "total_wall_s": time.time() - t_start,
           "gp_fit_s_each_mean": float(np.mean([r[3] for r in res.values()])),
           "regression": reg, "pm_choice": pm_choice, "pm_rule": f"B only if MAE_B < MAE_A - {PM_TIE_DEG}",
           "classifier": clf_res,
           "kernels_fold0": {k: res[(0, k)][2] for k in ys}}
    text = format_report(out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "cv_results.json"), "w") as f:
            json.dump(out, f, indent=1)
        with open(os.path.join(out_dir, "cv_report.txt"), "w") as f:
            f.write(text + "\n")
    if verbose:
        print(text)
    return out


def format_report(o):
    L = [f"Phase 3 cross-validation on the TRAINING set only: {o['n_rows']} rows "
         f"({o['n_ok']} ok), {o['folds']} folds, {o['restarts'] + 1} optimizer start(s) per fit",
         f"GP fits: {o['gp_fit_wall_s'] / 60:.1f} min wall, {o['gp_fit_s_each_mean']:.0f} s per fit on average",
         "",
         "1. Regression: held-out MAE (mean over folds +- spread between folds), baselines, calibration",
         f"{'output':16s} {'units':11s} {'GP MAE':>14s} {'mean':>7s} {'linear':>7s} {'kNN10':>7s}"
         f" {'in 1sd':>7s} {'in 2sd':>7s}  gate"]
    names = list(TARGETS) + ["pm_deg_B", "m6_gm"]
    for k in names:
        r = o["regression"][k]
        bl = r.get("baselines", {})
        unit = UNITS["pm_deg" if k == "pm_deg_B" else k]
        label = {"pm_deg": "pm_deg (A)", "pm_deg_B": "pm_deg (B)", "m6_gm": "m6_gm (for B)"}.get(k, k)
        g = GATE.get("pm_deg" if k == "pm_deg_B" else k)
        L.append(f"{label:16s} {unit:11s} {r['mae']:8.3f} +-{r['mae_fold_std']:5.3f} "
                 f"{bl.get('mean', np.nan):7.3f} {bl.get('linear', np.nan):7.3f} {bl.get('knn10', np.nan):7.3f}"
                 f" {100 * r['within1']:6.1f}% {100 * r['within2']:6.1f}%  {'< ' + str(g) if g else ''}")
    L.append("   (ideal calibration: 68.3% within 1 sd, 95.4% within 2 sd)")
    a, b = o["regression"]["pm_deg"], o["regression"]["pm_deg_B"]
    L += ["",
          "2. PM fix decision (training-set CV only)",
          f"   A plain GP:          MAE {a['mae']:.2f} +- {a['mae_fold_std']:.2f} deg, "
          f"near spec (gain >= {NEAR_SPEC_GAIN_DB:g} dB) {a['mae_near_spec']:.2f}",
          f"   B physics + GP:      MAE {b['mae']:.2f} +- {b['mae_fold_std']:.2f} deg, "
          f"near spec {b['mae_near_spec']:.2f}",
          f"   rule: {o['pm_rule']}  ->  chosen: {o['pm_choice']}"]
    c = o["classifier"]
    bl = c["baseline_always_valid"]
    L += ["",
          f"3. Validity classifier ({c['n']['ok']} ok, {c['n']['bad_op']} bad_op, {c['n']['fail']} fail)",
          f"   {'':22s} {'classifier':>11s} {'always valid':>13s}",
          f"   {'balanced accuracy':22s} {100 * c['balanced_accuracy']:10.1f}% {100 * bl['balanced_accuracy']:12.1f}%"
          f"   (fold spread +-{100 * c['balanced_accuracy_fold_std']:.1f}; gate > 90%)",
          f"   {'plain accuracy':22s} {100 * c['accuracy']:10.1f}% {100 * bl['accuracy']:12.1f}%",
          f"   {'recall on bad_op':22s} {100 * c['recall_bad_op']:10.1f}% {0:12.1f}%",
          f"   {'recall on fail':22s} {100 * (c['recall_fail'] or 0):10.1f}%",
          f"   {'recall on ok':22s} {100 * c['recall_ok']:10.1f}% {100:12.1f}%"]
    return "\n".join(L)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--restarts", type=int, default=0)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--limit", type=int, default=None, help="use only the first N train rows")
    a = p.parse_args()
    run(a.folds, a.restarts, a.jobs, a.limit)
