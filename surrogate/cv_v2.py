"""
Step 3 cross-validation of the v2 surrogate, on training data only (PLAN_PHASE4.md 4.4-4.6).

5 folds of the new training rows. Probe rows are only ever in the fitting part; every score comes
from held-out new rows. Per fold, hyperparameters are tuned on 2,000 new rows of the fitting part;
the same ones are used with and without the probe rows and for the learning curve.

Run:  python3 -m surrogate.cv_v2       (continues after an interruption)
Out:  results/phase4/cv/{report.txt, report.json}; tuned kernels in surrogate/data_v2/cv_kernels.joblib
"""
import json
import os
import sys
import time

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

from spec.check_spec import load_spec
from surrogate import dataset_v2 as dv
from surrogate import surrogate_v2 as s2
from surrogate.surrogate import TARGETS, UNITS, fwd, run_parallel

OUT = os.path.join(os.path.dirname(dv.HERE), "results/phase4/cv")
CACHE = os.path.join(dv.DATA_DIR, "cv_kernels.joblib")
FOLDS, SEED = 5, 4101
GATES = {"gain_dB": 1.5, "gbw_MHz": 0.05, "pm_deg": 5.0}
RULE_KEYS = ("gain_dB", "gbw_MHz", "pm_deg", "cmrr_dB")   # outputs the keep/drop rule looks at
WORSE = 0.05
NEAR = 0.10
FLOORS = (1e-3, 3e-3)                                    # noise floors tried for NOISE_FLOOR keys
VARIANTS = ("all new + probe", "all new", "half new", "2,000 new")


def balanced_accuracy(truth, pred):
    return 0.5 * (np.mean(pred[truth == 1] == 1) + np.mean(pred[truth == 0] == 0))


def bootstrap_range(truth, pred, n=10000, seed=0):
    """95% range of the balanced accuracy, resampling each class separately."""
    r = np.random.default_rng(seed)
    hit = [(pred[truth == c] == c).astype(float) for c in (0, 1)]
    acc = [r.binomial(len(h), h.mean(), n) / len(h) for h in hit]     # = resampling 0/1 hits
    return tuple(np.percentile((acc[0] + acc[1]) / 2, [2.5, 97.5]))


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    say = lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True)
    new, probe = s2.train_rows(), s2.probe_rows()
    ok = new["status"] == "ok"
    X, Xp = s2.encode(new), s2.encode(probe)
    pok = probe["status"] == "ok"
    n = len(X)
    fold = np.random.default_rng(SEED).permutation(n) % FOLDS
    order = np.random.default_rng(SEED + 1).permutation(n)           # fixed order for subsets
    say(f"{n} new rows ({ok.sum()} ok), {len(Xp)} probe rows ({pok.sum()} ok)")

    kernels = joblib.load(CACHE) if os.path.exists(CACHE) else {}
    for f in range(FOLDS):
        todo = [k for k in s2.KEYS if (f, k) not in kernels]
        if not todo:
            continue
        sub = [i for i in order if fold[i] != f and ok[i]][:s2.N_HYPER]
        res = run_parallel(s2.tune, [(X[sub], fwd(TARGETS[k], new[k][sub])) for k in todo], n_jobs=4)
        for k, (kern, sec) in zip(todo, res):
            kernels[(f, k)] = (kern, sec)
        joblib.dump(kernels, CACHE)
        say(f"fold {f + 1}/{FOLDS}: hyperparameters tuned ({np.mean([r[1] for r in res]):.0f} s per GP)")

    mu = {v: {k: np.full(n, np.nan) for k in s2.KEYS} for v in VARIANTS}
    sd = {k: np.full(n, np.nan) for k in s2.KEYS}                    # for the chosen data, "all new"
    floor = {(k, fl, v): (np.full(n, np.nan), np.full(n, np.nan))
             for k in s2.NOISE_FLOOR for fl in FLOORS for v in VARIANTS[:2]}
    base = {b: {k: np.full(n, np.nan) for k in s2.KEYS} for b in ("mean", "linear", "kNN10")}
    sat = {v: np.full(n, np.nan) for v in VARIANTS[:2]}
    for f in range(FOLDS):
        fit = [i for i in order if fold[i] != f and ok[i]]
        held = np.where((fold == f) & ok)[0]
        for k in s2.KEYS:
            kern = kernels[(f, k)][0]
            y, yp = fwd(TARGETS[k], new[k]), fwd(TARGETS[k], probe[k])
            sets = {"all new + probe": (np.vstack([X[fit], Xp[pok]]), np.r_[y[fit], yp[pok]]),
                    "all new": (X[fit], y[fit]),
                    "half new": (X[fit[:len(fit) // 2]], y[fit[:len(fit) // 2]]),
                    "2,000 new": (X[fit[:s2.N_HYPER]], y[fit[:s2.N_HYPER]])}
            for v, (a, b) in sets.items():
                gp = s2.condition(kern, a, b)
                if v == "all new":
                    mu[v][k][held], sd[k][held] = gp.predict(X[held], return_std=True)
                else:
                    mu[v][k][held] = gp.predict(X[held])
            for fl in FLOORS if k in s2.NOISE_FLOOR else ():
                for v in VARIANTS[:2]:
                    p = s2.condition(s2.with_floor(kern, fl), *sets[v]).predict(X[held], return_std=True)
                    floor[(k, fl, v)][0][held], floor[(k, fl, v)][1][held] = p
            base["mean"][k][held] = y[fit].mean()
            base["linear"][k][held] = LinearRegression().fit(X[fit], y[fit]).predict(X[held])
            base["kNN10"][k][held] = KNeighborsRegressor(10, weights="distance").fit(X[fit], y[fit]).predict(X[held])
        rows = np.where(fold != f)[0]
        rows, held_all = rows[np.isfinite(new["m5_sat"][rows])], np.where(fold == f)[0]
        a, b = X[rows], new["m5_sat"][rows]
        sat["all new"][held_all] = s2.saturation_classifier(a, b).predict(X[held_all])
        sat["all new + probe"][held_all] = s2.saturation_classifier(
            np.vstack([a, Xp]), np.r_[b, probe["m5_sat"]]).predict(X[held_all])
        say(f"fold {f + 1}/{FOLDS}: scored")

    # ---- tables
    limits = {l["key"]: l["limit"] for l in load_spec("medium")["limits"]}
    groups = {"all": ok, "filtered": ok & (new["part"] == "filtered"), "unfiltered": ok & (new["part"] == "unfiltered")}
    Y = {k: fwd(TARGETS[k], new[k]) for k in s2.KEYS}
    near = {k: ok & (np.abs(new[k] / limits[k] - 1) <= NEAR) for k in s2.KEYS}
    mae = lambda p, k, m: float(np.abs(p[k][m] - Y[k][m]).mean())
    js = {"rows": {"new_ok": int(ok.sum()), "probe_ok": int(pok.sum())}, "mae": {}, "rule": {}, "curve": {}}
    L = [f"v2 surrogate cross-validation, TRAINING data only: {ok.sum()} new rows in {FOLDS} folds, "
         f"{pok.sum()} probe rows in the fitting part only (family #{dv.HELD_OUT_FAMILY} excluded)",
         "Errors are for held-out new rows. Near-limit = simulated value within 10% of that spec's medium limit.", "",
         "1. Does the probe data help? (MAE, all new rows)",
         f"   {'':15s}{'units':>12s}{'with':>9s}{'without':>9s}{'change':>9s}"]
    worse = []
    for k in s2.KEYS:
        a, b = mae(mu["all new + probe"], k, ok), mae(mu["all new"], k, ok)
        mark = " (rule)" if k in RULE_KEYS else ""
        L.append(f"   {k:15s}{UNITS[k]:>12s}{a:9.4f}{b:9.4f}{100 * (a / b - 1):+8.1f}%{mark}")
        js["rule"][k] = {"with": a, "without": b}
        if k in RULE_KEYS and a > b * (1 + WORSE):
            worse.append(k)
    use = VARIANTS[1] if worse else VARIANTS[0]
    L += [f"   rule: keep unless gain, log10 GBW, PM or CMRR gets more than 5% worse -> "
          + (f"DROP (worse: {', '.join(worse)})" if worse else "KEEP"), "",
          f"2. MAE by group, for the chosen data ({use})",
          f"   {'':15s}{'units':>12s}" + "".join(f"{g:>12s}" for g in list(groups) + ["near-limit"])
          + f"{'(rows)':>8s}{'linear':>9s}{'kNN10':>9s}{'gate':>8s}"]
    for k in s2.KEYS:
        v = [mae(mu[use], k, m) for m in groups.values()] + [mae(mu[use], k, near[k])]
        js["mae"][k] = dict(zip(list(groups) + ["near_limit"], v), near_rows=int(near[k].sum()),
                            without_near_limit=mae(mu["all new"], k, near[k]),
                            fold_spread=float(np.std([mae(mu[use], k, ok & (fold == f)) for f in range(FOLDS)])))
        g = "" if k not in GATES else f"<{GATES[k]:g}"
        L.append(f"   {k:15s}{UNITS[k]:>12s}" + "".join(f"{x:12.4f}" for x in v) + f"{near[k].sum():8d}"
                 + f"{mae(base['linear'], k, ok):9.3f}{mae(base['kNN10'], k, ok):9.3f}{g:>8s}")
    assert use == "all new", "the calibration table below is for the model without probe rows"

    def calib(m, s, k):
        z = np.abs(m[ok] - Y[k][ok]) / s[ok]
        return float((z < 1).mean()), float((z < 2).mean())
    L += ["", "3. Error direction near the limit (mean of predicted - simulated) and calibration, without probe rows",
          f"   {'':15s}{'bias near':>11s}{'in 1 sd':>9s}{'in 2 sd':>9s}   ideal 68.3% / 95.4%"]
    rows = [(k, k, mu[use][k], sd[k]) for k in s2.KEYS] + [
        (f"{k} floor", k, *floor[(k, fl, use)]) for k, fl in s2.NOISE_FLOOR.items()]
    for name, k, m, s in rows:
        one, two = calib(m, s, k)
        bias = float((m[near[k]] - Y[k][near[k]]).mean())
        js.setdefault("calibration", {})[name] = {"near_bias": bias, "in1sd": one, "in2sd": two}
        L.append(f"   {name:15s}{bias:+11.4f}{100 * one:8.1f}%{100 * two:8.1f}%")
    L += ["   floor = with the accepted noise floor of 0.003; the other rows are the model as planned", "",
          "3b. Noise floor for GBW and PM, and how it changes the probe-row comparison (MAE, all new rows)",
          "    The floor was chosen after seeing CV results. The keep/drop rule was applied to the model as planned.",
          f"   {'':10s}{'floor':>9s}{'with':>9s}{'without':>9s}{'change':>9s}   without probe: filtered, unfiltered, near-limit"]
    js["floor"] = {}
    for k in s2.NOISE_FLOOR:
        for fl in (0,) + FLOORS:
            P = {v: {k: floor[(k, fl, v)][0] if fl else mu[v][k]} for v in VARIANTS[:2]}
            a, b = mae(P["all new + probe"], k, ok), mae(P["all new"], k, ok)
            parts = [mae(P["all new"], k, m) for m in (groups["filtered"], groups["unfiltered"], near[k])]
            js["floor"][f"{k}/{fl:g}"] = {"with": a, "without": b, "filtered": parts[0], "unfiltered": parts[1],
                                         "near_limit": parts[2]}
            L.append(f"   {k:10s}{fl or 'none':>9}{a:9.4f}{b:9.4f}{100 * (a / b - 1):+8.1f}%   "
                     + ", ".join(f"{x:.4f}" for x in parts))
    cnt = [s2.N_HYPER, int(0.8 * ok.sum() / 2), int(0.8 * ok.sum())]
    L += ["", "4. Learning curve, new rows only (MAE, all new rows)",
          f"   {'':15s}" + "".join(f"{f'{c:,} rows':>13s}" for c in cnt) + f"{'half->all':>11s}"]
    for k in s2.KEYS:
        c = [mae(mu[v], k, ok) for v in ("2,000 new", "half new", "all new")]
        js["curve"][k] = c
        L.append(f"   {k:15s}" + "".join(f"{x:13.4f}" for x in c) + f"{100 * (c[2] / c[1] - 1):+10.1f}%")
    L += ["", "5. Saturation classifier (M5 saturated at the row's condition)"]
    truth, known = new["m5_sat"], np.isfinite(new["m5_sat"])
    js["saturation"] = {}
    for v in VARIANTS[:2]:
        for g, m in (("all", known), ("filtered", known & (new["part"] == "filtered")),
                     ("unfiltered", known & (new["part"] == "unfiltered"))):
            t, p = truth[m], sat[v][m]
            ba, (lo, hi) = balanced_accuracy(t, p), bootstrap_range(t, p)
            js["saturation"][f"{v}/{g}"] = {"balanced_accuracy": ba, "range95": [lo, hi],
                                            "unsaturated_rows": int((t == 0).sum())}
            L.append(f"   {v:16s} {g:11s} balanced accuracy {100 * ba:5.1f}%  (95% range {100 * lo:.1f}-{100 * hi:.1f}), "
                     f"recall unsaturated {100 * np.mean(p[t == 0] == 0):5.1f}% of {(t == 0).sum()}, "
                     f"saturated {100 * np.mean(p[t == 1] == 1):5.1f}% of {(t == 1).sum()}")
    L += ["", "Fitted noise level (normalized), lowest and highest over the folds: " + ", ".join(
        f"{k} {min(s2.noise_level(kernels[(f, k)][0]) for f in range(FOLDS)):.1e}-"
        f"{max(s2.noise_level(kernels[(f, k)][0]) for f in range(FOLDS)):.1e}" for k in s2.KEYS),
        "Every Cholesky factorization succeeded with the fitted noise alone (jitter 0)."]
    text = "\n".join(L)
    js["use_probe"] = not worse
    js["wall_s"] = time.time() - t0
    with open(os.path.join(OUT, "report.txt"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(js, fh, indent=1)
    print("\n" + text)
    say(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
