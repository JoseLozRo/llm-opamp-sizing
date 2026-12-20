"""
Slew redefined: from the steepest slope to the average 20-80% slope (PLAN_PHASE4.md 4.10).

  python3 -m surrogate.reslew run      re-simulate slew for every ok row that is not in the test set
                                       (about 1 h; continues after an interruption)
  python3 -m surrogate.reslew apply    back up the old files, write the new slew into the CSV files,
                                       refit only the slew GP, report
The sealed test set is never opened: it keeps the old definition (slew has no gate).
Backup: surrogate/data_v2/steepest_slew/. Out: results/phase4/slew_redefined.{txt,json}
"""
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import joblib
import numpy as np
from sklearn.linear_model import LinearRegression

from sim import gmid
from sim import ngspice_sim as ns
from spec.check_spec import cond_str
from spec.screening import HARD_CONDITIONS
from surrogate import dataset_v2 as dv
from surrogate import surrogate_v2 as s2
from surrogate.cv_v2 import CACHE, FOLDS, NEAR, SEED

SETS = ("train", "worstcase", "nearpass", "margincheck")      # never "test"
KEY, EDGES = "slew_V_per_us", ("slew_fall_V_per_us", "slew_rise_V_per_us")
LIMIT = 10.0
NEW = os.path.join(dv.DATA_DIR, "reslew.jsonl")
BACKUP = os.path.join(dv.DATA_DIR, "steepest_slew")
OUT = os.path.join(os.path.dirname(dv.HERE), "results/phase4/slew_redefined")
GRID = ns.pvt_grid()


def probe_jobs():
    """Designs of the hard-condition check whose simulations came from the probe: the near-pass
    designs at the probe's 5 conditions and the 5 finalists at all 45."""
    from bench.probe_v2 import HARD_IDX
    jobs = [("probe_near", di * 45 + c, p["sizes"], GRID[c]) for di, p in enumerate(dv.nearpass_designs()) for c in HARD_IDX]
    fin = [p for p in dv.probe_designs() if p["finalist"]]
    return jobs + [("finalists", di * 45 + c, p["sizes"], GRID[c]) for di, p in enumerate(fin) for c in range(45)]


def jobs():
    out = []
    for name in SETS:
        d = dv.load(name)
        out += [(name, int(d["i"][j]), {k: float(d[k][j]) for k in gmid.KNOBS_V2},
                 {"corner": str(d["corner"][j]), "temp": float(d["temp"][j]), "vdd": float(d["vdd"][j])})
                for j in np.where(d["status"] == "ok")[0]]
    return out + probe_jobs()


def read_new():
    """{(set, i): (fall, rise)}; a line an interruption left half-written is dropped."""
    out = {}
    if os.path.exists(NEW):
        with open(NEW) as f:
            for line in f:
                if line.endswith("\n"):
                    s, i, fall, rise = json.loads(line)
                    out[(s, i)] = (fall, rise)
    return out


def run():
    todo, done = jobs(), read_new()
    with open(NEW, "w") as f:
        f.writelines(json.dumps([*k, *v]) + "\n" for k, v in done.items())
    todo = [j for j in todo if (j[0], j[1]) not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    ns.ensure_models()
    t0 = time.time()
    with open(NEW, "a") as f, ThreadPoolExecutor(os.cpu_count()) as ex:
        for s in range(0, len(todo), 256):
            futs = {ex.submit(ns.run_one, j[2], j[3], ("ac", "slew")): j for j in todo[s:s + 256]}
            for fu in as_completed(futs):
                r, j = fu.result(), futs[fu]
                f.write(json.dumps([j[0], j[1], r[EDGES[0]], r[EDGES[1]]]) + "\n")
            f.flush()
            n, el = min(s + 256, len(todo)), time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {n}/{len(todo)}, {el / 60:.1f} min, ~{el / n * (len(todo) - n) / 60:.1f} min left", flush=True)
    print("complete", flush=True)


# ----------------------------------------------------------------------------- apply
def rewrite(name, new):
    """Put the new slew into a CSV. An ok row whose slew can't be measured becomes bad_op: its
    transient ran to the end, the design is at fault (PLAN_PHASE4.md 4.10)."""
    path, failed = dv.path_for(name), 0
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["status"] != "ok":
            continue
        fall, rise = new[(name, int(r["i"]))]
        r[EDGES[0]], r[EDGES[1]], r[KEY] = fall, rise, ns.worst_slew(fall, rise)
        if not np.isfinite(r[KEY]):
            r["status"], failed = "bad_op", failed + 1
            r["reason"] = "slew not measured: output oscillates or doesn't complete the step"
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=dv.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)
    return failed


def cv(X, y, order, fold, ok, kernels):
    """Held-out predictions (log10) of the slew GP and the linear baseline over the folds."""
    mu, sd, lin = (np.full(len(X), np.nan) for _ in range(3))
    for f in range(FOLDS):
        fit, held = [i for i in order if fold[i] != f and ok[i]], np.where((fold == f) & ok)[0]
        mu[held], sd[held] = s2.condition(kernels[f], X[fit], y[fit]).predict(X[held], return_std=True)
        lin[held] = LinearRegression().fit(X[fit], y[fit]).predict(X[held])
    return mu, sd, lin


def by_design(d):
    ids = d["design_id"].astype(int)
    return {i: np.where(ids == i)[0] for i in np.unique(ids)}


def hard_report(L, js, groups, label):
    """Where the worst slew condition falls, and how far the 5 frozen conditions are from it."""
    hard = [j for j, c in enumerate(GRID) if (c["corner"], c["temp"], c["vdd"]) in HARD_CONDITIONS]
    assert len(hard) == 5
    for g, S in groups.items():                           # S: (designs, 45) slew
        S = S[np.isfinite(S).all(1)]
        at, gap = S.argmin(1), np.clip((S[:, hard].min(1) - S.min(1)) / LIMIT, 0, 1)
        wrong = int(((S[:, hard].min(1) > LIMIT) & (S.min(1) <= LIMIT)).sum())
        n = np.bincount(at, minlength=45)
        js.setdefault("hard", {})[f"{label}/{g}"] = {"designs": len(S), "worst_in_set": int(np.isin(at, hard).sum()),
                                                     "mean_gap": float(gap.mean()), "max_gap": float(gap.max()), "pass5_fail45": wrong}
        L.append(f"   {label:9s}{g:12s}{len(S):4d}{np.isin(at, hard).sum():8d}{100 * gap.mean():11.2f}%{100 * gap.max():9.1f}%{wrong:8d}   "
                 + ", ".join(f"{cond_str(GRID[c])}{'*' if c in hard else ''} {n[c]}" for c in np.argsort(-n, kind='stable')[:3] if n[c]))


def grid45(d, v):
    return np.array([v[j[np.argsort(d["i"][j])]] for j in by_design(d).values() if len(j) == 45])


def apply():
    new = read_new()
    missing = [j[:2] for j in jobs() if (j[0], j[1]) not in new] if not os.path.exists(BACKUP) else []
    if missing:
        sys.exit(f"{len(missing)} rows still to run")
    if not os.path.exists(BACKUP):
        os.makedirs(BACKUP + ".tmp", exist_ok=True)
        for p in [dv.path_for(s) for s in SETS] + [s2.MODEL, CACHE]:
            shutil.copy2(p, BACKUP + ".tmp")
        os.rename(BACKUP + ".tmp", BACKUP)
    for s in SETS:                                        # always from the backup, so it can be repeated
        shutil.copy2(dv.path_for(s, BACKUP), dv.path_for(s))
    failed = {s: rewrite(s, new) for s in SETS}
    old_d, new_d = ({s: dv.load(s, p) for s in SETS} for p in (BACKUP, None))
    js = {"rows_now_bad_op": failed}
    L = ["Slew: steepest slope (Phase 4) against average 20-80% slope (Phase 5)",
         "The sealed test set was not opened and keeps the steepest-slope definition; slew has no gate.",
         f"Simulations to re-measure: {len(new)} (slew only)", "",
         "1. How the values change (rows ok under both)",
         f"   {'':12s}{'rows':>6s}{'bad_op now':>11s}{'median new/old':>16s}{'10th pct':>10s}{'above 10: old':>15s}{'new':>6s}{'lost':>6s}{'gained':>8s}"]
    for s in SETS:
        a, b = old_d[s][KEY], new_d[s][KEY]
        m = (old_d[s]["status"] == "ok") & (new_d[s]["status"] == "ok")
        q = b[m] / a[m]
        row = [int(m.sum()), failed[s], float(np.median(q)), float(np.percentile(q, 10)), int((a[m] > LIMIT).sum()), int((b[m] > LIMIT).sum()),
               int(((a[m] > LIMIT) & (b[m] <= LIMIT)).sum()), int(((a[m] <= LIMIT) & (b[m] > LIMIT)).sum())]
        js.setdefault("values", {})[s] = row
        L.append(f"   {s:12s}{row[0]:6d}{row[1]:11d}{row[2]:16.3f}{row[3]:10.3f}{row[4]:15d}{row[5]:6d}{row[6]:6d}{row[7]:8d}")

    # ---- cross-validation, same folds and tuning rows as cv_v2
    d0, d1 = old_d["train"], new_d["train"]
    X, n = s2.encode(d0), len(d0["i"])
    fold = np.random.default_rng(SEED).permutation(n) % FOLDS
    order = np.random.default_rng(SEED + 1).permutation(n)
    cache = joblib.load(os.path.join(BACKUP, "cv_kernels.joblib"))
    res = {}
    for label, d in (("before", d0), ("after", d1)):
        ok = d["status"] == "ok"
        y = np.full(n, np.nan)
        y[ok] = np.log10(d[KEY][ok])
        if label == "before":
            kern = [cache[(f, KEY)][0] for f in range(FOLDS)]
        else:
            subs = [[i for i in order if fold[i] != f and ok[i]][:s2.N_HYPER] for f in range(FOLDS)]
            tuned = s2.run_parallel(s2.tune, [(X[q], y[q]) for q in subs], n_jobs=4)
            kern = [k for k, _ in tuned]
            joblib.dump({**cache, **{(f, KEY): t for f, t in enumerate(tuned)}}, CACHE)
        res[label] = (ok, y, *cv(X, y, order, fold, ok, kern), [s2.noise_level(k) for k in kern])
    both = res["before"][0] & res["after"][0]
    L += ["", f"2. Slew GP, {FOLDS}-fold cross-validation on training rows (MAE in log10 V/us; 0.01 = 2.3%)",
          f"   {'':9s}{'all':>9s}{'filtered':>10s}{'unfiltered':>12s}{'near 10':>9s}{'(rows)':>8s}{'linear':>9s}{'bias near':>11s}{'in 1 sd':>9s}{'in 2 sd':>9s}{'noise':>18s}"]
    for label, (ok, y, mu, sd, lin, noise) in res.items():
        e = np.abs(mu - y)
        near = both & (np.abs(10 ** y / LIMIT - 1) <= NEAR)
        z = e[both] / sd[both]
        v = [float(e[both & m].mean()) for m in (both, d0["part"] == "filtered", d0["part"] == "unfiltered", near)]
        js.setdefault("cv", {})[label] = {"all": v[0], "filtered": v[1], "unfiltered": v[2], "near_limit": v[3], "near_rows": int(near.sum()),
                                          "linear": float(np.abs(lin - y)[both].mean()), "near_bias": float((mu - y)[near].mean()),
                                          "in1sd": float((z < 1).mean()), "in2sd": float((z < 2).mean()), "noise": noise}
        c = js["cv"][label]
        L.append(f"   {label:9s}{v[0]:9.4f}{v[1]:10.4f}{v[2]:12.4f}{v[3]:9.4f}{near.sum():8d}{c['linear']:9.4f}{c['near_bias']:+11.4f}"
                 f"{100 * c['in1sd']:8.1f}%{100 * c['in2sd']:8.1f}%{min(noise):10.1e}-{max(noise):.1e}")

    # ---- the final slew GP; the other 7 GPs and the classifier are copied unchanged
    saved = joblib.load(os.path.join(BACKUP, "model_v2.joblib"))
    old_model = s2.SurrogateV2(saved)
    ok, y = res["after"][0], res["after"][1]
    sub = [i for i in np.random.default_rng(4201).permutation(n) if ok[i]][:s2.N_HYPER]        # as in s2.fit
    k = s2.tune(X[sub], y[sub])[0]
    saved = {**saved, "kernels": {**saved["kernels"], KEY: k}, "tuned_noise": {**saved["tuned_noise"], KEY: s2.noise_level(k)},
             "y": {**saved["y"], KEY: y[ok]}, "X_for": {KEY: X[ok]}}
    joblib.dump(saved, s2.MODEL + ".tmp")
    os.replace(s2.MODEL + ".tmp", s2.MODEL)
    model = s2.SurrogateV2.load()
    probe = X[::50]
    same = all(np.array_equal(old_model.gps[q].predict(probe), model.gps[q].predict(probe)) for q in s2.KEYS if q != KEY)
    js["other_7_unchanged"] = same
    L += ["", f"3. Final model: slew GP refit on {int(ok.sum())} rows, noise {s2.noise_level(k):.1e}; the other 7 GPs give "
          + ("identical predictions" if same else "DIFFERENT PREDICTIONS"), "",
          "4. Predicted minus simulated WORST-CASE slew over 45 conditions, in V/us (above 0 = predicted too good)",
          f"   {'':9s}{'set':13s}{'designs':>8s}{'mean':>8s}{'90th pct':>10s}{'max':>8s}{'mean %':>9s}{'pred > 10, real <= 10':>24s}"]
    for label, m, D in (("before", old_model, old_d), ("after", model, new_d)):
        for s in ("worstcase", "margincheck"):
            p = 10 ** m.gps[KEY].predict(s2.encode(D[s]))
            a, b = grid45(D[s], p), grid45(D[s], np.where(D[s]["status"] == "ok", D[s][KEY], np.nan))
            g = np.isfinite(b).all(1)
            a, b = a[g].min(1), b[g].min(1)
            js.setdefault("worst_case", {})[f"{label}/{s}"] = {"n": len(a), "mean": float((a - b).mean()), "p90": float(np.percentile(a - b, 90)),
                                                              "too_good_at_10": int(((a > LIMIT) & (b <= LIMIT)).sum())}
            L.append(f"   {label:9s}{s:13s}{len(a):8d}{(a - b).mean():+8.2f}{np.percentile(a - b, 90):+10.2f}{(a - b).max():+8.2f}"
                     f"{100 * (a / b - 1).mean():+8.1f}%{((a > LIMIT) & (b <= LIMIT)).sum():16d}")

    # ---- hard conditions (frozen): is the worst slew condition still among them?
    from surrogate import hard_conditions as hc
    old_groups = {g: np.array([[d[c][1][KEY] for c in range(45)] for d in ds]) for g, ds in hc.load_groups().items()}
    old_groups["worstcase"] = grid45(old_d["worstcase"], old_d["worstcase"][KEY])
    near_old, near_new = old_groups["nearpass"].copy(), np.empty((24, 45))
    for j, i in enumerate(old_d["nearpass"]["i"].astype(int)):
        near_old[i // 45, i % 45] = old_d["nearpass"][KEY][j]
    old_groups["nearpass"], fin = near_old, np.empty((5, 45))
    for (s, i), (fall, rise) in new.items():
        if s in ("nearpass", "probe_near"):
            near_new[i // 45, i % 45] = ns.worst_slew(fall, rise)
        elif s == "finalists":
            fin[i // 45, i % 45] = ns.worst_slew(fall, rise)
    new_groups = {"worstcase": grid45(new_d["worstcase"], new_d["worstcase"][KEY]), "nearpass": near_new, "finalists": fin}
    for D, G in ((old_d, old_groups), (new_d, new_groups)):
        v = np.where(D["margincheck"]["status"] == "ok", D["margincheck"][KEY], np.nan)
        G["margincheck"] = grid45(D["margincheck"], v)
    L += ["", "5. The 5 hard conditions stay frozen. Worst slew condition of each design: is it one of them?",
          f"   {'':21s}{'n':>4s}{'in set':>8s}{'mean gap':>12s}{'max gap':>10s}{'missed':>8s}   most common worst conditions (* = in the set)"]
    hard_report(L, js, old_groups, "before")
    hard_report(L, js, new_groups, "after")
    L += ["   gap = worst slew at the 5 minus worst of all 45, in % of the 10 V/us limit (accepted up to 2% as a mean)",
          "   missed = designs above 10 V/us at the 5 conditions but not at all 45"]
    text = "\n".join(L)
    with open(OUT + ".txt", "w") as f:
        f.write(text + "\n")
    with open(OUT + ".json", "w") as f:
        json.dump(js, f, indent=1)
    print(text)


if __name__ == "__main__":
    {"run": run, "apply": apply}.get(sys.argv[1] if len(sys.argv) == 2 else "", lambda: sys.exit(__doc__))()
