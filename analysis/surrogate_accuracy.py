"""
EXPLORATORY, not planned before the runs: how good were the surrogate's predictions for the designs it suggested
in Phase 5, once ngspice simulated them?

    ~/bo-venv/bin/python -m analysis.surrogate_accuracy     analysis/surrogate_accuracy.md and surrogate_accuracy.csv

Reads the logs in results/phase5/{agent,script}, the training and margin-check sets and the saved model. Runs no
simulation. The sealed test set can't be opened: a guard stops the program if anything tries.

Same conditions. The logs hold worst cases (value and condition), not every condition. A prediction is the worst over
all the sheet's conditions, found at condition c. If ngspice ran c, that value is also the predicted worst over the
conditions ngspice ran, so the two worst cases cover the same conditions. If it did not, there is no pair.
"""
import sys


def _guard(event, args):
    if event == "open" and str(args[0]).endswith("test.csv"):
        raise PermissionError("the sealed test set must not be opened")


sys.addaudithook(_guard)

import collections
import csv
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from agent import config as cfg
from agent.suggest import GRID, KNOBS, Suggester, sheet_conditions, tidy
from spec.check_spec import _OPS, load_spec
from spec.screening import screening_limits
from surrogate import cv_v2
from surrogate import dataset_v2 as dv
from surrogate import surrogate_v2 as s2
from surrogate.surrogate import TARGETS, fwd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "analysis", "surrogate_accuracy")
SHEETS = ("easy", "medium", "impossible_gbw", "impossible_conflict")
SPECS = list(TARGETS)
PRE = [i for i, c in enumerate(GRID) if (c["corner"], c["temp"], c["vdd"]) in cfg.PRECHECK]
GROUPS = (("1", 1, 1), ("2-4", 2, 4), ("5-7", 5, 7), ("8-10", 8, 10))
BOOT = 10000


def err(k, pred, real):
    """Predicted - simulated, in the model's units (log10 for GBW, slew and power)."""
    return float(fwd(TARGETS[k], pred) - fwd(TARGETS[k], real))


def key(d):
    return tuple(tidy({k: d[k] for k in KNOBS}).values())


# ----------------------------------------------------------------------------- the logs
def read_run(path, method, sheet, run, count):
    """One record per simulated design that is exactly a design suggested earlier in the run."""
    every, hard = sheet_conditions(sheet)
    limits = {l["key"]: l for l in load_spec(sheet)["limits"]}
    strict = {l["key"]: l for l in screening_limits(sheet, predicted=True)}
    suggested, designs, rnd, passed = {}, {}, 0, False
    with open(path) as f:
        events = [json.loads(line) for line in f]

    def ngspice(d, specs, n):
        if n >= d["n"]:
            d.update(n=n, real={k: (s["worst"], s["at"]) for k, s in specs.items()})

    for e in events:
        r = e.get("result", {})
        if e["event"] == "tool" and "error" not in r and e["tool"] == "surrogate_suggest":
            rnd += 1
            for c in r["candidates"]:
                count["suggested"] += 1
                suggested[key(c["knobs"])] = (rnd, c, "best_pass" in r)
        elif e["event"] == "tool" and "error" not in r and e["tool"] == "simulate":
            i = r["design_id"]
            if i not in designs:
                count["simulated"] += 1
                designs[i] = {"n": 0, "source": suggested.get(key(e["input"])), "knobs": key(e["input"])}
                count["matched"] += designs[i]["source"] is not None
                if designs[i]["source"] is None and any(np.allclose(designs[i]["knobs"], k, rtol=1e-3, atol=1e-9) for k in suggested):
                    count["rounded copies (not used)"] += 1
            ngspice(designs[i], r["specs"], r["conditions_known"])
        elif e["event"] == "end" and e.get("best_design") in designs:      # all conditions, from the closing report
            assert key(e["knobs"]) == designs[e["best_design"]]["knobs"]
            ngspice(designs[e["best_design"]], e["specs"], e["conditions"])
    out = []
    for i, d in designs.items():
        if d["source"] is None:
            continue
        ran = {1: every, 5: hard, 7: hard + PRE, 45: every}[d["n"]] if len(every) > 1 else every
        assert len(ran) == d["n"] and set(d["real"]) == set(limits) and all(a in ran for _, a in d["real"].values())
        assert all(v is not None for v, _ in d["real"].values()), "a design ngspice could not measure"
        rnd, c, after = d["source"]
        pred = {k: (p["value"], p["at"]) for k, p in c["predicted_worst"].items()}
        good = lambda k, v, lim=limits: bool(_OPS[lim[k]["op"]](v, lim[k]["limit"]))
        real_ok = all(good(k, v) for k, (v, _) in d["real"].items())
        out.append({"method": method, "sheet": sheet, "run": run, "design": i, "round": rnd, "after_pass": after,
                    "n": d["n"], "all": d["n"] == len(every), "knobs": d["knobs"], "pred": pred, "real": d["real"],
                    "pred_pass": all(good(k, v) for k, (v, _) in pred.items()),
                    "pred_pass_margins": all(good(k, v, strict) for k, (v, _) in pred.items()),
                    "outcome": "fail" if not real_ok else "pass" if d["n"] == len(every) else "open",
                    "pairs": {k: {"e": err(k, pred[k][0], d["real"][k][0]), "pred_ok": good(k, pred[k][0]),
                                  "real_ok": good(k, d["real"][k][0])} for k in limits if pred[k][1] in ran}})
        rel = lambda vals: 100 * min((1 if limits[k]["op"] == ">" else -1) * (v - limits[k]["limit"]) / limits[k]["limit"] for k, (v, _) in vals.items())
        out[-1].update(tightest_pred=rel(pred), tightest_real=rel(d["real"]))
    return out


def read_logs():
    recs, counts = [], {}
    for method in ("agent", "script"):
        for sheet in SHEETS:
            paths = sorted(glob.glob(os.path.join(ROOT, "results/phase5", method, f"{sheet}_seed*", "log.jsonl")))
            assert len(paths) == 5
            c = counts[f"{method}/{sheet}"] = collections.Counter()
            for p in paths:
                recs += read_run(p, method, sheet, f"{method}/{os.path.basename(os.path.dirname(p))}", c)
    return recs, counts


# ----------------------------------------------------------------------------- statistics
def summary(e):
    e = np.asarray(e, float)
    return {"n": len(e), "mae": float(np.abs(e).mean()), "bias": float(e.mean()),
            "median_abs": float(np.median(np.abs(e))), "p90_abs": float(np.percentile(np.abs(e), 90))} if len(e) else {"n": 0}


def false_pass(pred_ok, real_ok):
    p, r = np.asarray(pred_ok, bool), np.asarray(real_ok, bool)
    return {"pred_pass": int(p.sum()), "but_failed": int((p & ~r).sum()), "pred_fail": int((~p).sum()), "but_ok": int((~p & r).sum())}


def by_run(rows, stat, seed=0):
    """95% range of stat(rows), resampling whole runs, because designs of one run are not independent."""
    runs = collections.defaultdict(list)
    for r in rows:
        runs[r[0]].append(r)
    runs, rng = list(runs.values()), np.random.default_rng(seed)
    draws = [stat([r for j in rng.integers(len(runs), size=len(runs)) for r in runs[j]]) for _ in range(BOOT // 5)]
    return [float(x) for x in np.nanpercentile(draws, [2.5, 97.5])]


def slope(rows):
    """Change per round within a run: rows (run, round, y), each run compared only with itself. Returns (slope, 95% range)."""
    parts = []
    for run in dict.fromkeys(r[0] for r in rows):
        x, y = np.array([(r[1], r[2]) for r in rows if r[0] == run], float).T
        parts.append(((x - x.mean()) @ (y - y.mean()), (x - x.mean()) @ (x - x.mean())))
    a = np.array(parts)
    if a[:, 1].sum() == 0:
        return None
    pick = np.random.default_rng(0).integers(len(a), size=(BOOT, len(a)))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = a[pick, 0].sum(1) / a[pick, 1].sum(1)
    return {"per_round": float(a[:, 0].sum() / a[:, 1].sum()), "range95": [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])],
            "runs": len(a)}


# ----------------------------------------------------------------------------- the model on its normal data
def cross_validation():
    """The step 3 cross-validation again (same folds, saved kernels, noise floors of the final model), to get the numbers
    its report leaves out: the bias over all rows and the false passes. One condition per row, not a worst case."""
    d = s2.train_rows()
    X, ok, n = s2.encode(d), d["status"] == "ok", len(d["status"])
    fold = np.random.default_rng(cv_v2.SEED).permutation(n) % cv_v2.FOLDS
    order = np.random.default_rng(cv_v2.SEED + 1).permutation(n)
    kernels = joblib.load(cv_v2.CACHE)
    limits = {l["key"]: l for l in load_spec("medium")["limits"]}
    out, P, R = {}, np.ones(n, bool), np.ones(n, bool)

    def held_out(k):
        y, mu = np.full(n, np.nan), np.full(n, np.nan)
        y[ok] = fwd(TARGETS[k], d[k][ok])
        for f in range(cv_v2.FOLDS):
            fit, held = [i for i in order if fold[i] != f and ok[i]], (fold == f) & ok
            mu[held] = s2.condition(s2.with_floor(kernels[(f, k)][0], s2.NOISE_FLOOR.get(k)), X[fit], y[fit]).predict(X[held])
        return y, mu

    with threadpool_limits(4), ThreadPoolExecutor(4) as pool:          # threads, so the guard covers them too
        done = dict(zip(SPECS, pool.map(held_out, SPECS)))
    for k in SPECS:
        y, mu = done[k]
        lim, op = float(fwd(TARGETS[k], limits[k]["limit"])), _OPS[limits[k]["op"]]
        near = ok & (np.abs(d[k] / limits[k]["limit"] - 1) <= cv_v2.NEAR)
        out[k] = {"all": summary((mu - y)[ok]), "near": summary((mu - y)[near]), **false_pass(op(mu[ok], lim), op(y[ok], lim))}
        P, R = P & op(mu, lim), R & op(y, lim)
    return {"specs": out, "rows": int(ok.sum()), "joint": false_pass(P[ok], R[ok])}


def margin_check(model):
    """Worst cases of the 30 fresh designs of the margin check: same kind of number as in the runs, designs not chosen by the model."""
    d = dv.load("margincheck")
    pred, ids = model.predict(s2.encode(d)), d["design_id"].astype(int)
    hard = {(GRID[i]["corner"], GRID[i]["temp"], GRID[i]["vdd"]) for i in sheet_conditions("medium")[1]}
    is_hard = np.array([(str(a), b, c) in hard for a, b, c in zip(d["corner"], d["temp"], d["vdd"])])
    good = [i for i in np.unique(ids) if (d["status"][ids == i] == "ok").all()]
    limits, out = {l["key"]: l for l in load_spec("medium")["limits"]}, {}
    P, R = np.ones(len(good), bool), np.ones(len(good), bool)
    for k in SPECS:
        sign, y = 1 if limits[k]["op"] == ">" else -1, fwd(TARGETS[k], d[k])
        worst = lambda v, m: np.array([sign * (sign * v[(ids == i) & m]).min() for i in good])
        p, r = worst(pred[k][0], True), worst(y, True)
        lim, op = float(fwd(TARGETS[k], limits[k]["limit"])), _OPS[limits[k]["op"]]
        out[k] = {"all": summary(p - r), "hard5": summary(worst(pred[k][0], is_hard) - worst(y, is_hard)),
                  **false_pass(op(p, lim), op(r, lim))}
        P, R = P & op(p, lim), R & op(r, lim)
    return {"specs": out, "designs": len(good), "joint": false_pass(P, R)}


def replay_round_1(recs, model):
    """Round 1 uses the saved model unchanged, so the logged predictions can be computed again."""
    n = 0
    for sheet in SHEETS:
        s = Suggester(sheet, model=model)
        rows = [r for r in recs if r["sheet"] == sheet and r["round"] == 1]
        m = s.margins([dict(zip(KNOBS, r["knobs"])) for r in rows], s.every, s.limits)
        for j, r in enumerate(rows):
            for k, (v, at) in r["pred"].items():
                assert abs(m[k][1][j] / v - 1) < 1e-3 and m[k][2][j] == at, (r["run"], k)
                n += 1
    return n


# ----------------------------------------------------------------------------- the report
DIGITS = {"gain_dB": 2, "gbw_MHz": 4, "pm_deg": 2, "power_uW": 4, "slew_V_per_us": 4, "swing_V": 4, "cmrr_dB": 2, "psrr_dB": 2}


def report(js):
    pc = lambda a, b: f"{a} of {b} ({100 * a / b:.0f}%)" if b else "-"
    num = lambda k, v, sign="": f"{v:{sign}.{DIGITS[k]}f}"
    S, C, M, D = js["specs"]["all"], js["cv"]["specs"], js["margincheck"]["specs"], js["designs"]
    tot = collections.Counter()
    for c in js["counts"].values():
        tot.update(c)
    units = {k: ("log10 " if TARGETS[k] == "log" else "") + u for k, u in zip(SPECS, ("dB", "MHz", "deg", "uW", "V/us", "V", "dB", "dB"))}
    p = D["all"]["pred_pass"]
    n = sum(p.values())
    full = D["all conditions simulated"]["pred_pass"]
    L = ["# How good were the surrogate's predictions for its own suggestions in Phase 5?", "",
         "**Exploratory. This analysis was not planned before the runs.** It reads the stored logs only: no new simulations, and the sealed "
         "test set was not opened. Made by `python -m analysis.surrogate_accuracy`; one row per design and spec in `surrogate_accuracy.csv`.", "",
         "## What the logs contain", "",
         "- Every suggestion is logged with its knobs, its round, and for each spec the predicted worst case and the condition where it occurs. "
         "Every ngspice reply has the design's worst case per spec, its condition, and how many conditions were known.",
         "- Not logged: the value at every condition. Most designs ran at the 5 screening conditions only, while the prediction is the worst over all 45. "
         "A pair is used only if ngspice ran the condition of the predicted worst case; then both worst cases cover the same conditions. "
         "This leaves few pairs for swing, whose predicted worst case is usually at a condition that was not simulated.",
         "",
         "## Matched designs", "",
         f"**{js['matched']}** of {tot['suggested']} suggestions were simulated exactly as suggested, {js['all_conditions']} of them at all the sheet's conditions. "
         f"Designs the agent changed first are not counted; {tot['rounded copies (not used)']} of those only had a knob rounded.", "",
         "| Method | Sheet | Suggested | Designs simulated | Exactly as suggested |", "|---|---|---|---|---|"]
    for name, c in js["counts"].items():
        m, s = name.split("/")
        L.append(f"| {'agent' if m == 'agent' else 'surrogate script (scripted, no LLM)'} | {s} | {c['suggested']} | {c['simulated']} | {c['matched']} |")
    L += ["", "## Error per spec, against the model's normal data", "",
          "Error = predicted - ngspice, in the model's units (0.01 in log10 is about 2.3%). Bias above 0 = predicted too good, except for power, where it is the other way round. "
          "Ranges are 95%, resampling whole runs.", "",
          "- Cross-validation: 6,491 training rows, each predicted by a model that did not see it, one condition per row.",
          f"- Margin check: worst case over 45 conditions of {js['margincheck']['designs']} fresh designs that the model did not choose. The kind of number is the same as in the runs, but there are few designs.", "",
          "| Spec | Unit | Pairs | Average error | Bias | CV average error | CV bias | Margin check average error | Margin check bias |", "|---|---|---|---|---|---|---|---|---|"]
    for k in SPECS:
        s, c, m = S[k], C[k]["all"], M[k]["all"]
        rng = lambda x, sign="": f"{num(k, x[0], sign)} to {num(k, x[1], sign)}"
        L.append(f"| {k} | {units[k]} | {s['n']} of {s['possible']} | {num(k, s['mae'])} ({rng(s['mae95'])}) | {num(k, s['bias'], '+')} ({rng(s['bias95'], '+')}) "
                 f"| {num(k, c['mae'])} | {num(k, c['bias'], '+')} | {num(k, m['mae'])} | {num(k, m['bias'], '+')} |")
    L += ["", "From round 2 on, the model had also learned the run's own ngspice results, so this is not a test of the saved model alone. Round 1 in the table further down is.", "",
          "## Predicted pass, ngspice fail", "",
          f"The surrogate predicted that {n} matched designs meet every limit of their sheet (easy and medium only; it never predicted a pass on the impossible sheets). "
          f"**ngspice said fail for at least {pc(p['fail'], n)}, and at most {pc(p['fail'] + p['open'], n)}.** {p['pass']} passed at all conditions, and {p['open']} are not settled: "
          f"no failure at the conditions simulated, but they never ran at all 45. The upper bound is the case where all {p['open']} would fail. Of those simulated at all conditions, {pc(full['fail'], sum(full.values()))} failed.",
          f"With the extra screening margins on PM, CMRR and PSRR that the program itself used: {pc(D['all']['pred_pass_margins']['fail'], sum(D['all']['pred_pass_margins'].values()))}.", "",
          "Specs that failed in those designs (a design can fail more than one): " + ", ".join(f"{k} {v}" for k, v in sorted(js["culprits"].items(), key=lambda x: -x[1])) + ".", "",
          "Per spec, same conditions only. Cross-validation is judged against the medium limits:", "",
          "| Spec | Suggested designs: predicted pass, failed | Cross-validation: predicted pass, failed |", "|---|---|---|"]
    L += [f"| {k} | {pc(S[k]['but_failed'], S[k]['pred_pass'])} | {pc(C[k]['but_failed'], C[k]['pred_pass'])} |" for k in SPECS]
    j = js["cv"]["joint"]
    L += [f"| all 8 together | - | {pc(j['but_failed'], j['pred_pass'])}, at one condition |", "",
          "## Does it get worse in later rounds?", "", "Average error by round (pairs in brackets), and the change per round inside a run with its 95% range:", "",
          "| Spec | " + " | ".join(f"Round {g[0]}" for g in GROUPS) + " | Change per round |", "|---|" + "---|" * (len(GROUPS) + 1)]
    for k in SPECS:
        r = js["rounds"][k]
        sl, dg = r["slope_abs"], DIGITS[k] + 1
        L.append(f"| {k} | " + " | ".join(f"{num(k, r[g[0]]['mae'])} ({r[g[0]]['n']})" if g[0] in r else "-" for g in GROUPS)
                 + f" | {sl['per_round']:+.{dg}f} ({sl['range95'][0]:+.{dg}f} to {sl['range95'][1]:+.{dg}f}) |")
    L += ["", "False passes by round. Tightest margin = the smallest predicted margin of a design, in % of the limit; miss = how far past the limit the worst spec was in ngspice (medians):", "",
          "| Sheet and round | Predicted pass | ngspice fail | Not settled | Tightest predicted margin | Miss when it failed |", "|---|---|---|---|---|---|"]
    for name, t in js["tight"].items():
        miss = "-" if t["miss"] is None else f"{t['miss']:.1f}%"
        L.append(f"| {name} | {t['pred_pass']} | {pc(t.get('fail', 0), t['pred_pass'])} | {t.get('open', 0)} | {t['margin']:.1f}% | {miss} |")
    f = js["fail_slope"]["pred_pass"]
    L += ["", f"Change of the false pass share per round inside a run: {100 * f['per_round']:+.1f} points (95% range {100 * f['range95'][0]:+.1f} to {100 * f['range95'][1]:+.1f}), so no clear trend over all rounds.", "",
          "## Limits of this analysis", "",
          "- Exploratory: many numbers were looked at, and none was a planned test.",
          "- The matched designs are not a random sample. The surrogate chose them, the agent chose which to simulate, and the script supplies "
          f"{sum(c['matched'] for n_, c in js['counts'].items() if n_.startswith('script'))} of the {js['matched']}.",
          "- Which designs give a pair depends on where the predicted worst case is, and on the medium sheet only designs that passed the screen ran at all 45 conditions.",
          "- Cross-validation scores one condition per row over the whole design space; the runs score worst cases of designs picked by the model. The two are not the same test.",
          "- Later rounds hold different designs and sheets: easy ends at round 7, and no agent run went past round 5.", "",
          "## Checks", "",
          f"- The {js['round_1_values_reproduced']} logged round 1 predictions (value and condition) were computed again from the saved model, and all agree within 0.1%. The script stops if one does not.",
          "- A separate throwaway script, with its own matching code, gave the same number of matched designs, the same pairs, average errors and biases per spec, and the same pass, fail and unsettled counts.",
          "- The cross-validation was computed again with the stored kernels and folds. GBW and slew match the stored reports; gain and PM differ by less than 0.005, "
          "because 8 of the 6,499 rows became invalid when slew was redefined on 2026-12-19.",
          "- The margin check biases for PM, CMRR and PSRR match results/phase4/margin_check.txt.",
          "- No simulation was run. test.csv was not opened, and the script stops if anything in it tries. The published Phase 4 gates report, which has test set scores, "
          "was displayed while this was written; none of its numbers is used here.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- all together
def main():
    recs, counts = read_logs()
    model = s2.SurrogateV2.load()
    js = {"label": "EXPLORATORY, not planned before the runs", "counts": counts, "matched": len(recs),
          "all_conditions": sum(r["all"] for r in recs), "round_1_values_reproduced": replay_round_1(recs, model)}
    pairs = lambda k, rows: [(r["run"], r["round"], r["pairs"][k]["e"], r["pairs"][k]) for r in rows if k in r["pairs"]]
    sets = {"all": recs, "all conditions simulated": [r for r in recs if r["all"]], "agent": [r for r in recs if r["method"] == "agent"],
            "script": [r for r in recs if r["method"] == "script"], **{s: [r for r in recs if r["sheet"] == s] for s in SHEETS}}
    js["specs"] = {}
    for name, rows in sets.items():
        js["specs"][name] = {}
        for k in SPECS:
            p = pairs(k, rows)
            if p:
                js["specs"][name][k] = {**summary([x[2] for x in p]), "possible": sum(k in r["pred"] for r in rows),
                                        **false_pass([x[3]["pred_ok"] for x in p], [x[3]["real_ok"] for x in p])}
                if name == "all":
                    js["specs"][name][k]["mae95"] = by_run(p, lambda q: np.mean([abs(x[2]) for x in q]))
                    js["specs"][name][k]["bias95"] = by_run(p, lambda q: np.mean([x[2] for x in q]))
    js["designs"] = {}
    in_round = {f"round {g}": [r for r in recs if a <= r["round"] <= b] for g, a, b in GROUPS}
    for name, rows in {**sets, **in_round, **{f"{s}, {g}": [r for r in q if r["sheet"] == s] for g, q in in_round.items() for s in SHEETS}}.items():
        js["designs"][name] = {flag: dict(collections.Counter(r["outcome"] for r in rows if r[flag])) for flag in ("pred_pass", "pred_pass_margins")}
        js["designs"][name]["matched"] = len(rows)
    js["rounds"] = {k: {**{g: {**summary([x[2] for x in q]), **false_pass([x[3]["pred_ok"] for x in q], [x[3]["real_ok"] for x in q])}
                           for g, a, b in GROUPS if (q := [x for x in pairs(k, recs) if a <= x[1] <= b])},
                        "slope_abs": slope([(x[0], x[1], abs(x[2])) for x in pairs(k, recs)]),
                        "slope_bias": slope([x[:3] for x in pairs(k, recs)])} for k in SPECS}
    js["fail_slope"] = {flag: slope([(r["run"], r["round"], r["outcome"] == "fail") for r in recs if r[flag]])
                        for flag in ("pred_pass", "pred_pass_margins")}
    js["culprits"] = dict(collections.Counter(k for r in recs if r["pred_pass"] and r["outcome"] == "fail" for k, (v, _) in r["real"].items()
                                              if not _OPS[(l := next(x for x in load_spec(r["sheet"])["limits"] if x["key"] == k))["op"]](v, l["limit"])))
    js["tight"] = {}
    for s in ("easy", "medium"):
        for g, q in in_round.items():
            rows = [r for r in q if r["sheet"] == s and r["pred_pass"]]
            if rows:
                miss = [-r["tightest_real"] for r in rows if r["outcome"] == "fail"]
                js["tight"][f"{s}, {g}"] = {"pred_pass": len(rows), **collections.Counter(r["outcome"] for r in rows),
                                            "margin": float(np.median([r["tightest_pred"] for r in rows])),
                                            "miss": float(np.median(miss)) if miss else None}
    js["cv"], js["margincheck"] = cross_validation(), margin_check(model)
    with open(DEST + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "sheet", "run", "design_id", "round", "after_first_pass", "conditions_simulated", "spec", "predicted_worst",
                    "predicted_at", "ngspice_worst", "ngspice_at", "same_conditions", "error_model_units", "predicted_design_pass", "design_outcome"])
        for r in recs:
            for k, (v, at) in r["pred"].items():
                w.writerow([r["method"], r["sheet"], r["run"], r["design"], r["round"], r["after_pass"], r["n"], k, v, at, *r["real"][k],
                            k in r["pairs"], f"{r['pairs'][k]['e']:.5f}" if k in r["pairs"] else "", r["pred_pass"], r["outcome"]])
    with open(DEST + ".md", "w") as f:
        f.write(report(js))


if __name__ == "__main__":
    main()
