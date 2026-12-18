"""
Surrogate-only optimizer (Phase 3, step 3.3), plus the comparison with random search.

One run, budget B simulations (one ngspice run at one condition = one simulation):
  repeat until the budget is used:
    1. candidates: 20,000 random designs over the whole box (same sampling as the dataset)
       + 5,000 small changes to the best real design so far (none in round 1)
    2. screen with the surrogate over the sheet's conditions:
         lowest P(valid) over the conditions > p_valid_min (0.9)
         every spec's pessimistic worst case meets its limit (k = 1:
         mean - k*sd for '>' specs, mean + k*sd for '<' specs, in the GP's units)
         once a PASS exists: pessimistic objective below the best verified PASS
    3. pick a batch (5): lowest pessimistic objective, skipping near-duplicates of each other
       and of designs already simulated. Nothing survives -> the valid candidates closest to
       passing (largest smallest relative margin).
    4. simulate the batch at ALL the sheet's conditions and judge with check_spec
       (bench.runlog.evaluate_designs). PASS comes only from here.
    5. add the real results (bad_op too) to this run's data; refit every GP with fixed
       hyperparameters and the classifier (Surrogate.update).
Each run loads a fresh copy of the saved model and training data: runs share nothing.

Run:  python3 -m surrogate.optimize --sheet easy --runs 5 --random-runs 20
Out:  results/phase3/optimizer/{surrogate,random}_seed<N>.json, summary.txt, summary.json
"""
import argparse
import json
import os
import re
import time

import numpy as np

from bench import random_search
from bench.runlog import best_entry, evaluate_designs, make_record, sims_per_design
from sim import ngspice_sim as ns
from spec.check_spec import cond_str, conditions_for, load_spec
from surrogate import dataset
from surrogate.cv import RESULTS_DIR
from surrogate.dataset import BOX, RZ_MAX_K, designs_from_unit
from surrogate.surrogate import MODEL_DIR, Surrogate

OUT_DIR = os.path.join(RESULTS_DIR, "optimizer")
N_GLOBAL, N_LOCAL = 20000, 5000
LOCAL_SIGMA = 0.05        # local moves: std of the step in the 0-1 (log) size coordinates
LOCAL_RZ_SIGMA_K = 0.5    # local moves: std of the Rz step, kOhm
LOCAL_RZ_OFF = 0.15       # local moves: chance to switch Rz off (or on, if it was off)
MIN_DIST = 0.02           # picks closer than this (0-1 coordinates) count as duplicates
KNOWN = [3.27, 0.429, 17.3, 55.4, 0.633, 0.0]      # the Phase 0 design
PHASE5_NOTE = ("Phase 5 note: on the medium sheet one full check is 45 simulations (45 "
               "conditions), so a 60-simulation budget would allow only one full check. Decide "
               "the budget unit (simulations vs full checks) before Phase 5.")


def knob_unit(designs):
    """Designs -> (n, 6) coordinates in [0, 1]: log-scaled sizes over BOX, Rz / RZ_MAX_K."""
    sz = [ns.as_sizes(d) for d in designs]
    cols = [[(np.log(s[k]) - np.log(lo)) / (np.log(hi) - np.log(lo)) for s in sz]
            for k, (lo, hi) in BOX.items()]
    cols.append([s["Rz"] / RZ_MAX_K for s in sz])
    return np.array(cols).T.reshape(len(sz), 6)


def designs_from_knob_unit(v):
    out = []
    for row in v:
        d = {k: float(np.exp(np.log(lo) + row[j] * (np.log(hi) - np.log(lo))))
             for j, (k, (lo, hi)) in enumerate(BOX.items())}
        d["Rz"] = float(row[5] * RZ_MAX_K)
        out.append(d)
    return out


class SurrogateOptimizer:
    def __init__(self, sheet="easy", budget=60, batch=5, k=1.0, p_valid_min=0.9, seed=101,
                 model=None, train_data=None, simulate=ns.simulate, verbose=True):
        self.sheet, self.spec = sheet, load_spec(sheet)
        self.budget, self.batch, self.k, self.p_valid_min, self.seed = budget, batch, k, p_valid_min, seed
        self.model = model if model is not None else Surrogate.load(os.path.join(MODEL_DIR, "surrogate_A.joblib"))
        src = train_data if train_data is not None else dataset.load("train")
        self.data = {c: np.array(v, copy=True) for c, v in src.items()}   # this run's own copy
        self.simulate, self.verbose = simulate, verbose
        self.rng = np.random.default_rng(seed)
        self.entries, self.tried = [], np.zeros((0, 6))
        self.timing = {"screen_s": 0.0, "simulate_s": 0.0, "update_s": 0.0}
        self.rounds = []
        self.stopped_early = None       # reason, if a run ends before its budget

    # ---- candidates and screening
    def _candidates(self):
        designs = designs_from_unit(self.rng.random((N_GLOBAL, 6)))
        best = best_entry(self.entries)
        if best is not None:
            base = knob_unit([best["sizes"]])[0]
            v = np.repeat(base[None, :], N_LOCAL, 0)
            v[:, :5] = np.clip(v[:, :5] + self.rng.normal(0, LOCAL_SIGMA, (N_LOCAL, 5)), 0, 1)
            rz = np.clip(base[5] * RZ_MAX_K + self.rng.normal(0, LOCAL_RZ_SIGMA_K, N_LOCAL), 0, RZ_MAX_K)
            flip = self.rng.random(N_LOCAL) < LOCAL_RZ_OFF
            rz[flip] = 0.0 if base[5] > 0 else self.rng.uniform(0, RZ_MAX_K, flip.sum())
            v[:, 5] = rz / RZ_MAX_K
            designs += designs_from_knob_unit(v)
        return designs

    def suggest(self, n):
        """n screened designs, each with the surrogate's pessimistic worst-case prediction.
        Also the Phase 4 agent's surrogate_suggest tool."""
        cands = self._candidates()
        w = self.model.predict_worst_case(cands, self.sheet, k=self.k)
        lims = self.spec["limits"]
        pv = np.array([x["p_valid_min"] for x in w])
        rel = np.array([min(x["specs"][l["key"]]["margin"] / (abs(l["limit"]) or 1.0) for l in lims) for x in w])
        goal = self.spec["goal"]
        obj = np.array([x["objective"]["value"] for x in w]) if goal else np.zeros(len(w))
        sign = 1.0 if not goal or goal["direction"] == "minimize" else -1.0
        valid = pv > self.p_valid_min
        predicted_pass = valid & (rel > 0)
        best = best_entry(self.entries)
        have_pass = best is not None and best["verdict"] == "PASS" and best["objective"] is not None
        improves = predicted_pass & (sign * obj < sign * best["objective"]) if have_pass else predicted_pass
        idx = np.arange(len(w))
        # one ordered list over all tiers; a batch is filled from the top, skipping duplicates
        tiers = [("predicted pass", improves, sign * obj),               # predicted to beat the best PASS
                 ("no predicted improvement", predicted_pass & ~improves, sign * obj),
                 ("closest to passing", valid & ~predicted_pass, -rel),
                 ("most likely valid", ~valid, -pv)]
        order = [(name, i) for name, m, key in tiers for i in idx[m][np.argsort(key[m], kind="stable")]]
        U = knob_unit(cands)
        taken = np.array(self.tried).reshape(-1, 6)
        picks = []
        for name, i in order:
            if len(picks) == n:
                break
            if len(taken) and np.min(np.linalg.norm(taken - U[i], axis=1)) < MIN_DIST:
                continue
            picks.append((name, i))
            taken = np.vstack([taken, U[i]])
        out = [{"sizes": cands[i], "tier": name, "predicted": w[i], "predicted_pass": bool(predicted_pass[i]),
                "predicted_rel_margin": float(rel[i]), "p_valid": float(pv[i])} for name, i in picks]
        mode = out[0]["tier"] if out else "none"          # the best tier used this round
        return out, mode

    # ---- the loop
    def _append(self, results):
        rows = [dataset._row(-1, -1, r) for r in results]
        for c in dataset.COLUMNS:
            is_text = self.data[c].dtype.kind == "U"
            new = np.array([str(row.get(c, "")) if is_text else float(row.get(c, np.nan))
                            for row in rows])
            self.data[c] = np.concatenate([self.data[c], new])

    def run(self):
        t0 = time.time()
        per = sims_per_design(self.sheet)
        used = sum(e["n_sims"] for e in self.entries)   # designs given in advance count too
        while True:
            n = min(self.batch, (self.budget - used) // per)
            if n <= 0:
                break
            t = time.time()
            picks, mode = self.suggest(n)
            self.timing["screen_s"] += time.time() - t
            if not picks:
                self.stopped_early = (f"no non-duplicate candidate in a pool of {N_GLOBAL + N_LOCAL} "
                                      f"after {used} of {self.budget} simulations")
                break
            t = time.time()
            entries, results = evaluate_designs([p["sizes"] for p in picks], self.sheet, simulate=self.simulate)
            self.timing["simulate_s"] += time.time() - t
            for p, e in zip(picks, entries):
                e.update(round=len(self.rounds), predicted_pass=p["predicted_pass"],
                         predicted_rel_margin=p["predicted_rel_margin"], p_valid=p["p_valid"])
            used += sum(e["n_sims"] for e in entries)
            self.entries += entries
            self.tried = np.vstack([self.tried, knob_unit([p["sizes"] for p in picks])])
            t = time.time()
            self._append(results)
            self.model.update(self.data)
            self.timing["update_s"] += time.time() - t
            per_tier = {}
            for p in picks:
                per_tier[p["tier"]] = per_tier.get(p["tier"], 0) + 1
            self.rounds.append({"mode": mode, "n": len(picks), "picks_per_tier": per_tier,
                                "verdicts": [e["verdict"] for e in entries]})
            if self.verbose:
                b = best_entry(self.entries)
                print(f"  [seed {self.seed}] round {len(self.rounds):2d} {self.rounds[-1]['picks_per_tier']}: sims {used}/{self.budget}, "
                      f"verdicts {[e['verdict'][0] for e in entries]}, best "
                      f"{b['verdict']} {b['objective'] if b['objective'] is None else round(b['objective'], 1)}",
                      flush=True)
        pp = [e for e in self.entries if e.get("predicted_pass")]
        extra = {"stopped_early": self.stopped_early, "k": self.k, "p_valid_min": self.p_valid_min, "batch": self.batch,
                 "rounds": self.rounds, "timing": self.timing,
                 "predicted_pass_designs": len(pp),
                 "predicted_pass_really_passed": sum(e["verdict"] == "PASS" for e in pp)}
        rec = make_record("surrogate", self.sheet, self.seed, self.budget, self.entries,
                          time.time() - t0, extra)
        for h, e in zip(rec["history"], self.entries):
            h.update(round=e["round"], predicted_pass=e["predicted_pass"],
                     predicted_rel_margin=e["predicted_rel_margin"])
        return rec


# ----------------------------------------------------------------------------- comparison
def training_references(sheet):
    """Lowest objective among training rows that meet every limit of the sheet: at any of the
    45 conditions, and only at the sheet's own conditions."""
    sp, d = load_spec(sheet), dataset.load("train")
    ok = d["status"] == "ok"
    for l in sp["limits"]:
        v, lim = d[l["key"]], l["limit"]
        ok &= {">": v > lim, ">=": v >= lim, "<": v < lim, "<=": v <= lim}[l["op"]]
    keys = {(c["corner"], c["temp"], c["vdd"]) for c in conditions_for(sheet)}
    own = np.array([(c, t, v) in keys for c, t, v in zip(d["corner"], d["temp"], d["vdd"])])
    g = sp["goal"]["key"] if sp["goal"] else "power_uW"
    def best(m):
        return (float(d[g][m].min()), int(m.sum())) if m.any() else (None, 0)
    rows_own = int(own.sum())
    return {"any_condition": best(ok), "own_conditions": best(ok & own),
            "own_condition_rows": rows_own, "n_rows": int(len(ok))}


def offline_cost():
    info = json.load(open(os.path.join(RESULTS_DIR, "train_info.json")))
    gen_s = None
    log = os.path.join(dataset.DATA_DIR, "generate.log")
    if os.path.exists(log):
        last = {}
        for line in open(log):
            m = re.match(r"\[(\w+)\] \d+/\d+\s+(\d+) s elapsed", line)
            if m:
                last[m.group(1)] = int(m.group(2))
        gen_s = sum(last.values()) or None
    n = sum(dataset.SETS[s][1] * (45 if dataset.SETS[s][0] == "full_pvt" else 1)
            for s in ("train", "test", "worstcase"))
    return {"simulations": n, "data_wall_s": gen_s, "fit_wall_s": info["wall_s"]}


def summarize(sur, rnd, sheet, known_power):
    def stats(recs):
        p = [r for r in recs if r["passed"]]
        fp = [r["sims_to_first_pass"] for r in p]
        best = [r["best_objective"] for r in p]
        return {"runs": len(recs), "passed": len(p),
                "sims_to_first_pass": fp, "median_sims_to_first_pass": float(np.median(fp)) if fp else None,
                "best_power_per_run": best, "best_power": min(best) if best else None,
                "median_best_power": float(np.median(best)) if best else None,
                "pass_designs": sum(r["n_pass_designs"] for r in recs),
                "sims": sum(r["sims_used"] for r in recs),
                "wall_s_per_run": float(np.mean([r["wall_s"] for r in recs])) if recs else None}
    s, r = stats(sur), stats(rnd)
    ref, off = training_references(sheet), offline_cost()
    pp = sum(x.get("predicted_pass_designs", 0) for x in sur)
    ppt = sum(x.get("predicted_pass_really_passed", 0) for x in sur)
    gate = s["passed"] >= 4 if s["runs"] == 5 else None
    fmt = lambda v: "-" if v is None else f"{v:.1f}"
    L = [f"Phase 3 step 3.3: surrogate-only optimizer vs random search, sheet '{load_spec(sheet)['name']}', "
         f"budget {sur[0]['budget'] if sur else rnd[0]['budget']} simulations per run",
         "",
         f"{'':34s} {'surrogate':>12s} {'random':>12s}",
         f"{'runs that found a PASS':34s} {s['passed']:>7d} / {s['runs']:<3d} {r['passed']:>7d} / {r['runs']:<3d}",
         f"{'sims to first PASS (median)':34s} {fmt(s['median_sims_to_first_pass']):>12s} {fmt(r['median_sims_to_first_pass']):>12s}",
         f"{'best power found, uW':34s} {fmt(s['best_power']):>12s} {fmt(r['best_power']):>12s}",
         f"{'median best power of PASS runs, uW':34s} {fmt(s['median_best_power']):>12s} {fmt(r['median_best_power']):>12s}",
         f"{'PASS designs / simulations':34s} {s['pass_designs']:>5d} / {s['sims']:<5d} {r['pass_designs']:>5d} / {r['sims']:<5d}",
         f"{'wall time per run, s':34s} {fmt(s['wall_s_per_run']):>12s} {fmt(r['wall_s_per_run']):>12s}",
         "",
         f"surrogate runs: sims to first PASS {s['sims_to_first_pass']}, best power {[round(x, 1) for x in s['best_power_per_run']]}",
         f"random runs:    sims to first PASS {r['sims_to_first_pass']}, best power {[round(x, 1) for x in r['best_power_per_run']]}",
         f"random search, per simulation at the sheet's condition(s): {r['pass_designs']}/{r['sims']} = "
         f"{100 * r['pass_designs'] / max(r['sims'], 1):.2f}% pass",
         f"surrogate's 'expected to pass' designs that really passed: {ppt}/{pp}",
         "",
         "power references (lower is better):",
         f"  known Phase 0 design:                           {known_power:.1f} uW",
         f"  best training row meeting the limits, any of the 45 conditions: "
         f"{fmt(ref['any_condition'][0])} uW ({ref['any_condition'][1]} of {ref['n_rows']} rows meet them)",
         f"  FAIR training reference (best row meeting the limits at the sheet's own condition(s)): "
         f"{fmt(ref['own_conditions'][0])} uW ({ref['own_conditions'][1]} of {ref['own_condition_rows']} rows)",
         "",
         f"offline cost of the surrogate (one time, not in the per-run budget): {off['simulations']} simulations, "
         f"data {fmt((off['data_wall_s'] or 0) / 60)} min + fit {off['fit_wall_s'] / 60:.1f} min",
         "",
         (f"GATE (surrogate PASS in >= 4 of 5 runs): {'PASS' if gate else 'FAIL'} ({s['passed']}/{s['runs']})"
          if s["runs"] == 5 else f"GATE: not applicable ({s['runs']} surrogate runs, the gate needs 5)"),
         "",
         PHASE5_NOTE]
    return "\n".join(L), {"surrogate": s, "random": r, "references": ref, "offline": off,
                          "known_power": known_power, "predicted_pass": [ppt, pp], "gate": gate}


def main(sheet="easy", runs=5, random_runs=20, budget=60, batch=5, k=1.0, method="both"):
    os.makedirs(OUT_DIR, exist_ok=True)
    sur, rnd = [], []
    if method in ("both", "surrogate"):
        for seed in range(101, 101 + runs):
            print(f"surrogate run, seed {seed}", flush=True)
            rec = SurrogateOptimizer(sheet, budget, batch, k, seed=seed).run()
            json.dump(rec, open(os.path.join(OUT_DIR, f"surrogate_seed{seed}.json"), "w"), indent=1)
            print(f"  -> {'PASS' if rec['passed'] else 'no PASS'}, first PASS at {rec['sims_to_first_pass']}, "
                  f"best {rec['best_objective']}", flush=True)
            sur.append(rec)
    if method in ("both", "random"):
        for seed in range(201, 201 + random_runs):
            rec = random_search.run(sheet, budget, seed)
            json.dump(rec, open(os.path.join(OUT_DIR, f"random_seed{seed}.json"), "w"), indent=1)
            print(f"random seed {seed}: {'PASS' if rec['passed'] else 'no PASS'}, "
                  f"{rec['n_pass_designs']} passing, best {rec['best_objective']}", flush=True)
            rnd.append(rec)
    # a single-method rerun keeps the other method's saved runs in the summary
    if method == "surrogate":
        rnd = [json.load(open(os.path.join(OUT_DIR, f"random_seed{x}.json"))) for x in range(201, 201 + random_runs)
               if os.path.exists(os.path.join(OUT_DIR, f"random_seed{x}.json"))]
    if method == "random":
        sur = [json.load(open(os.path.join(OUT_DIR, f"surrogate_seed{x}.json"))) for x in range(101, 101 + runs)
               if os.path.exists(os.path.join(OUT_DIR, f"surrogate_seed{x}.json"))]
    # reference only, not part of any run's budget
    known = evaluate_designs([KNOWN], sheet)[0][0]["objective"]
    text, js = summarize(sur, rnd, sheet, known)
    open(os.path.join(OUT_DIR, "summary.txt"), "w").write(text + "\n")
    json.dump(js, open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=1)
    print("\n" + text)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Surrogate-only optimizer vs random search.")
    p.add_argument("--sheet", default="easy")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--random-runs", type=int, default=20)
    p.add_argument("--budget", type=int, default=60)
    p.add_argument("--batch", type=int, default=5)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--method", default="both", choices=["both", "surrogate", "random"])
    a = p.parse_args()
    main(a.sheet, a.runs, a.random_runs, a.budget, a.batch, a.k, a.method)
