"""
Phase 4 step 2: go/no-go probe of the v2 knobs on the medium sheet. The rule, the score and the
refine step are fixed in PLAN_PHASE4.md, section 3. No surrogate is used.

  A  300 random v2 designs (seed 21) at the 5 hard conditions            1,500 simulations
  B  3 rounds: 10 variations of each of the 10 best so far (seed 1021)   1,500
  C  the 5 best at the other 40 conditions                                 200

GO is not a PASS: it only says the v2 knobs look able to reach the sheet.

Run:       python3 -m bench.probe_v2            (an interrupted run continues where it stopped)
Progress:  tail -n 3 results/phase4/probe/progress.log
Report:    python3 -m bench.probe_v2 --report   (rebuilt from sims.jsonl, no simulation)
Out:       results/phase4/probe/{report.txt, report.json, designs.json, sims.jsonl, progress.log}
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import qmc

from sim import gmid
from sim import ngspice_sim as ns
from spec.check_spec import analyses_for, check_spec, cond_str, load_spec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = ns.pvt_grid()
HARD = [("ss", 125, 1.71), ("fs", -40, 1.71), ("fs", -40, 1.89), ("sf", -40, 1.71), ("sf", 125, 1.89)]
HARD_IDX = [next(i for i, c in enumerate(GRID) if (c["corner"], c["temp"], c["vdd"]) == h) for h in HARD]
LIMITS = load_spec("medium")["limits"]
KEYS = [l["key"] for l in LIMITS]
ANALYSES = analyses_for("medium")
MAIN = ("cmrr_dB", "swing_V")
SLACK = 0.25                        # GO: how far each of the other six specs may miss its limit
NEAR = 0.10                         # reported: designs within 10% on all 8 specs
SIGMAS = (0.08, 0.05, 0.03)
# The probe's own box, frozen: gmid.BOX_V2 was widened afterwards (PLAN_PHASE4.md 4.1)
BOX_PROBE = {"gmid_in": (10.0, 22.0), "L_in": (0.15, 2.0),
             "gmid_mir": (6.0, 18.0), "L_mir": (0.15, 2.0),
             "gmid_tail": (8.0, 20.0), "L_tail": (0.3, 2.0),
             "gmid_6": (6.0, 18.0), "L_6": (0.15, 1.0),
             "Itail": (5.0, 50.0), "ratio": (2.0, 8.0), "Cc": (0.3, 3.0)}
RZ_MAX_PROBE = 10.0
KEEP = KEYS + ["status", "reason", "warnings", "sat_ok", "vout_dc_V", "op", "devices", "sizes", "cond",
               "sim_time_s"]


# ----------------------------------------------------------------------------- designs
def design_from_coords(u):
    """12 numbers in 0-1 -> design: log scale over BOX_PROBE, Rz linear over 0-10 kOhm."""
    d = {k: float(np.exp(np.log(lo) + u[j] * np.log(hi / lo)))
         for j, (k, (lo, hi)) in enumerate(BOX_PROBE.items())}
    d["Rz"] = float(u[11] * RZ_MAX_PROBE)
    return d


def usable(d):
    try:
        ns.device_sizes(d)
        return True
    except gmid.SizeError:
        return False


def sample(n, seed):
    """First n usable designs of the sequence, as 0-1 coordinates, plus how many were skipped."""
    U = qmc.LatinHypercube(d=12, seed=seed).random(10 * n)
    U[:, 11] = np.where(U[:, 11] < 1 / 3, 0.0, (U[:, 11] - 1 / 3) * 1.5)
    out, skipped = [], 0
    for u in U:
        if len(out) == n:
            break
        if usable(design_from_coords(u)):
            out.append(u)
        else:
            skipped += 1
    return out, skipped


def vary(u, sigma, rng):
    """One usable variation of u, redrawn until it is usable; returns (coords, redraws)."""
    for redraws in range(1000):
        v = np.clip(u + rng.normal(0, sigma, 12), 0, 1)
        if usable(design_from_coords(v)):
            return v, redraws
    raise RuntimeError("no usable variation in 1000 tries")


# ----------------------------------------------------------------------------- judging
def margins(results):
    """{spec: lowest relative margin over the results}; positive = meets the limit."""
    out = {}
    for l in LIMITS:
        sign = 1 if l["op"].startswith(">") else -1
        m = [sign * (r[l["key"]] - l["limit"]) / abs(l["limit"]) for r in results]
        out[l["key"]] = float(min(m)) if np.all(np.isfinite(m)) else float("-inf")
    return out


def judge(results):
    n_ok = sum(r["status"] == "ok" for r in results)
    m = margins(results) if n_ok == len(results) else None
    score = min(v + (0 if k in MAIN else SLACK) for k, v in m.items()) if m else n_ok - 1000
    return {"n_ok": n_ok, "valid": m is not None, "margins": m, "score": float(score)}


def meets(j, *keys, at_least=0.0):
    return j["valid"] and all(j["margins"][k] > at_least for k in keys)


def is_go(j):
    return meets(j, *MAIN) and all(j["margins"][k] >= -SLACK for k in KEYS if k not in MAIN)


def is_near(j):
    return j["valid"] and min(j["margins"].values()) >= -NEAR


def m5_out_of_saturation(r):
    """True / False, or None when the result has no operating-point data for M5 (a failed run)."""
    p = (r.get("op") or {}).get("m5") or {}
    vds, vdsat = p.get("vds"), p.get("vdsat")
    if vds is None or vdsat is None or not (np.isfinite(vds) and np.isfinite(vdsat)):
        return None
    return abs(vds) < abs(vdsat)


def json_clean(x):
    """Same data with every NaN or +-inf as None, so the JSON file has null there."""
    if isinstance(x, dict):
        return {k: json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


# ----------------------------------------------------------------------------- running
class Runner:
    """Simulates (design, condition) pairs, saves each one at once, and reuses saved ones."""

    def __init__(self, out_dir, total, saved_only=False):
        os.makedirs(out_dir, exist_ok=True)
        self.saved_only = saved_only      # True: only rebuild the report, never simulate or log
        self.path = os.path.join(out_dir, "sims.jsonl")
        self.log_path = os.path.join(out_dir, "progress.log")
        self.total, self.count, self.new, self.t0, self.cache = total, 0, 0, time.time(), {}
        if os.path.exists(self.path):
            with open(self.path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:      # a line cut short by an interruption
                        continue
                    self.cache[self._key(r["sizes"], r["cond"])] = r
        if not saved_only:
            with open(self.path, "a") as f:          # never append to a half-written line
                f.write("\n" if self.cache else "")
            ns.ensure_models()

    @staticmethod
    def _key(sz, c):
        return json.dumps([sz, c["corner"], c["temp"], c["vdd"]], sort_keys=True)

    def log(self, msg):
        if self.saved_only:
            return
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        with open(self.log_path, "a") as f:
            f.write(line + "\n")

    def run(self, designs, cond_idx, stage):
        jobs = [(ns.as_sizes(d), GRID[c]) for d in designs for c in cond_idx]
        out = []
        with ThreadPoolExecutor(os.cpu_count() or 2) as ex, open(self.path, "a") as f:
            def one(job):
                hit = self.cache.get(self._key(*job))
                if hit is None and self.saved_only:
                    raise RuntimeError(f"{self.path} is incomplete: run  python3 -m bench.probe_v2")
                return (hit, False) if hit else (ns.run_one(job[0], job[1], ANALYSES), True)
            for r, fresh in ex.map(one, jobs):
                if fresh:
                    r = {k: r[k] for k in KEEP if k in r}
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    self.new += 1
                out.append(r)
                self.count += 1
                if self.count % 50 == 0 or self.count == self.total:
                    el = time.time() - self.t0
                    left = (self.total - self.count) * el / max(self.new, 1)
                    self.log(f"stage {stage}: {self.count}/{self.total} simulations, "
                             f"{el / 60:.1f} min elapsed, ~{left / 60:.1f} min left")
        n = len(cond_idx)
        return [out[i * n:(i + 1) * n] for i in range(len(designs))]


def probe(out_dir, n_sample=300, parents=10, children=10, n_confirm=5, seed=21, saved_only=False):
    n_c = len(HARD_IDX)
    total = (n_sample + len(SIGMAS) * parents * children) * n_c + n_confirm * (len(GRID) - n_c)
    run = Runner(out_dir, total, saved_only)
    run.log(f"start: {total} simulations, {len(run.cache)} already saved")
    coords, skipped = sample(n_sample, seed)
    pool = []

    def add(us, stage, roots):
        for u, root, res in zip(us, roots, run.run([design_from_coords(u) for u in us], HARD_IDX, stage)):
            pool.append({"u": u, "family": root, "stage": stage, "sizes": design_from_coords(u), "hard": res, **judge(res)})
        b = max(pool, key=lambda e: e["score"])
        run.log(f"stage {stage} done: best score {b['score']:+.3f}, designs meeting CMRR and swing "
                f"at the hard conditions {sum(meets(e, *MAIN) for e in pool)}/{len(pool)}")

    add(coords, "A", range(n_sample))            # family = number of the Stage A design
    rng, redraws = np.random.default_rng(seed + 1000), 0
    for k, sigma in enumerate(SIGMAS):
        top = sorted(pool, key=lambda e: -e["score"])[:parents]
        kids, roots = [], []
        for e in top:
            for _ in range(children):
                v, r = vary(e["u"], sigma, rng)
                kids.append(v)
                roots.append(e["family"])
                redraws += r
        add(kids, f"B{k + 1}", roots)
    finalists = sorted(pool, key=lambda e: -e["score"])[:n_confirm]
    rest = [i for i in range(len(GRID)) if i not in HARD_IDX]
    for e, res in zip(finalists, run.run([e["sizes"] for e in finalists], rest, "C")):
        full = e["hard"] + res
        e["full_results"], e["full"] = full, judge(full)
        e["check_spec"] = check_spec(full, "medium")["verdict"]
    text, js = report(pool, finalists, skipped, redraws, total)
    with open(os.path.join(out_dir, "report.txt"), "w") as f:
        f.write(text + "\n")
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(json_clean(js), f, indent=1, allow_nan=False)
    ids = {id(e) for e in finalists}
    with open(os.path.join(out_dir, "designs.json"), "w") as f:
        rows = [{"sizes": e["sizes"], "stage": e["stage"], "family": e["family"], "score": e["score"],
                 "near_pass": is_near(e), "finalist": id(e) in ids} for e in pool]
        f.write("[\n" + ",\n".join(json.dumps(json_clean(r), allow_nan=False) for r in rows) + "\n]\n")
    run.log(f"finished: {js['verdict']} (details in report.txt)")
    print("\n" + text)
    return js


# ----------------------------------------------------------------------------- report
def worst_at(results, key):
    l = next(x for x in LIMITS if x["key"] == key)
    pick = min if l["op"].startswith(">") else max
    r = pick((r for r in results if np.isfinite(r[key])), key=lambda r: r[key], default=None)
    return (None, "-") if r is None else (r[key], cond_str(r["cond"]))


def report(pool, finalists, skipped, redraws, total):
    go = [e for e in finalists if is_go(e["full"])]
    verdict = "GO" if go else "NO-GO"
    best = max(finalists, key=lambda e: (is_go(e["full"]), e["full"]["score"]))
    groups = {"A (random)": [e for e in pool if e["stage"] == "A"],
              "B (refined)": [e for e in pool if e["stage"] != "A"], "all": pool}
    hard = [r for e in pool for r in e["hard"]]
    conf = [r for e in finalists for r in e["full_results"][len(HARD_IDX):]]
    counts = {g: {"designs": len(es), "valid": sum(e["valid"] for e in es),
                  "cmrr": sum(meets(e, "cmrr_dB") for e in es),
                  "swing": sum(meets(e, "swing_V") for e in es),
                  "both": sum(meets(e, *MAIN) for e in es),
                  "go_rule_at_hard": sum(is_go(e) for e in es),
                  "within_10pct_all_8": sum(is_near(e) for e in es),
                  "all_8_met_at_hard": sum(meets(e, *KEYS) for e in es),
                  "m5_out_of_sat": [sum(m5_out_of_saturation(e["hard"][i]) is True for e in es)
                                    for i in range(len(HARD_IDX))],
                  "m5_no_op_data": [sum(m5_out_of_saturation(e["hard"][i]) is None for e in es)
                                    for i in range(len(HARD_IDX))]}
              for g, es in groups.items()}
    st = {s: {"hard": sum(r["status"] == s for r in hard), "confirm": sum(r["status"] == s for r in conf)}
          for s in ("ok", "bad_op", "fail")}
    fam = sorted({e["family"] for e in finalists})
    near = [e for e in pool if is_near(e)]
    near_fam = sorted({e["family"] for e in near})
    cols = list(groups)
    row = lambda name, key: f"  {name:46s}" + "".join(f"{counts[g][key]:>13d}" for g in cols)
    L = [f"Phase 4 step 2: go/no-go probe of the v2 knobs, medium sheet. VERDICT: {verdict}",
         "GO is not a PASS. GO only means the v2 knobs look able to reach the medium sheet; PASS still",
         "means every spec met at all 45 conditions, judged by check_spec.",
         f"Rule (PLAN_PHASE4.md): one finalist, at all 45 conditions, valid, CMRR > 60 dB, swing > 1.2 V,",
         f"and every other spec within {SLACK:.0%} of its limit. Finalists meeting it: {len(go)} of {len(finalists)}.",
         f"CAVEAT: the {len(finalists)} finalists descend from {len(fam)} random starting design(s), and the {len(near)} designs",
         f"within 10% on all 8 specs (hard conditions) from {len(near_fam)}. Designs of one family are near copies, so",
         "they are not independent evidence about where the best designs are.",
         "",
         "1. Designs at the 5 hard conditions (a count means: at every one of the 5)",
         f"  {'':46s}" + "".join(f"{g:>13s}" for g in cols),
         row("designs simulated", "designs"), row("valid (no bad_op or fail)", "valid"),
         row("CMRR > 60 dB", "cmrr"), row("swing > 1.2 V", "swing"), row("both", "both"),
         row("the GO rule (hard conditions only)", "go_rule_at_hard"),
         row("within 10% on all 8 specs", "within_10pct_all_8"), row("all 8 specs met", "all_8_met_at_hard"),
         "",
         "2. Designs with M5 out of saturation (Vds < Vdsat), per hard condition"]
    for i, c in enumerate(HARD_IDX):
        L.append(f"  {cond_str(GRID[c]):46s}" + "".join(f"{counts[g]['m5_out_of_sat'][i]:>13d}" for g in cols))
    L.append("  results without M5 operating-point data (not counted above): "
             + ", ".join(f"{cond_str(GRID[c])} {counts['all']['m5_no_op_data'][i]}" for i, c in enumerate(HARD_IDX)))
    L += ["", "3. Finalists at all 45 conditions"]
    for n, e in enumerate(finalists, 1):
        j = e["full"]
        m5 = sum(m5_out_of_saturation(r) is True for r in e["full_results"])
        L.append(f"  #{n}: GO rule {'met' if is_go(j) else 'not met'}; within 10% on all 8: "
                 f"{'yes' if is_near(j) else 'no'}; valid {j['n_ok']}/{len(GRID)}; M5 out of saturation at "
                 f"{m5}/{len(GRID)}; check_spec: {e['check_spec']}")
    L += ["", "4. Best finalist, worst value over the 45 conditions"]
    specs = {}
    for l in LIMITS:
        v, at = worst_at(best["full_results"], l["key"])
        m = best["full"]["margins"][l["key"]] if best["full"]["valid"] else None
        specs[l["key"]] = {"worst": v, "at": at, "rel_margin": m}
        L.append(f"  {l['key']:14s} limit {l['op']}{l['limit']:<6g} worst {'-' if v is None else f'{v:.4g}':>7s} at "
                 f"{at:15s} margin {'-' if m is None else f'{m:+.1%}'}")
    L += ["  knobs: " + ", ".join(f"{k}={v:.4g}" for k, v in best["sizes"].items()),
          "  W, um: " + ", ".join(f"{d}={w:.3g}" for d, (w, _) in ns.device_sizes(best["sizes"]).items()),
          "",
          "5. Simulations",
          f"  total {total}. Hard conditions: ok {st['ok']['hard']}, bad_op {st['bad_op']['hard']}, fail "
          f"{st['fail']['hard']}. Confirmation: ok {st['ok']['confirm']}, bad_op {st['bad_op']['confirm']}, "
          f"fail {st['fail']['confirm']}.",
          f"  designs rejected before simulation (W or gm/ID not possible): {skipped} while sampling, "
          f"{redraws} while refining"]
    js = {"verdict": verdict, "go_is_not_pass": True, "counts": counts, "status": st, "best_specs": specs,
          "hard_conditions": [cond_str(GRID[c]) for c in HARD_IDX], "skipped": skipped, "redraws": redraws,
          "simulations": total,
          "finalist_families": fam, "near_pass_families": near_fam,
          "finalists": [{"sizes": e["sizes"], "stage": e["stage"], "go": is_go(e["full"]),
                         "within_10pct": is_near(e["full"]), "hard_margins": e["margins"],
                         "full_margins": e["full"]["margins"], "check_spec": e["check_spec"]}
                        for e in finalists]}
    return "\n".join(L), js


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Phase 4 go/no-go probe.")
    p.add_argument("--smoke", metavar="DIR", help="tiny run with another seed, written to DIR")
    p.add_argument("--report", action="store_true", help="rebuild the report from saved simulations")
    a = p.parse_args()
    if a.report:
        probe(os.path.join(ROOT, "results/phase4/probe"), saved_only=True)
    elif a.smoke:
        probe(a.smoke, n_sample=8, parents=2, children=2, n_confirm=1, seed=999)
    else:
        probe(os.path.join(ROOT, "results/phase4/probe"))
