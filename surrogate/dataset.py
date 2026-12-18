"""
Training and test data for the surrogate (Phase 3).

Each sample is one (design, condition) pair simulated with the medium sheet's analyses
(everything except noise). Three sets, each fully determined by its seed:

  train      3000 pairs   seed 11   random design, one random condition of the 45
  test       1000 pairs   seed 12   same, held out: used ONLY for the final gate numbers
  worstcase  30 designs x 45 conditions = 1350 pairs   seed 13   for worst-case accuracy

Designs: Latin hypercube over W_in 1-20 um, L 0.15-2 um, Itail 5-50 uA, W6 2-60 um,
Cc 0.3-3 pF (all log scale) and Rz (0 for a third of designs, else uniform 0-5 kOhm).
Every result is kept, including bad_op and fail (the validity classifier needs them).

Run:   python3 -m surrogate.dataset all          (or train / test / worstcase)
       python3 -m surrogate.dataset smoke        (32 pairs, for a quick check)
Files: surrogate/data/<set>.csv  (git-ignored; rerunning continues an interrupted set)
"""
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.stats import qmc

from sim import ngspice_sim as ns
from spec.check_spec import analyses_for

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

BOX = {"W_in": (1.0, 20.0), "L": (0.15, 2.0), "Itail": (5.0, 50.0),
       "W6": (2.0, 60.0), "Cc": (0.3, 3.0)}          # log-uniform
RZ_MAX_K, RZ_ZERO_FRAC = 5.0, 1 / 3

SETS = {  # name: (kind, size, seed)
    "train": ("pairs", 3000, 11),
    "test": ("pairs", 1000, 12),
    "worstcase": ("full_pvt", 30, 13),
    "smoke": ("pairs", 32, 99),
}
ANALYSES = analyses_for("medium")
OUTPUTS = ("gain_dB", "gbw_MHz", "pm_deg", "power_uW", "cmrr_dB", "psrr_dB",
           "slew_V_per_us", "slew_rise_V_per_us", "slew_fall_V_per_us",
           "swing_V", "out_low_V", "out_high_V", "dc_gain_peak", "vout_dc_V")
OP_COLS = tuple(f"{d}_{p}" for d in ns.DEVICES for p in ns.OP_PARAMS)
COLUMNS = (("i", "design_id") + ns.KNOBS + ("corner", "temp", "vdd", "status", "sat_ok")
           + OUTPUTS + OP_COLS + ("sim_time_s", "reason", "warnings"))


# ----------------------------------------------------------------------------- sampling
def sample_designs(n, seed):
    """n designs as dicts, Latin hypercube over BOX plus Rz."""
    return designs_from_unit(qmc.LatinHypercube(d=6, seed=seed).random(n))


def designs_from_unit(u):
    """Rows of 6 numbers in [0, 1) -> design dicts: 5 sizes log-uniform over BOX, and
    Rz = 0 when the 6th number < RZ_ZERO_FRAC, else uniform 0-RZ_MAX_K kOhm. Used by the
    dataset, the surrogate optimizer and random search, so all draw designs the same way."""
    out = []
    for row in np.atleast_2d(u):
        d = {k: float(np.exp(np.log(lo) + row[j] * (np.log(hi) - np.log(lo))))
             for j, (k, (lo, hi)) in enumerate(BOX.items())}
        z = row[5]
        d["Rz"] = 0.0 if z < RZ_ZERO_FRAC else float((z - RZ_ZERO_FRAC) / (1 - RZ_ZERO_FRAC) * RZ_MAX_K)
        out.append(d)
    return out


def make_pairs(name):
    """The deterministic list of (design_id, design, condition) for a set."""
    kind, n, seed = SETS[name]
    grid = ns.pvt_grid()
    if kind == "pairs":
        designs = sample_designs(n, seed)
        idx = np.random.default_rng(seed + 1000).integers(0, len(grid), n)
        return [(i, d, grid[k]) for i, (d, k) in enumerate(zip(designs, idx))]
    designs = sample_designs(n, seed)
    # unique row number per (design, condition): design_id = i // len(grid)
    return [(di * len(grid) + ci, d, c) for di, d in enumerate(designs) for ci, c in enumerate(grid)]


# ----------------------------------------------------------------------------- storage
def _row(i, design_id, r):
    row = {"i": i, "design_id": design_id, **r["sizes"], **r["cond"],
           "status": r["status"], "sat_ok": int(bool(r.get("sat_ok"))),
           "sim_time_s": round(r["sim_time_s"], 3),
           "reason": r["reason"], "warnings": r["warnings"]}
    for k in OUTPUTS:
        row[k] = r.get(k, np.nan)
    for d, params in r["op"].items():
        for p, v in params.items():
            row[f"{d}_{p}"] = v
    return row


def path_for(name):
    return os.path.join(DATA_DIR, f"{name}.csv")


def _done_indices(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {int(r["i"]) for r in csv.DictReader(f)}


def generate(name, workers=None, chunk=200):
    """Simulate every pair of a set that is not on disk yet, appending in chunks."""
    os.makedirs(DATA_DIR, exist_ok=True)
    ns.ensure_models()
    pairs = make_pairs(name)
    path = path_for(name)
    done = _done_indices(path)
    todo = [p for p in pairs if p[0] not in done]
    new_file = not os.path.exists(path)
    workers = workers or os.cpu_count() or 2
    print(f"[{name}] {len(pairs)} pairs, {len(done)} already on disk, {len(todo)} to simulate "
          f"with {workers} workers -> {path}", flush=True)
    t0, n_done = time.time(), 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        with ThreadPoolExecutor(workers) as ex:
            for s in range(0, len(todo), chunk):
                part = todo[s:s + chunk]
                res = list(ex.map(lambda p: ns.run_one(p[1], p[2], ANALYSES), part))
                for (i, d, c), r in zip(part, res):
                    w.writerow(_row(i, design_id_of(name, i), r))
                f.flush()
                n_done += len(part)
                el = time.time() - t0
                eta = el / n_done * (len(todo) - n_done)
                print(f"[{name}] {len(done) + n_done}/{len(pairs)}  {el:.0f} s elapsed, "
                      f"~{eta:.0f} s left", flush=True)
    return path


def design_id_of(name, i):
    """Pairs sets: one design per pair. Full-PVT sets: 45 pairs per design."""
    return i if SETS[name][0] == "pairs" else i // len(ns.pvt_grid())


def load(name):
    """A set as a dict of numpy arrays (strings stay strings). Raises if not generated."""
    path = path_for(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing: run  python3 -m surrogate.dataset {name}")
    with open(path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["i"]))
    text = {"corner", "status", "reason", "warnings"}
    out = {}
    for k in COLUMNS:
        vals = [r[k] for r in rows]
        out[k] = np.array(vals) if k in text else np.array([float(v) if v != "" else np.nan for v in vals])
    return out


def summary(name):
    d = load(name)
    n = len(d["i"])
    st = {s: int((d["status"] == s).sum()) for s in ("ok", "bad_op", "fail")}
    return (f"{name}: {n} pairs, ok {st['ok']} ({100 * st['ok'] / n:.0f}%), bad_op {st['bad_op']} "
            f"({100 * st['bad_op'] / n:.0f}%), fail {st['fail']} ({100 * st['fail'] / n:.1f}%), "
            f"mean sim time {np.nanmean(d['sim_time_s']):.2f} s")


if __name__ == "__main__":
    names = sys.argv[1:] or ["smoke"]
    if names == ["all"]:
        names = ["train", "test", "worstcase"]
    for nm in names:
        if nm not in SETS:
            sys.exit(f"unknown set {nm!r}; choose from {list(SETS)} or all")
        generate(nm)
        print(summary(nm))
