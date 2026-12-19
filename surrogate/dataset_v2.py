"""
Step 3 data for the v2 knobs (Phase 4). The rules are in PLAN_PHASE4.md, sections 4.2-4.5.

  worstcase  60 designs x 45 conditions                               seed 33
  nearpass   24 near-pass probe designs x the 40 conditions the probe did not run
  train      6,500 designs, one random condition each                 seed 31
  test       1,500 designs, one random condition each, used ONCE      seed 32
  margincheck  30 designs x 45 conditions, checks the margins (4.6)    seed 34

Designs of worstcase, train and test: 80% filtered (estimated M5 headroom >= 0) and 20%
unfiltered. Test and worst-case designs are at least MIN_DIST away from every probe and training
design.

  python3 -m surrogate.dataset_v2 worstcase nearpass   simulate these sets
  python3 -m surrogate.dataset_v2 pause                stop a running set after the current chunk
  python3 -m surrogate.dataset_v2 status               how far each set is
  python3 -m surrogate.dataset_v2 check                sampler check, no simulation

Every result is saved as soon as it is ready. After a pause, Ctrl-C, crash or reboot, the same
command continues and simulates only what is missing.
The test set is sealed: nothing here prints its results, and load("test") refuses unless the gate
script opens it.
Files: surrogate/data_v2/<set>.csv (git-ignored; regenerated from the seeds)
"""
import csv
import functools
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import qmc

from sim import gmid
from sim import ngspice_sim as ns
from surrogate.dataset import ANALYSES, OP_COLS, OUTPUTS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data_v2")
PROBE_DESIGNS = os.path.join(os.path.dirname(HERE), "results/phase4/probe/designs.json")

SETS = {  # name: (kind, filtered designs, unfiltered designs, seed)
    "worstcase": ("full", 48, 12, 33),
    "nearpass": ("rest", None, None, None),
    "train": ("pairs", 5200, 1300, 31),
    "test": ("pairs", 1200, 300, 32),
    "margincheck": ("full", 24, 6, 34),
}
KEEP_AWAY = ("test", "worstcase", "margincheck")   # sets that must stay clear of probe and training designs
MIN_DIST = 0.10                     # distance in the 12 coordinates, each 0-1 over the box
RZ_ZERO_FRAC = 1 / 3
N_NEARPASS = 24
HELD_OUT_FAMILY = 265               # the 5 finalists' family: never used for training or for choosing
                                    # the hard conditions, so it can check both (PLAN_PHASE4.md 4.4)
CHUNK = 64                          # a pause takes effect after at most this many simulations

COLUMNS = (("i", "design_id", "part", "h_est_mV") + gmid.KNOBS_V2 + ("corner", "temp", "vdd", "status",
           "sat_ok", "m5_sat") + OUTPUTS + OP_COLS + ("sim_time_s", "reason", "warnings"))
TEXT = {"part", "corner", "status", "reason", "warnings"}


# ----------------------------------------------------------------------------- headroom rule
# H_est in mV = sum of coefficient x term; a = gmid_in/10, b = ln L_in, c = gmid_tail/10,
# d = ln L_tail. Fitted on the probe's 300 random designs and FIXED (PLAN_PHASE4.md 4.2).
H_COEF = {"1": -527.1, "a": 118.1, "b": 24.9, "c": 398.9, "d": 5.2,
          "aa": 12.2, "bb": -1.8, "cc": -88.9, "dd": -1.9,
          "ab": 1.9, "ac": -34.0, "ad": -0.2, "bc": 4.2, "bd": -0.4, "cd": -10.0}


def headroom_est(s):
    """Estimated lowest M5 (Vds - Vdsat) over the probe's 5 hard conditions, in mV."""
    x = {"a": s["gmid_in"] / 10, "b": np.log(s["L_in"]), "c": s["gmid_tail"] / 10, "d": np.log(s["L_tail"])}
    return float(sum(w * (1.0 if t == "1" else np.prod([x[v] for v in t])) for t, w in H_COEF.items()))


# ----------------------------------------------------------------------------- sampling
def from_unit(u):
    """12 numbers in 0-1 -> design: log scale over BOX_V2; Rz = 0 for a third, else linear."""
    d = {k: float(np.exp(np.log(lo) + u[j] * np.log(hi / lo)))
         for j, (k, (lo, hi)) in enumerate(gmid.BOX_V2.items())}
    z = u[11]
    d["Rz"] = 0.0 if z < RZ_ZERO_FRAC else float((z - RZ_ZERO_FRAC) / (1 - RZ_ZERO_FRAC) * gmid.RZ_MAX_K_V2)
    return d


def coords(designs):
    """Designs -> (n, 12) positions, each 0-1 over the box (log scale, Rz linear)."""
    cols = [[np.log(d[k] / lo) / np.log(hi / lo) for d in designs] for k, (lo, hi) in gmid.BOX_V2.items()]
    cols.append([d["Rz"] / gmid.RZ_MAX_K_V2 for d in designs])
    return np.array(cols).T.reshape(len(designs), 12)


def reject_reason(d):
    """None if the design can be built, else why not: 'W' or 'gm/ID'."""
    try:
        ns.device_sizes(d)
        return None
    except gmid.SizeError as e:
        return "W" if "needs W" in str(e) else "gm/ID"


def _draw(n, seed, filtered, tree, stats):
    """The first n designs of a Latin hypercube sequence that qualify. stats counts every design
    looked at, by what happened to it; the checks run in the order headroom, size, distance."""
    out = []
    for u in qmc.LatinHypercube(d=12, seed=seed).random(max(14 * n, 200) if filtered else max(4 * n, 100)):
        if len(out) == n:
            return out
        stats["drawn"] += 1
        d = from_unit(u)
        if filtered and headroom_est(d) < 0:
            stats["headroom below 0"] += 1
            continue
        why = reject_reason(d)
        if why:
            stats["rejected for " + why] += 1
            continue
        if tree is not None and tree.query(coords([d])[0])[0] < MIN_DIST:
            stats["too close"] += 1
            continue
        stats["kept"] += 1
        out.append(d)
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} of {n} designs qualified: draw a longer sequence")
    return out


def probe_designs():
    with open(PROBE_DESIGNS) as f:
        return json.load(f)


def sample_set(n_filtered, n_unfiltered, seed, avoid=None):
    """Designs of one set: [(part, design)], plus the counts for each part."""
    tree = cKDTree(coords(avoid)) if avoid else None
    out, stats = [], {}
    for part, n, s in (("filtered", n_filtered, seed), ("unfiltered", n_unfiltered, seed + 500)):
        st = stats[part] = dict.fromkeys(("drawn", "headroom below 0", "rejected for W",
                                          "rejected for gm/ID", "too close", "kept"), 0)
        out += [(part, d) for d in _draw(n, s, part == "filtered", tree, st)]
    return out, stats


@functools.lru_cache(maxsize=None)
def _designs(name):
    kind, nf, nu, seed = SETS[name]
    avoid = None
    if name in KEEP_AWAY:
        avoid = [p["sizes"] for p in probe_designs()] + [d for _, d in _designs("train")[0]]
        if name == "margincheck":                         # clear of every earlier design
            avoid += [d for other in ("worstcase", "test") for _, d in _designs(other)[0]]
    return sample_set(nf, nu, seed, avoid)


def nearpass_designs(n=N_NEARPASS):
    """n near-pass probe designs: best score first, taking turns between families. The
    held-out family is skipped: its 5 finalists are the independent check."""
    fam = {}
    for p in sorted(probe_designs(), key=lambda p: -p["score"]):
        if p["near_pass"] and p["family"] != HELD_OUT_FAMILY:
            fam.setdefault(p["family"], []).append(p)
    out = []
    while len(out) < n and any(fam.values()):
        for members in fam.values():
            if members and len(out) < n:
                out.append(members.pop(0))
    return out


def make_jobs(name):
    """The fixed list of (i, design_id, part, design, condition) of a set."""
    grid = ns.pvt_grid()
    kind, _, _, seed = SETS[name]
    if kind == "rest":                                    # the probe already ran its hard conditions
        from bench.probe_v2 import HARD_IDX
        return [(di * len(grid) + ci, di, f"family {p['family']}", p["sizes"], grid[ci])
                for di, p in enumerate(nearpass_designs()) for ci in range(len(grid)) if ci not in HARD_IDX]
    designs = _designs(name)[0]
    if kind == "full":
        return [(di * len(grid) + ci, di, part, d, c)
                for di, (part, d) in enumerate(designs) for ci, c in enumerate(grid)]
    idx = np.random.default_rng(seed + 1000).integers(0, len(grid), len(designs))
    return [(i, i, part, d, grid[k]) for i, ((part, d), k) in enumerate(zip(designs, idx))]


# ----------------------------------------------------------------------------- running and saving
def path_for(name, data_dir=None):
    return os.path.join(data_dir or DATA_DIR, f"{name}.csv")


def _pause_file(data_dir=None):
    return os.path.join(data_dir or DATA_DIR, "PAUSE")


def _row(job, r):
    i, design_id, part, d, _ = job
    m5 = r["op"]["m5"]
    known = np.isfinite(m5["vds"]) and np.isfinite(m5["vdsat"])
    row = {"i": i, "design_id": design_id, "part": part, "h_est_mV": round(headroom_est(d), 3),
           **r["sizes"], **r["cond"], "status": r["status"], "sat_ok": int(bool(r.get("sat_ok"))),
           "m5_sat": int(abs(m5["vds"]) >= abs(m5["vdsat"])) if known else "",
           "sim_time_s": round(r["sim_time_s"], 3), "reason": r["reason"], "warnings": r["warnings"]}
    for k in OUTPUTS:
        row[k] = r.get(k, np.nan)
    for dev, params in r["op"].items():
        for p, v in params.items():
            row[f"{dev}_{p}"] = v
    return row


def _done(path):
    """Numbers already saved. First cuts off a last line that an interruption left half-written."""
    if not os.path.exists(path):
        return set()
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)
    with open(path, newline="") as f:
        return {int(r["i"]) for r in csv.DictReader(f)}


def generate(name, data_dir=None, jobs=None, run_one=ns.run_one, workers=None):
    """Simulate what is missing of a set. Returns True if the set is complete, False if paused."""
    data_dir = data_dir or DATA_DIR
    os.makedirs(data_dir, exist_ok=True)
    jobs = make_jobs(name) if jobs is None else jobs
    path, pause = path_for(name, data_dir), _pause_file(data_dir)
    done = _done(path)
    todo = [j for j in jobs if j[0] not in done]
    log_path = os.path.join(data_dir, "progress.log")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + f"[{name}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as lf:
            lf.write(line + "\n")

    log(f"{len(jobs)} simulations, {len(done)} already saved, {len(todo)} to run")
    ns.ensure_models()
    t0, n = time.time(), 0
    with open(path, "a", newline="") as f, ThreadPoolExecutor(workers or os.cpu_count() or 2) as ex:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if f.tell() == 0:
            w.writeheader()
        for s in range(0, len(todo), CHUNK):
            if os.path.exists(pause):
                os.remove(pause)
                log(f"PAUSED at {len(done) + n}/{len(jobs)}; run the same command to continue")
                return False
            futs = {ex.submit(run_one, j[3], j[4], ANALYSES): j for j in todo[s:s + CHUNK]}
            for fut in as_completed(futs):
                w.writerow(_row(futs[fut], fut.result()))
                f.flush()
                n += 1
            el = time.time() - t0
            log(f"{len(done) + n}/{len(jobs)}, {el / 60:.1f} min elapsed, "
                f"~{el / n * (len(todo) - n) / 60:.1f} min left")
    log("complete" + (" (sealed until the gates run)" if name == "test" else ""))
    return True


def load(name, data_dir=None, open_sealed=False):
    """A set as a dict of arrays. The test set opens only for the gate script."""
    if name == "test" and not open_sealed:
        raise PermissionError("the test set is sealed until the gates run")
    with open(path_for(name, data_dir), newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["i"]))
    return {k: np.array([r[k] for r in rows]) if k in TEXT else
            np.array([float(r[k]) if r[k] != "" else np.nan for r in rows]) for k in COLUMNS}


# ----------------------------------------------------------------------------- checks
def check():
    """Sampler check without simulations: counts per part, rejections and distances."""
    ref = coords([p["sizes"] for p in probe_designs()] + [d for _, d in _designs("train")[0]])
    tree = cKDTree(ref)
    print(f"reference for the distance check: {len(ref)} designs (probe + training)")
    for name in ("worstcase", "train", "test", "margincheck"):
        designs, stats = _designs(name)
        print(f"\n{name}: {len(designs)} designs, {len(make_jobs(name))} simulations")
        for part, st in stats.items():
            built = st["kept"] + st["too close"]
            size = st["rejected for W"] + st["rejected for gm/ID"]
            print(f"  {part:10s} " + ", ".join(f"{k} {v}" for k, v in st.items())
                  + f"  -> {100 * size / max(size + built, 1):.0f}% of size-checked designs rejected")
        if name in KEEP_AWAY:
            dist = tree.query(coords([d for _, d in designs]))[0]
            print(f"  nearest probe/training design: min {dist.min():.3f}, median {np.median(dist):.3f} "
                  f"(limit {MIN_DIST})")
    near = nearpass_designs()
    fams = [p["family"] for p in near]
    print(f"\nnearpass: {len(near)} designs, {len(make_jobs('nearpass'))} simulations, designs per family "
          + ", ".join(f"#{f}: {fams.count(f)}" for f in dict.fromkeys(fams)))


def status():
    for name in SETS:
        total = len(make_jobs(name))
        path = path_for(name)
        n = sum(1 for _ in open(path)) - 1 if os.path.exists(path) else 0
        print(f"{name:11s} {max(n, 0)}/{total}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["check"]:
        check()
    elif args == ["status"]:
        status()
    elif args == ["pause"]:
        os.makedirs(DATA_DIR, exist_ok=True)
        open(_pause_file(), "w").close()
        print("pause requested: the running set stops after its current chunk (under a minute)")
    elif args and all(a in SETS for a in args):
        if os.path.exists(_pause_file()):
            os.remove(_pause_file())                      # starting again ends an old pause
        for a in args:                                    # a pause also stops the sets after it
            if not generate(a):
                break
    else:
        sys.exit(__doc__)
