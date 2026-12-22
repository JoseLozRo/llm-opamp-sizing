"""
Bayesian optimization (SCBO) as an extra Phase 5 method (PLAN_BO.md). Same Session, lock, verdict and output files as
bench/random12.py. BO starts without stored data; only the program's final test loads the surrogate, after the search.

    python3 -m bo.run --sheet medium --seed 51                        a final run: main PC only, after the BO freeze
    python3 -m bo.run --sheet medium --seed 71 --rehearsal --refit A  a rehearsal
Out: results/phase5_bo/ or results/phase5_bo_rehearsal/, <sheet>_seed<N>_<time>/{summary.json, log.jsonl}
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

from agent import config as cfg
from agent.tools import Session
from bench import phase5
from bench.random12 import LazySuggester
from bench.record import finish, report_columns, result_text, write_summary
from bo import config as bc
from bo.models import Proposer
from bo.search import search


def bo_fingerprint():
    """(SHA-256 over every file in bo/ that git does not ignore, those of them that are untracked), without
    bo/frozen.json. Same recipe as bench.phase5.fingerprint, but untracked files are hashed too."""
    names = lambda *a: [p for p in (phase5._git("ls-files", "-z", *a, "--", "bo") or "").split("\0")
                        if p and os.path.join(phase5.ROOT, p) != bc.FROZEN_FILE]
    untracked = sorted(names("--others", "--exclude-standard"))
    h = hashlib.sha256()
    for path in sorted(set(names()) | set(untracked)):
        full = os.path.join(phase5.ROOT, path)
        h.update(path.encode() + b"\0" + (phase5.sha256(full) if os.path.exists(full) else "missing").encode() + b"\n")
    return h.hexdigest(), untracked


def stamp():
    """The benchmark's stamp plus BO's own code and packages."""
    code, untracked = bo_fingerprint()
    return {**phase5.stamp(), "bo_sha256": code, "untracked_bo": untracked,
            "bo_versions": {p: importlib.metadata.version(p) for p in ("botorch", "gpytorch", "linear_operator", "torch", "scipy")}}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sheet", required=True, choices=phase5.SHEETS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--rehearsal", action="store_true", help=f"seed {bc.REHEARSAL_SEED}, into results/phase5_bo_rehearsal/")
    p.add_argument("--refit", choices=tuple(bc.REFIT), help="rehearsals only; final runs read it from bo/frozen.json")
    a = p.parse_args(argv)
    if a.rehearsal:
        if a.seed != bc.REHEARSAL_SEED or a.refit is None:
            p.error(f"a rehearsal needs --seed {bc.REHEARSAL_SEED} and --refit")
    else:
        if a.seed not in bc.SEEDS or a.refit is not None:
            p.error(f"a final run needs a seed from {bc.SEEDS[0]} to {bc.SEEDS[-1]} and no --refit")
        a.refit = bc.frozen_refit()
        if a.refit not in bc.REFIT:
            p.error("no refit level in bo/frozen.json: final runs start after the BO freeze (PLAN_BO.md, step 6)")
    return a


def main(argv=None):
    a = parse(argv)
    with phase5.lock(f"{a.sheet} seed {a.seed} {bc.METHOD}"):    # the benchmark's own lock, for rehearsals too
        return _main(a)


def _main(a):
    run_stamp = stamp()                                          # the code the run starts with, before any simulation
    torch.set_num_threads(bc.THREADS)
    warnings.filterwarnings("ignore", module="botorch|gpytorch|linear_operator|torch")
    start = time.time()
    folder = os.path.join(bc.OUT_REHEARSAL if a.rehearsal else bc.OUT, f"{a.sheet}_seed{a.seed}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(folder)
    with open(os.path.join(folder, "log.jsonl"), "w") as f:
        def log(e):
            f.write(json.dumps({"t": round(time.time() - start, 1), **e}) + "\n")
            f.flush()
            if e["event"] == "tool":
                print(f"{time.time() - start:6.0f} s  {e['result'].get('error') or e['result'].get('verdict')}, {e['sims']} sims", flush=True)
        log({"event": "start", "method": bc.METHOD, "sheet": a.sheet, "seed": a.seed, "continue": True, "refit": a.refit})
        deadline = start + cfg.MAX_TIME_S
        session = Session(a.sheet, LazySuggester(a.sheet, a.seed), lambda: deadline - time.time(),
                          uses_surrogate=False, keep_going=True)
        why, done = search(session, np.random.default_rng(a.seed), Proposer(a.seed, a.refit), deadline=deadline, log=log)
        out = finish(session, why, log)
        wall = time.time() - start
        out.update(method=bc.METHOD, sheet=a.sheet, seed=a.seed, paid=False, model=None, replies=0,
                   replies_without_reason=0, usd=0.0, calls=[], wall_s=wall, redrawn_unbuildable=done.redrawn)
        out["stamp"] = run_stamp
        out["bo"] = {"refit": a.refit, "restarts": done.restarts, "failed_fits": done.proposer.models.failed_fits,
                     "limits": done.data.limit, "region_size": done.region.size}
        write_summary(folder, {**out, "report_columns": "pending"})
        print(f"\n{out['verdict']} ({out['stopped_by']}): {out['sims']} sims, {out['designs']} designs, "
              f"{out['full_checks']} full checks, {wall / 60:.1f} min\n{folder}", flush=True)
        columns = report_columns(session, out["best_design"])
        columns["wall_s"] = round(time.time() - start - wall, 1)
        log({"event": "report_columns", **columns})
        write_summary(folder, {**out, "report_columns": columns})
        print(result_text(session, columns), flush=True)


if __name__ == "__main__":
    sys.exit(main())
