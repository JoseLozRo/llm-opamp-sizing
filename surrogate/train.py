"""
Fit the final surrogate on the whole training set and save it (Phase 3, step 3.1).

Uses train.csv only (3000 pairs, 2441 ok). PM method A (chosen by cross-validation),
3 optimizer restarts per GP, 3 fits at a time with cpu_count // 3 threads each.

Run:  python3 -m surrogate.train           (about 7-10 min on 16 cores)
Out:  surrogate/models/surrogate_A.joblib  (git-ignored)
      results/phase3/train_info.json       (fit time, sizes, learned kernels)
"""
import argparse
import json
import os
import time

from surrogate import dataset
from surrogate.cv import RESULTS_DIR
from surrogate.surrogate import Surrogate


def main(pm_method="A", restarts=3, n_jobs=3):
    t = time.time()
    d = dataset.load("train")
    s = Surrogate(pm_method).fit(d, restarts=restarts, n_jobs=n_jobs)
    path = s.save()
    root = os.path.dirname(os.path.dirname(RESULTS_DIR))
    info = {**s.info, "model_path": os.path.relpath(path, root),
            "model_size_MB": os.path.getsize(path) / 1e6, "wall_s": time.time() - t,
            "train_simulations": int(len(d["i"]))}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "train_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"fitted PM method {pm_method} on {info['n_ok']} ok rows ({info['n_rows']} total) "
          f"in {info['wall_s'] / 60:.1f} min, {restarts} restarts -> {path} ({info['model_size_MB']:.0f} MB)")
    for k, ker in info["kernels"].items():
        print(f"  {k:14s} {ker}")
    return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fit and save the final surrogate.")
    p.add_argument("--pm", default="A", choices=["A", "B"])
    p.add_argument("--restarts", type=int, default=3)
    p.add_argument("--jobs", type=int, default=3)
    a = p.parse_args()
    main(a.pm, a.restarts, a.jobs)
