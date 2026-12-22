"""
The timing replay (PLAN_BO.md section 9): how many minutes of fitting and choosing each refit level takes. Run once, on
the main PC, after its benchmark runs. BO's run code never imports this file.

    python3 -m bo.timing_replay

It reads one stored rehearsal log of random search (seed 71). For each step after the first 24 designs it fits the
models on the designs so far and chooses a candidate, which is thrown away. Nothing is simulated, and only minutes are
printed. The first level that takes LIMIT_MIN or less is the one to use, in the order A, B, C; else C.
"""
import json
import os
import sys
import time
import warnings

import torch

from agent.suggest import tidy
from bo import config as bc
from bo.data import Data, Row
from bo.models import Proposer

LOG = os.path.join(bc.ROOT, "results/phase5_rehearsal/random12/medium_seed71_20261221_120903/log.jsonl")
SHEET, SEED = "medium", 71
LIMIT_MIN = 30.0


def rows(path=LOG):
    out = []
    with open(path) as f:
        for e in map(json.loads, f):
            if e["event"] == "tool" and "design_id" in e["result"]:
                r = e["result"]
                worst = None if r.get("broken") else {k: s["worst"] for k, s in r["specs"].items()}
                out.append(Row(r["design_id"], tidy(e["input"]), worst))
                out[-1].key = tuple(tidy(e["input"]).values())
    return out


def minutes(level, designs, clock=time.perf_counter):
    """The region keeps its starting size and never restarts, so the models always hold every design so far."""
    data, proposer, spent = Data(SHEET, screened=True), Proposer(SEED, level), 0.0
    for n in range(bc.N_START, len(designs)):
        data.rows = designs[:n]
        t = clock()
        proposer.propose(data, bc.SIZE_START, [d.key for d in designs[:n]])
        spent += clock() - t
    return spent / 60


def main():
    torch.set_num_threads(bc.THREADS)
    warnings.filterwarnings("ignore", module="botorch|gpytorch|linear_operator|torch")
    designs = rows()
    for level in bc.REFIT:
        m = minutes(level, designs)
        print(f"refit level {level}: {m:.1f} min", flush=True)
        if m <= LIMIT_MIN:
            break
    print(f"use level {level}")
    return level


if __name__ == "__main__":
    main()
    sys.exit(0)
