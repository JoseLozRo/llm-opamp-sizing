"""
Random-search baseline: no model, just random designs, each simulated at all of the
sheet's conditions and judged by check_spec.

Designs are drawn exactly like the surrogate dataset (surrogate.dataset.designs_from_unit:
5 sizes log-uniform over the same box, Rz = 0 for a third, else 0-5 kOhm), with plain
uniform random numbers from numpy's default_rng(seed). Budget = number of simulations
(one ngspice run at one condition); on the easy sheet one design costs one simulation.

    from bench.random_search import run
    rec = run("easy", budget=60, seed=201)
"""
import time

import numpy as np

from bench.runlog import evaluate_designs, make_record, sims_per_design
from sim import ngspice_sim as ns
from surrogate.dataset import designs_from_unit


def run(sheet="easy", budget=60, seed=201, simulate=ns.simulate):
    t0 = time.time()
    n = budget // sims_per_design(sheet)              # designs that fit in the budget
    rng = np.random.default_rng(seed)
    designs = designs_from_unit(rng.random((n, 6)))
    entries, _ = evaluate_designs(designs, sheet, simulate=simulate)
    return make_record("random", sheet, seed, budget, entries, time.time() - t0)
