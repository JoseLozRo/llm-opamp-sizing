"""
Settings of the BO method (PLAN_BO.md section 6). Final at 10:30 on 2026-12-22, before any Phase 5 result except the
seed-71 rehearsal. The three points of section 12 were settled at about 10:56, after Jose had seen one live log (the
script on medium, seed 52: verdicts and simulation counts, no power values); the choices don't depend on it.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHOD = "SCBO (BoTorch), added after the freeze"
OUT = os.path.join(ROOT, "results/phase5_bo")
OUT_REHEARSAL = os.path.join(ROOT, "results/phase5_bo_rehearsal")
FROZEN_FILE = os.path.join(ROOT, "bo/frozen.json")       # outside the BO hash, like bench/frozen.json
SEEDS = (51, 52, 53, 54, 55)
REHEARSAL_SEED = 71

N_START, N_START_EASY = 24, 12                           # starting designs, also after a restart
THREADS = 4

# models
LENGTHSCALE = (0.005, 4.0)
NOISE = (1e-8, 1e-3)
REFIT = {"A": 1, "B": 4, "C": 8}                         # designs between two fits
BROKEN_MIN = 1.0                                         # lowest constraint value of a broken design, before bilog

# region and candidates
SIZE_START, SIZE_MIN, SIZE_MAX = 0.8, 0.5 ** 7, 1.6
SUCCESSES, FAILURES = 3, 12                              # in a row, before the region grows / shrinks
MIN_GAIN = 0.001                                         # a success has at least 0.1% less power than the centre
N_CANDIDATES, MAX_DRAWS = 2400, 10

GROUP = 8                                                # designs between two rounds of full checks


def frozen_refit():
    """The refit level in the last entry of bo/frozen.json, None before BO is frozen (step 6)."""
    try:
        with open(FROZEN_FILE) as f:
            return json.load(f)[-1]["refit"]
    except FileNotFoundError:
        return None
