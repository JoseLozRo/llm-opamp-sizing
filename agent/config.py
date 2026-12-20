"""Settings of the agent. The budget was approved by Jose 2026-12-19 (PLAN_PHASE4.md 5)."""
MODEL = "claude-sonnet-5-5"          # default; for debugging: --model claude-haiku-5-5

# USD per million tokens (platform.claude.com pricing, read 2026-12-19)
PRICES = {"claude-sonnet-5-5": {"input": 2.0, "cache_write": 2.5, "cache_read": 0.10, "output": 10.0},
          "claude-haiku-5-5": {"input": 0.10, "cache_write": 0.125, "cache_read": 0.01, "output": 0.50}}
MAX_PROMPT = {"claude-haiku-5-5": 100_000}      # above this Haiku costs 5 times more: refused
MAX_TOKENS = 6000                    # per reply, thinking included
EFFORT = "medium"
COUNT_SLACK = 1.05                   # the token count before a call is an estimate

MAX_COST_USD = 1.00
MAX_COST_CONTINUE_USD = 2.00         # paid runs with --continue only (Jose, 2026-12-20)
MAX_TIME_S = 3600
LAST_ROUND_S = 600                   # no new surrogate round when less than this is left
CLOSING_S = 180                      # kept free for the closing report

# simulations per run, surrogate rounds, full checks
BUDGETS = {"easy": {"sims": 60, "rounds": 10, "full_checks": 8}}
DEFAULT_BUDGET = {"sims": 900, "rounds": 10, "full_checks": 8}

N_CANDIDATES = 5000                  # screened per round at the hard conditions
N_SECOND = 300                       # the best of them, screened at all the sheet's conditions
N_OPTIMISTIC = 2000                  # designs per step of the final test's search
MAX_SUGGEST = 8

# runs that continue after the first PASS (--continue; PLAN_PHASE4.md 7.3)
PESSIMIST_SD = 1.0                   # suggestions are ranked by predicted power + 1 sd, as in Phase 3
FULL_CHECKS_CONTINUE = 10            # per run, the same for every method. FROZEN (Jose, 2026-12-20)
PRECHECK = (("fs", 125.0, 1.89), ("sf", -40.0, 1.89))   # highest power outside the 5 screening conditions
SCRIPT_PER_ROUND = 8                 # designs per round of the scripted baseline, fixed before any benchmark
CHECKPOINTS = {"easy": (15, 30, 45, 54)}        # simulations at which the best power so far is reported
DEFAULT_CHECKPOINTS = (200, 400, 600, 830)

# evidence for CANNOT MEET (PLAN_PHASE4.md 7, approved by Jose 2026-12-19, details 2026-12-20)
EVIDENCE_DESIGNS = 20                # different designs simulated at the screening conditions
EVIDENCE_ROUNDS = 5                  # surrogate rounds that count (methods with a surrogate only)
NEW_PER_ROUND = 2                    # a later round counts after at least this many new designs
FINAL_DESIGNS = 5                    # simulated by the program's final test; all must fail

MAX_SETTLED = 8                      # designs whose settling is measured after the verdict
