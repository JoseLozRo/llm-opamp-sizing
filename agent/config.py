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
MAX_TIME_S = 3600
LAST_ROUND_S = 600                   # no new surrogate round when less than this is left
CLOSING_S = 180                      # kept free for the closing report

# simulations per run, surrogate rounds, full checks
BUDGETS = {"easy": {"sims": 60, "rounds": 10, "full_checks": 8}}
DEFAULT_BUDGET = {"sims": 900, "rounds": 10, "full_checks": 8}

N_CANDIDATES = 5000                  # screened per round at the hard conditions
N_SECOND = 300                       # the best of them, screened at all the sheet's conditions
MAX_SUGGEST = 8
MAX_SETTLED = 8                      # designs whose settling is measured after the verdict
