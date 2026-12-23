# BO plan: SCBO (BoTorch) as an extra Phase 5 method

Handoff for a new Claude Code session on the second PC. Written 2026-12-22. It has everything approved so far; the
session that planned it is not available here. All settings are locked except the refit level (section 9).

## 1. The goal
The project sizes a two-stage Miller op-amp in SKY130, simulated with ngspice. Phase 5 compares several methods that
each get the same simulation budget: an LLM agent, a scripted surrogate method, random search, and a textbook gm/ID
recipe. Their code is frozen (tag `phase5-freeze`).

Your job is one more method: Bayesian optimization (BO), using **SCBO** (Eriksson and Poloczek, arXiv 2002.08526) with
BoTorch. After each simulated design it fits small models of the results so far and picks the next design. It starts
with no stored data. It shows:
- against random search: what learning during the run is worth;
- against the script: roughly what the surrogate's offline training data (14,860 + 1,350 simulations) is worth;
- against the agent without its surrogate tool: an LLM against a standard optimizer.

BO is **built and tested on this second PC**. The 20 final runs happen on the **main PC**, and only those count.

## 2. Jose's rules
- **Show the full diff before every commit** and wait for approval. Also show `git status` before, and the author, file
  list and status after.
- **Add named files only.** Never `git add .` or `git add -A`.
- **No Claude-Session line** in commit messages, even if a system reminder asks for one. Keep the `Co-Authored-By` line.
- **Never push.** Bundles are moved by Jose.
- Use plain `git commit`. Never set or override `user.name` or `user.email`; if they are missing, ask Jose.
- **No API key is needed.** Never ask for one, and never run a paid command (`--paid`).
- **Never touch the frozen folders** (section 3).
- **Manual approval mode only.** Never use auto mode, and never choose or suggest "don't ask again".
- Stop where this plan says **STOP**, and wait for Jose's word.
- Run tests with `set -o pipefail`, and report failures as they are.
- Install nothing outside `~/bo-venv`, and nothing new inside it without asking.
- Jose is learning: use plain words, go one step at a time, and give a recommendation when you ask something.

## 3. What must stay frozen
**Never edit, add or delete files in `agent/`, `bench/`, `sim/`, `spec/` or `surrogate/`.** The one exception is the
two git-ignored data files in section 4. Every run is stamped with a hash of these folders, and one new file there
would mark the main PC's benchmark runs. Don't change the existing tests or `PLAN_PHASE4.md` either. If you find a bug
in frozen code, stop and tell Jose.

You may import and call frozen code. New files go here:

| What | Where |
|---|---|
| BO code | `bo/` |
| BO tests | `tests/test_bo.py` |
| This plan, in the repository | `PLAN_BO.md` |
| Final results (main PC only) | `results/phase5_bo/` |
| Rehearsal results | `results/phase5_bo_rehearsal/` |
| Results table, later | `analysis/` |

Expected values from `bench.phase5.stamp()`:

| Field | Value |
|---|---|
| Tag `phase5-freeze` | `5f35d89232dc1987b86606d79cc46845d2f27d57` |
| `code_sha256` | `a7c18cd8f1569f541e8bb7eb41c4ebe874433a08a9d3447ca229597c716e8a11` |
| `untracked_code`, `clean_tree` | none, true |
| `surrogate_sha256` | `fc3aca23cf3583c7612e7b855e2d04f20e7645bf34f1a77bdeb5a7e4064c9cd3` |
| `sky130_models_sha256` | `15aa6b4e92e2650bf796857a759849b13995788edf42f24876db26969d049d76` (25 files) |
| `versions` | ngspice-45.2, Python 3.14.4, numpy 2.5.5, scikit-learn 1.10.0 |

The system file `/usr/share/ngspice/scripts/spinit` on the main PC has SHA-256
`963181b37ae3ab514fb74672133e63621cfd762171735e459dd4fde7035e6367`. There should be no `.spiceinit` in the home folder
or the project.

## 4. Environment on this PC
- i5-10400F (6 cores), 16 GB, GTX 1660 (not used), Ubuntu 26.04.1.
- Python: `~/bo-venv/bin/python`, for everything (tests, `Session`, final test, BO). Installed versions are listed in
  `~/bo-venv-versions.txt`.
- **Already done:** transfer hashes OK, clean clone at `5f35d89`, dry run and install with the exact pins, and BoTorch
  fits and samples. The scikit-learn fallback is therefore not needed; if BoTorch fails later, stop and tell Jose.
- Files outside git, from `~/bo-transfer`, that belong in the clone at the same relative paths:
  - `pdk.tar.gz`, unpacked in the project root (gives `pdk/`);
  - `surrogate/data_v2/model_v2.joblib`: for the program's final test and the stamp;
  - `surrogate/data/train.csv`: only so that some frozen tests aren't skipped.
- `test.csv` was left out on purpose. Never ask for it or recreate it.

## 5. Frozen code to reuse
`bench/random12.py` is the closest example: BO should have the same structure and output.

| Need | Use |
|---|---|
| Budget, screen, pre-check, full checks, refusals | `agent.tools.Session(sheet, suggester, time_left, uses_surrogate=False, keep_going=True)` |
| Simulate a design | `session.simulate({**knobs, "conditions": []})` for the screen; `list(session.every)` for a full check |
| Raw results of design i | `session.designs[i]["results"]` (condition number -> result) |
| Surrogate, loaded only by the final test | `bench.random12.LazySuggester` |
| Starting designs | `bench.random12.draw(rng)` with `numpy.random.default_rng(seed)` |
| 0-1 coordinates and back | `surrogate.dataset_v2.coords`; `agent.suggest.at_coords` |
| Rounding | `agent.suggest.tidy` |
| Can it be built? | `surrogate.dataset_v2.reject_reason` (None = yes) |
| Limits with the screen's PM margin | `spec.screening.screening_limits(sheet)`; on easy, the sheet's own limits |
| Verdict and output files | `bench.record`: `finish`, `report_columns`, `write_summary`, `result_text` |
| Lock and stamp | `bench.phase5.lock` (the benchmark's own lock file), `bench.phase5.stamp()` |

Take the stamp at the start, before any simulation. Add to it: a hash of `bo/` (without `bo/frozen.json`), untracked
files in `bo/`, and the versions of botorch, gpytorch, linear_operator, torch and scipy.

## 6. Locked settings
Don't change any value here. If one can't work, stop and tell Jose.

### Protocol

| Setting | Value |
|---|---|
| Label | "SCBO (BoTorch), added after the freeze" |
| Sheets and seeds | easy, medium, impossible_gbw, impossible_conflict; seeds 51-55; 20 runs |
| Budget | 900 simulations (830 usable); easy 60 (54 usable) |
| Full checks, time | 10; 60 min, with the last 3 min kept for closing |
| Screen, pre-check, final test, verdict | Frozen `Session`, `uses_surrogate=False`, `keep_going=True` |
| CANNOT MEET | 20 different designs plus the final test, as for random search |
| Offline data used by BO | None (section 7) |
| Crash or Ctrl-C | A PASS already found is kept, as in `random12` |

### Software

| Setting | Value |
|---|---|
| Frozen versions | Python 3.14.4, ngspice-45.2, numpy 2.5.5, scikit-learn 1.10.0 |
| Also pinned | scipy 1.18.1, joblib 1.6.0, PyYAML 6.0.3, threadpoolctl 3.8.0, narwhals 2.31.0. The frozen code needs them; they don't affect the search. |
| BO packages | botorch 0.18.1, gpytorch 1.15.2, linear_operator 0.6.1, torch 2.15.0+cpu |
| Hardware | CPU only, 4 PyTorch threads, 64-bit numbers |
| Random seeds | The run's seed for numpy, PyTorch and the Sobol sequence |

### Data given to the models

| Setting | Value |
|---|---|
| Knob scale | 0-1 over the frozen box: log scale, Rz linear |
| Value per spec | Worst over the 5 screening conditions (1 on easy), from the raw simulated values |
| Goal | Maximize -log(power), because BoTorch maximizes |
| Constraints | Every limit on the sheet, power included. For a ">" limit: (limit - value) / the sheet's own limit; for "<": (value - limit) / the sheet's own limit. Above 0 = fails. After a limit moves, the moved limit goes in the top part only. |
| Constraint transform | bilog: sign(c) x ln(1 + abs(c)) |
| PM limit | 62.5 deg on screened sheets, 60 deg on easy |
| Broken design | A design not measured as "ok" at every screening condition. Its values are worked out again at every fit from the valid designs the models are using: each constraint = the worst among them, at least 1.0 (before bilog); power = the highest among them. A design whose full check finds a broken condition counts as broken from then on: no limit moves for a spec without a worst value, the region centre is picked again, and size and counters stay as they were. |
| No valid design yet | After the starting designs, keep drawing from the same random stream, with no fitting, until one is valid. These count as simulations and towards the groups of 8. The same applies after a restart. |

### Models

| Setting | Value |
|---|---|
| Type | One `SingleTaskGP` for the goal and one per constraint |
| Kernel | Scaled Matern 5/2, one length scale per knob, limits 0.005-4.0 |
| Noise | 1e-8 to 1e-3 |
| Outputs | Standardized |
| Fitting | `fit_gpytorch_mll`, BoTorch defaults |
| Refit | Level A: after every design. B: every 4 designs. C: every 8. Between refits, new data is added without refitting. One level for all 20 runs, chosen by the timing replay (section 9). |
| Refit after a limit move | Always, before the next choice, also at levels B and C |

### Search

| Setting | Value |
|---|---|
| Starting designs | 24 (12 on easy): random search's first ones for that seed |
| Designs per step | 1 |
| Region centre | The cheapest design that meets BO's limits; if none, the smallest total miss (sum of the constraints above 0). After a restart, only designs since the restart count. |
| Region | Centre +/- half the size, cut at 0 and 1; the same size for every knob, NOT scaled by length scales |
| Region size | Start 0.8, minimum 0.5^7 (0.0078), maximum 1.6 |
| Grow | x2 after 3 successes in a row (the paper's value; the BoTorch tutorial uses 10) |
| Shrink | /2 after 12 failures in a row |
| Success | The first design to meet BO's limits; after that, at least 0.1% less power than the centre; before it, a smaller total miss. Anything else is a failure. |
| Restart | Below the minimum size: 24 new random designs (12 on easy) from the same random stream; the models and the region centre use only designs since the restart. Tried designs, moved limits, the best PASS and all budgets still cover the whole run. |
| Candidates | Sobol points in the region, all knobs moved, 2,400 per draw. Each is rounded to 4 significant digits; designs already tried in this run and unbuildable ones are removed, until 2,400 remain or 10 draws are used. The models judge the rounded designs. If none remain, one random untried design. |
| Choice | Constrained Thompson sampling (`ConstrainedMaxPosteriorSampling`) |

### Full checks, limit moves and stopping

| Setting | Value |
|---|---|
| When | After every 8 new designs, starting designs included (the frozen script's rule) |
| Which | Every design of the group that passes the frozen screen and isn't fully checked, cheapest first |
| Minimum saving | None |
| Group closed early | If another design would leave fewer than 40 simulations and one is waiting for its check |
| Easy sheet | No full checks: its one condition is the whole check |
| Pre-check refuses a design | As the script: the 2 simulations count, no full check is used, the design is never sent again, and BO goes on to the next cheapest in the group |
| BO's data after a refusal | The design keeps its screening values and can still be the region centre. No limit moves; it is neither a success nor a failure. BO's models don't use the 2 pre-check results. |
| Other free refusals (power not below the best PASS, no room) | As the script: not asked again |
| After a failed full check | The failed spec's limit moves by the largest gap seen in the run between its screening and 45-condition worst values. The moved limit is the sheet's limit made stricter by that gap, but never looser than the screen's limit (PM: a gap of 1.5 keeps 62.5 deg, a gap of 4 gives 64). Used for BO's choices only, never for the screen or the verdict. |
| When a limit moves | After all of the group's checks: recompute the constraints of every earlier design from its raw simulated values, then pick the region centre again |
| Region after a limit move | Size and both counters stay as they were; the move is neither a success nor a failure. The next design is compared with the new centre. |
| Stops at | Time cap, simulation cap, no full checks left, or 20 tool errors in a row |

### Differences from the published method, to state in the report
- log(power) instead of the paper's rank transform.
- The starting designs come from random search, not Sobol.
- Our own rules for broken, repeated and unbuildable designs, and for failed full checks.
- BO was added after the freeze, and its author had seen earlier results of this circuit.

## 7. The stored-data rule
**BO code must never read `train.csv` or any stored results, and a test must prove it.** That covers `surrogate/data/`,
`surrogate/data_v2/` and everything in `results/` except the run's own output folder.

Two exceptions:
1. **The final test.** After BO's search has ended, the frozen `Session` may load the surrogate for its CANNOT MEET
   test, as it does for random search. BO never sees its predictions.
2. **The timing replay** (section 9). A separate script that BO's run code never imports. It reads one stored rehearsal
   log and prints only minutes.

Not an exception, but the test must allow for it: the stamp at the start reads files only to hash them, including the
surrogate file. The gm/ID table `sim/gmid_table.json` is part of the frozen simulator, and every method uses it.

This also applies to you: the clone holds older results in `results/`. Don't use them to choose or adjust a setting.

## 8. Tests (`tests/test_bo.py`, with fake simulations)
1. The budget, full-check and time caps hold, and the last 3 minutes are kept.
2. A crash or Ctrl-C keeps a PASS already found; without a PASS the error is raised.
3. The same seed gives exactly the same run twice.
4. The starting designs are random search's first 24 (12 on easy) for that seed.
5. Of two designs that both pass, BO picks the lower-power one, both as region centre and in the sampling step.
6. A design already tried, after rounding, is never chosen again.
7. Broken designs' values change when a worse valid design arrives.
8. With no valid design nothing is fitted; with exactly one, fitting works.
9. A limit move recomputes every earlier design and picks the centre again, with size and counters unchanged. A PM gap of
   1.5 keeps 62.5 deg and a gap of 4 gives 64. A design with a broken condition in its full check moves no limit for a
   spec without a value and can't stay the centre.
10. The region grows after 3 successes, shrinks after 12 failures, and restarts below the minimum size.
    After a restart, the models and the centre use only designs since the restart.
11. Full checks follow the groups of 8, cheapest first, and a group closes early when it should.
12. After a pre-check refusal: 2 simulations are counted, the next cheapest is tried, the refused design isn't sent again.
13. **Stored-data rule:** record every file opened (for example with `sys.addaudithook`, in its own process) from the end
    of the stamp to the end of the search. None is in the forbidden folders. Also check that BO's run code doesn't
    import the timing replay.
14. The stamp is taken before the first simulation and holds the BO hash and package versions.
15. `summary.json` has the same structure as random search's, and the lock is released at the end.
16. The frozen code hash is still `a7c18cd8...`.

## 9. The timing replay
It chooses refit level A, B or C without running or tuning BO. It runs on the **main PC**, after its benchmark runs.
- It reads `results/phase5_rehearsal/random12/medium_seed71_20261221_120903/log.jsonl` (in git): 166 designs, 8 specs,
  the most fitting a run can need.
- For each step after the first 24 designs, it fits the models on the designs so far and chooses a candidate, which is
  thrown away. It simulates nothing.
- It prints only minutes: no design, power or verdict.
- The first level that takes **30 min or less** is used, tried in the order A, B, C. If C is also over, C is used and
  the 60 min cap ends runs as usual.

## 10. Steps
1. **Finish the setup here.** Put the files from section 4 in place. Check the stamp values in section 3 and the
   `spinit` hash. Run all 277 frozen tests in the venv (1 expected failure), split into groups with **at most 2 running at once**, because this PC has
   16 GB of memory. Then, by hand
   and not in BO code, re-simulate 3 designs from the rehearsal log in section 9 and compare them with the stored
   values. Report everything. **STOP.**
2. **Build.** Make a branch `bo` from the tag. Write `PLAN_BO.md` (a copy of this file), `bo/` and
   `tests/test_bo.py`, using fake simulations only. Run the new and the frozen tests. Show the full diff. **STOP**
   before the commit.
3. **Rehearse** on seed 71, all 4 sheets, once Jose says to start. It looks for bugs, not better settings. Any setting
   change needs Jose's approval and is recorded in `PLAN_BO.md` with its reason. Report. **STOP.**
4. **Bundle** the branch for the main PC. Jose moves it, and it is brought in between runs there, never during one.
   **STOP: this PC's work ends here.**
5. **Main PC,** after the free and paid benchmark runs: make the venv with the same pins, check the hashes, run all
   tests, then do the timing replay. **STOP.**
6. **Freeze BO:** the refit level, an entry in `bo/frozen.json` and the local tag `phase5-bo-freeze`. Record
   there: when the settings were locked on Dec 22, 2026, and which Phase 5 results had been seen by then (the timeline in
   section 12). Only the refit level stays open, and the 30 min rule decides it. **STOP.**
7. **The 20 final runs** on the main PC, one at a time, on Jose's word. Runs from this PC never go in the table: small
   rounding differences between processors can send BO down another path.

Jose sees the paid results as they print. No setting may change because of any Phase 5 result.

## 11. Settled points
Jose approved both on Dec 22, 2026, and they are now in section 6:
1. where a PM limit moves from ("After a failed full check");
2. a full check that fails because a condition is broken ("Broken design").

Nothing else is open except the refit level (section 9).

## 12. Settled while building (step 2)
**What had been seen, and when (Dec 22, 2026).** The main PC's live Phase 5 log was open on Jose's screen from about
9:41. It shows power values.

| Time | What was settled | Phase 5 results already on screen |
|---|---|---|
| 9:43 | The main settings | Some easy results; no medium run had finished |
| 10:26-10:30 | Three additions to sections 1-11: how a PM limit moves (the sheet's limit plus the gap, never looser than the screen's); what happens when a full check finds a broken condition; the region centre uses only designs since a restart | Also the medium hand run and the script on medium, seed 51 (86.6 uW) |
| 10:56 | The three points below | Also the script on medium, seed 52 (90.9 uW) |

No choice was based on these results. The record at the BO freeze (section 10, step 6) must give this timeline.

This corrects the first version of this section and of step 6, which said that sections 1-11 were settled before any
Phase 5 result was seen, and that the log showed no power values. Both were wrong.

Sections 1-11 did not cover these; Jose decided them:
1. **A model fit that fails** (BoTorch: "All attempts to fit the model have failed"; 1 of about 830 fits on made-up
   data). That model keeps its last successfully fitted settings (mean, scale, length scales, noise) with all the new
   data, and is fitted again at the next refit. Never fitted since the start or the last restart: BoTorch's starting
   values. Every case is logged and counted in `summary.json`.
2. **Total miss** (section 6, "Region centre" and "Success") is summed **before** the bilog transform.
3. **A full check with a broken condition** (status not "ok"): no spec has a worst value over the 45 conditions, even if
   the simulator returned numbers. The check moves no limit and adds no gap; the design counts as broken from then on.
   If it was the only valid design, the rule "No valid design yet" applies again: random designs, no fitting, until one
   is valid.

**Bug fix after an outside review (Dec 22, 2026, about 21:15).** This is a bug fix to match the locked rule, made after
all 69 Phase 5 results were seen and not prompted by any of them. No setting changed.
- **The rule:** a design that turns out broken in its full check gets new values, so the models are refitted before the
  next choice, at every refit level.
- **The bug:** the search (`bo/search.py`) forced that refit only if a condition's status was not "ok". `bo/data.py` also
  counts a design as broken if a value is missing or not finite, or if its worst power is not above 0. In those cases
  levels B and C went on without the refit. Level A refits after every design, so it was not affected.
- **The fix:** the search now uses the flag that `bo/data.py` sets.
- **Tests added:** this case at level B; the timing replay reading its real log; the surrogate is not asked before the
  search ends.

## 13. The BO freeze (step 6, Dec 23, 2026)
**All 69 Phase 5 results had been seen before this freeze. The last bug fix also came after them. No setting was chosen
because of a result.**

| Frozen | Value |
|---|---|
| Refit level | **A** (after every design): 15.8 min in the timing replay on the main PC, limit 30 min. B and C were not run. |
| BO code | `bo_sha256` `00dd1ddce5e800a9fa7418ae6f30474f7c29d9d3ed7b249bef5fb87168d074f0`, at commit `121ee46` |
| Benchmark code | `code_sha256` `a7c18cd8f1569f541e8bb7eb41c4ebe874433a08a9d3447ca229597c716e8a11`, unchanged since `phase5-freeze` |
| Tag | `phase5-bo-freeze` (local) |

**What had been seen, and when (Dec 22, 2026):**

| Time | What was settled or done | Phase 5 results already seen |
|---|---|---|
| 9:43 | The main settings | Some easy results; no medium run had finished |
| 10:26-10:30 | Three additions to sections 1-11 (section 12) | Also the medium hand run and the script on medium, seed 51 (86.6 uW) |
| 10:56 | The three points in section 12 | Also the script on medium, seed 52 (90.9 uW) |
| 20:54 | The last of the 69 Phase 5 runs ended | All 69 |
| About 21:15 | The last bug fix (section 12), committed at 21:19 as `121ee46` | All 69 |
| 21:29-21:45 | The timing replay | All 69 |

- The bug fix made the code match a rule that was already locked. It changed no setting.
- The refit level was the only setting still open. The 30 min rule, locked before the replay, decided it. The replay read
  a stored seed-71 rehearsal log of random search, not a Phase 5 result, and printed only minutes.

**Checks on the main PC before the freeze:** all 26 package versions match `~/bo-venv-versions.txt`; Python 3.14.4 and
ngspice-45.2; the surrogate, SKY130 and `spinit` hashes match section 3; 277 frozen tests (1 expected failure) and 53 BO
tests pass; the 140 files in `results/phase5/` are unchanged.
