# About the run folders

**"fake" in a folder name does not mean fake results.** It is an old internal name for a scripted run (no LLM): a fixed
script takes the place of Claude. Example: `phase5/script/medium_seed52_fake_continue_20261222_103107`.

In every such folder:
- No LLM was used, no API call was made, and nothing was paid.
- All circuit simulations are real ngspice simulations, with the same simulator and pass/fail checks as the paid agent runs.
- The script chooses designs with the surrogate, a model trained on earlier ngspice simulations. Its predictions
  (`surrogate_suggest` in the logs) are not simulations, and they never decide a PASS.
- The token counts and `estimated_usd` values in `summary.json` are rough estimates from text length, not real usage.

There are 32 of these folders: 20 in `phase5/script/`, 4 in `phase5_rehearsal/script/` and 8 in `phase4/agent/`. The 8
Phase 4 runs used the older slew definition (steepest slope), before it changed on 2026-12-19 (PLAN_PHASE4.md 4.10).

**Why the names were kept:** the frozen benchmark code creates them. Changing that code would change its recorded hash,
and renaming the folders would break the paths in the result tables and in the recorded file list.
