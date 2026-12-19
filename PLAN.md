# LLM Design Agent for Op-Amp Sizing — Plan of Action

## Goal
Build a Python agent that uses an existing LLM (through an API) as its "brain." Given a spec sheet, it sizes a SKY130 two-stage op-amp in ngspice until the design passes **every spec at every PVT corner**. It must keep a readable log of why it made each change.

The agent is the top layer of a stack Jose builds himself:
`ngspice testbench → spec checker → surrogate model (GP) → LLM agent`

## Definition of done (final check)
The project is done when all of these are true:
1. On a **medium spec sheet**, the agent reaches a design that passes all specs across 5 corners × 3 temps × 3 supplies, in at least 4 of 5 runs.
2. Every "PASS" the agent claims is backed by a real ngspice run. No model-only claims.
3. It's benchmarked against three baselines: random search, surrogate-only optimizer, and a hand gm/ID design. The report covers success rate, simulations used, run time and API cost.
4. A README lets someone else rerun everything with one command.
5. Jose can explain every block, including why the agent made its key decisions, without notes.

## Target spec sheet (medium)
```yaml
goal: minimize power_uW
specs:
  gain_dB: ">65"
  gbw_MHz: ">20"
  pm_deg: ">60"
  slew_V_per_us: ">10"
  swing_V: ">1.2"          # out high - out low
  cmrr_dB: ">60"
  psrr_dB: ">50"
constraints:
  power_uW: "<300"
  load_pF: 2
conditions:
  vdd: [1.71, 1.8, 1.89]
  temp_C: [-40, 27, 125]
  corners: [tt, ff, ss, fs, sf]
knobs: [W_in, L, Itail, W6, Cc, Rz]   # Rz = nulling resistor, may be 0 (off)
```
There will also be an **easy** sheet (gain, GBW, PM, power at tt only) and a **hard** sheet (medium plus noise < 30 nV/√Hz and offset σ < 2 mV from Monte Carlo).

## Phases, with a check gate for each
A phase is done only when its check passes.

### Phase 0: Baseline on Jose's home desktop, WSL Ubuntu (½ day)
- Download the SKY130 models (see SETUP.md) and run one known sizing with `ngspice_sim.py`.
- **Check:** the known point reproduces the cloud results (W_in 3.27, L 0.429, Itail 17.3, W6 55.4, Cc 0.633 → about 67.4 dB, 28.0 MHz, 61.4°, 231 µW) within 0.5 dB, 3% and 2°.

### Phase 1: Full testbench (3–4 days)
- Add measurements: slew rate (transient step in unity gain), output swing (DC sweep), CMRR and PSRR (AC with the source on VCM or VDD), and input noise (`.noise`).
- Add a corner/temp/VDD sweep argument and the Rz knob (Rz = 0 means off). Corners need the ff/ss/fs/sf model files too.
- Log why each failed run failed (no UGF found, convergence error, device not saturated) instead of only returning NaN.
- **Checks:**
  - Each new measurement agrees with a hand calculation on one design within about 20%. For example, slew ≈ Itail/Cc and CMRR is in a sensible range.
  - With Rz ≈ 1/gm6, PM improves compared with Rz = 0. This confirms the RHP-zero fix works in the testbench.
  - Fewer than 5% of runs fail on a random sample of 50 designs.

### Phase 2: Spec checker (1 day)
- `check_spec(results, spec) → report`: pass/fail per spec per condition, worst-case margin and the failing corner.
- **Check:** unit tests with hand-made results (all pass, one fail, NaN input) give the right verdicts.

### Phase 3: Surrogate hardening (3–4 days)
- Train on corner data. Predict worst-case specs, or add the corner as an input.
- Fix PM: predict phase at UGF or the pole/zero locations, or add a stable/unstable classifier.
- **Checks on held-out data:**
  - MAE gain < 1.5 dB, log10 GBW < 0.05, PM < 5°
  - Stability/feasibility classifier > 90% accurate
  - The surrogate-only optimizer passes the **easy** sheet in 4 of 5 runs

### Phase 4: Agent v1 (4–5 days)
- **LLM:** an API model with tool calling (for example a Claude Sonnet or Haiku model). Check current pricing first.
- **Tools the agent may call (nothing else, no shell access):**
  - `simulate(sizes, conditions)` runs ngspice
  - `check_spec(results)`
  - `surrogate_suggest(spec, n)` returns candidate sizings
  - `set_topology(rz_on)`
  - `get_history()`
- **Loop:** read spec → ask surrogate for candidates → simulate at worst corners first → read check report → decide (adjust sizes, enable Rz, change the range, or retrain the surrogate) → repeat.
- **Guardrails:** cap simulations per run (e.g. 300), cap API spend per run (e.g. $1), cap wall time. The agent may only report PASS if `check_spec` on full-PVT simulation says PASS.
- Save a log with each decision and its one-line reason.
- **Checks:**
  - Passes the easy sheet in 5 of 5 runs.
  - Never claims PASS without a full-PVT simulation. Test this by giving it a spec that's impossible on purpose; it must report "cannot meet" with the best margin found.
  - Stays under the simulation and cost caps.

### Phase 5: Benchmark (2–3 days)
- 3 spec sheets × 4 methods (random, surrogate-only, agent, hand gm/ID) × 5 runs each.
- Metrics: success rate, simulations to first pass, final power, wall time, API cost.
- Added 2026-12-19: a no-LLM script as the surrogate-only baseline, a "continue after first PASS to lower power" mode for every method, and comparison on lowest worst-case power within the same budget. Details in `PLAN_PHASE4.md` section 7.
- **Check:** results table and plots are complete. Whatever the outcome, report it honestly. If the agent doesn't beat surrogate-only, explain why; that's still a valid finding.

### Phase 6: Write-up (2 days)
- README: architecture diagram, spec sheets, results table, convergence plots, one annotated agent log, limitations.
- **Check:** a fresh clone with only SKY130 installed runs `python run_benchmark.py --sheet easy` and reproduces the easy results.

## Timeline (winter break)
| Dates | Phase |
|---|---|
| Dec 18–19 | P0 |
| Dec 20–24 | P1 |
| Dec 26–27 | P2 |
| Dec 28–31 | P3 |
| Jan 1–5 | P4 |
| Jan 6–9 | P5 |
| Jan 10–12 | P6 |

## Risks and fallbacks
- **PM stays hard to predict:** use the classifier plus worst-corner simulation, and let the agent rely more on real simulations.
- **API cost or access problems:** swap in a small local open model, or run the agent loop with a rule-based "planner" as a baseline.
- **Agent adds little over surrogate-only:** keep it honest. The value is then the reasoning log and topology decisions (like Rz), not raw speed.
- **Runtime:** about 2 s per sim × 45 conditions makes full-PVT checks expensive. Simulate only the worst 3–5 corners during the search, and do the full PVT sweep only before claiming PASS.

## Repo layout (target)
```
opamp-agent/
  sim/ngspice_sim.py, testbench templates
  spec/specs_easy.yaml, specs_medium.yaml, specs_hard.yaml, check_spec.py
  surrogate/surrogate.py
  agent/agent.py, tools.py, prompts.md
  bench/run_benchmark.py, results/
  tests/
  README.md
```

## Sharing rules
SKY130 is public, so the scripts, plots and results are shareable. Never commit API keys; use an environment variable and add `.env` to `.gitignore`.
