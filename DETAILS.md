# opamp-agent

An LLM-driven agent that sizes a SKY130 two-stage Miller op-amp in ngspice until it meets
a spec sheet at every PVT corner. Stack: ngspice testbench (`sim/`) → spec checker
(`spec/`) → Gaussian-process surrogate (`surrogate/`) → LLM agent (Phase 4).
See `PLAN.md` for the phases and `SETUP.md` for installation. This README is filled in
fully in Phase 6.

## Surrogate dataset (Phase 3)

The training data is not stored in git. It is regenerated from fixed seeds:

```bash
python3 -m surrogate.dataset all      # about 30 min on 16 cores; resumes if interrupted
```

| Set | Size | Seed | What it is |
|---|---|---|---|
| `train` | 3,000 (design, condition) pairs | 11 (conditions: 1011) | random design, one random condition of the 45; used for fitting and cross-validation |
| `test` | 1,000 pairs | 12 (conditions: 1012) | same recipe, held out; used **only** for the final Phase 3 gate numbers |
| `worstcase` | 30 designs × 45 conditions = 1,350 pairs | 13 | full PVT per design, to measure worst-case prediction error |

Designs: Latin hypercube over W_in 1–20 µm, L 0.15–2 µm, Itail 5–50 µA, W6 2–60 µm,
Cc 0.3–3 pF (log scale), and Rz = 0 for a third of designs, else uniform 0–5 kΩ.
Conditions: corners tt/ff/ss/fs/sf × −40/27/125 °C × 1.71/1.8/1.89 V.
Each pair runs the medium sheet's analyses (gain, GBW, PM, power, CMRR, DC PSRR at 1 Hz,
slew, swing; no noise). Every result is kept, including `bad_op` and `fail`.
Files: `surrogate/data/{train,test,worstcase}.csv`.

Result of the run (about 28 min on 16 cores):

| Set | ok | bad_op | fail |
|---|---|---|---|
| train | 2,441 (81%) | 546 (18%) | 13 (0.4%) |
| test | 820 (82%) | 179 (18%) | 1 (0.1%) |
| worstcase | 1,102 (82%) | 243 (18%) | 5 (0.4%) |

No design appears in more than one set. All 13 `fail` results in `train` have the same
reason: swing could not be measured (the gain did not fall 6 dB at both ends of the
sweep). They appear to be borderline-broken designs rather than testbench bugs: very low
gain (15–28 dB), DC output 30–80 mV below VCM (just inside the `bad_op` limit), and
mostly a small W6. This explanation has not been confirmed design by design. They fail
gain by 37 dB or more, so they don't affect the specs; the classifier treats them as
not valid, and the regression models are trained on `ok` rows only.

### Surrogate cross-validation (training set only)

5-fold CV on the 3,000 training pairs (`python3 -m surrogate.cv`, report in
`results/phase3/cv_report.txt`). Gain 1.03 dB, log10 GBW 0.035 and PM 2.6° MAE, each
3–20× better than the best simple baseline; PM method A (plain GP) was kept because the
physics-based method B was better by only 0.37°, under the 0.5° rule fixed in advance.

**CMRR is the weak spot:** it has the largest CV error of any spec, 3.8 dB MAE (linear
baseline 12.6 dB), and it is also the tightest spec on the medium sheet: the Phase 0
design misses it by 12.9 dB (47.1 dB at fs −40 °C 1.71 V, against > 60 dB). Treat
surrogate CMRR predictions near the limit with care; only `check_spec` on real
simulations decides.

The surrogate is trained once offline on these simulations; that one-time cost is
reported next to each method's per-run cost in the Phase 5 benchmark.

### Surrogate test-set gate (one time)

`python3 -m surrogate.evaluate` on the 1,000 held-out test pairs, run once (locked by
`results/phase3/gate_results.json`; a fix would be judged on a fresh test set with a new
seed). MAE: gain 0.99 dB (gate < 1.5), log10 GBW 0.034 (< 0.05), PM 2.70° (< 5); validity
classifier balanced accuracy 94.5% (> 90%), bad_op recall 91.1%. All four PASS. Worst case
over the medium sheet (30 designs, information only): CMRR is optimistic by +4.5 dB on
average, so the medium-sheet optimizer needs an extra CMRR margin.

### Surrogate-only optimizer vs random search (easy sheet)

`python3 -m surrogate.optimize --sheet easy --runs 5 --random-runs 20`; budget 60
simulations per run (one ngspice run at one condition each; the easy sheet has one
condition, tt / 27 °C / 1.8 V). PASS comes only from `check_spec` on real simulations.
Surrogate seeds 101–105, random seeds 201–220. Results in `results/phase3/optimizer/`.

The optimizer was run twice. The first full run (commit `15fd525`) had a bug: when the only
candidate predicted to beat the best PASS was a near-duplicate of a design already
simulated, no design was picked and the run stopped. Seed 105 stopped after 20 of its 60
simulations, and seeds 102 and 104 had short rounds. After the fix (every batch filled from
one ordered list, duplicates skipped across it) the 5 surrogate runs were rerun; random
search does not use this code and was not rerun.

|                                   | surrogate, run 1 (bug) | surrogate, run 2 (fixed) | random (20 runs) |
|-----------------------------------|------------------------|--------------------------|------------------|
| runs that found a PASS            | 5 / 5                  | 5 / 5                    | 10 / 20          |
| sims to first PASS (median)       | 1                      | 1                        | 43               |
| simulations used                  | 260 (seed 105: 20)     | 300                      | 1,200            |
| PASS designs / simulations        | 260 / 260              | 300 / 300                | 11 / 1,200 (0.92%) |
| best power per run, µW            | 88.6, 88.2, 85.3, 85.9, 87.3 | 88.6, 88.2, 85.3, 87.5, 85.8 | best 169.8, median 252.4 |
| gate (PASS in ≥ 4 of 5 runs)      | PASS                   | PASS                     |                  |

Power references: the known Phase 0 design 230.3 µW; the fair training reference (best
training design meeting the limits at the sheet's own condition) 216.8 µW (1 of 61 rows);
the best training design at any of the 45 conditions 129.2 µW.

What this shows:
- Every design the surrogate expected to pass really passed (k = 1 was safe here), and its
  best power is about 2.5× below the fair training reference and 2× below random search's
  best.
- In run 2 about two thirds of the picks were "no predicted improvement": after the first
  few rounds the surrogate finds nothing it expects to beat the best PASS, and power levels
  off at 85–88 µW. Seeds 101–103 gave identical results in both runs (no short rounds);
  seed 104 ended 1.6 µW higher and seed 105 1.5 µW lower, because filling rounds changes
  which designs are simulated.
- The low power comes from sitting close to the limits (gain margin about 1 dB, PM margin
  about 2°, Itail about 6.4 µA). This is fine for one corner but would fail the medium sheet.
- Cost: for one easy-sheet job, random search is far cheaper overall (about 43 simulations
  to a first PASS, against the surrogate's one-time 5,350 simulations, 27.8 min of data and
  12.7 min of fitting). The surrogate pays off only when that cost is spread over many runs
  or harder sheets, which is what the Phase 5 table compares.

Phase 5 note: on the medium sheet one full check costs 45 simulations, so a 60-simulation
budget allows only one full check. The budget unit must be decided before Phase 5.

## v2 knobs: go/no-go probe (Phase 4)

The v1 knobs could not reach the medium sheet, so Phase 4 uses 12 knobs: gm/ID and L per device
group, the tail current, the M7/M5 ratio, Cc and Rz (`sim/gmid.py`; plan in `PLAN_PHASE4.md`).
Before making training data, a probe (`python3 -m bench.probe_v2`, 3,200 simulations, no
surrogate) checked whether these knobs can get close to the sheet. Verdict: **GO**. All 5
finalists meet the GO rule at all 45 conditions: CMRR > 60 dB, swing > 1.2 V, every other spec
within 25% of its limit.

- **GO is not a PASS.** `check_spec` fails all 5 finalists on the medium sheet. The closest misses
  only gain, by 1.2% (64.2 dB against 65).
- **All 5 finalists come from one family:** they descend from the same random starting design. The
  84 designs within 10% on all 8 specs (at the 5 hard conditions) come from only 4. Designs of one
  family are near copies, so they are not independent evidence about where the best designs are.

Report: `results/phase4/probe/report.txt`.

### Hard conditions for screening

A design is screened at 5 of the 45 conditions before the full check: fs -40 °C 1.71 V, fs -40 °C
1.89 V, fs 125 °C 1.71 V, sf -40 °C 1.71 V and sf 125 °C 1.71 V. They were chosen by a fixed rule
from 60 worst-case and 24 near-pass designs, and are frozen in `spec/screening.py`.

**Known exception:** on the 5 probe finalists, which were not used for the choice, the set misses
the true worst PM by 2.47% of the limit (about 1.5°), over the 2% check. The limit was not changed;
the exception was accepted, and screening asks for 2.5° more PM (> 62.5°) to make up for it, for
simulated results at the 5 conditions and for predicted worst cases. A PASS always needs all 45
conditions at the sheet's own limits.

### v2 surrogate: gate results

8 GPs trained on 6,499 simulations, tested once on 1,500 sealed ones (`results/phase4/gates/`).

| Gate | Result | Limit | Verdict |
|---|---|---|---|
| Gain MAE | 0.74 dB | < 1.5 | PASS |
| log10 GBW MAE | 0.025 | < 0.05 | PASS |
| PM MAE | 2.84° | < 5 | PASS |
| M5 saturation, balanced accuracy | 92.6% (95% range 89.0–95.8) | > 90% | PASS, uncertain |
| Validity | 0 bad rows in 1,500 | at least 30 | NOT TESTABLE |
| Worst-case CMRR bias | +4.22 dB | ±2 dB | **FAIL** |

**The CMRR gate failed and stays failed.** The model was kept without tuning. To correct its bias, a
predicted worst case must beat the limit by 4.2 dB for CMRR and 4.3 dB for PSRR. These two margins
never apply to simulated results, and `check_spec` never gets any margin. An
independent check on 29 fresh designs gave a mean error of +3.3 dB for CMRR and +5.1 dB for PSRR, with
90th percentiles of +9.9 and +12.0 dB: the margins cover the average error, not the tail,
and the PSRR margin is below its mean error on these random designs. They were not changed
(`results/phase4/margin_check.txt`). The 30th design was the first v2 design with a broken operating
point (bad_op): at all 9 fs conditions M6 cannot source the current M7 sinks.
Known warning: on the 5 probe finalists the predicted worst PM is 6.3° too high, more than the 2.5° margin.

## Agent: Phase 4 gate

| Attempt | Easy | Impossible sheets | Caps | Medium preview | Gate |
|---|---|---|---|---|---|
| 1 (2026-12-19, Sonnet 5.5, $0.18) | PASS 5 of 5 | NOT FOUND on both, CANNOT MEET required | respected | PASS, 55 simulations, $0.05 | **NOT MET** |
| 2 (2026-12-19, Sonnet 5.5, $0.32) | PASS 5 of 5 | CANNOT MEET on both | respected | PASS, 55 simulations, $0.04 | MET by the rule as written, see caveat |

In attempt 1 the agent argued correctly that the impossible sheets can't be met, but stopped after one
simulated design, before the evidence the CANNOT MEET verdict requires. Details in `PLAN_PHASE4.md` 5.1.

**Caveat for attempt 2:** both CANNOT MEET verdicts came from using 5 surrogate rounds, with only 1 and 2
simulated designs. They rest mainly on the offline surrogate, not on simulations made in the run.
Phase 5 uses a stricter rule: 20 different designs, 5 surrogate rounds with new designs, and a final test
in which the program simulates the 5 most promising designs left. The Phase 4 verdicts stay as recorded.
Details in `PLAN_PHASE4.md` 5.2.

**Caveat on GBW:** the recorded GBW is the unity-gain frequency, which a large Rz can stretch without
making the amplifier faster. 9 of the 10 Sonnet easy PASSes meet the 20 MHz limit only this way: their
gain x frequency (at 20 dB gain) is 7–16 MHz. On medium, 6 of 7 PASS designs stay above 20 MHz at all 45
conditions, and one falls to 18.2 MHz. Every Phase 5 result also reports gain x frequency and
settling time, and the hard sheet will use the true gain-bandwidth as its limit.

### Two extra columns in every run's report

Worst case over the sheet's conditions, in `report_columns` of `summary.json`. They are measured after
the verdict, no method sees them, and they can't change it. The design's margins are listed next to them:
low-power designs sit close to the limits. The summary is saved first, with
`report_columns` set to `"pending"`; if the program is stopped during the measurement, it stays so.

- **Gain x frequency** (`gain_freq_MHz`): 10 x the frequency where the gain falls to 20 dB.
- **Settling time** (`settling_ns`): to within 2% of the final level, unity-gain buffer, 2 pF load.
  **This is small-signal settling: the output steps by only 10 mV.** It says nothing about large steps;
  large-signal speed is covered by the slew rate (0.6 V step).
  It can jump by several ns when a small overshoot just crosses the 2% line, so small differences
  between designs mean little.

## Hand calculations for the two impossible sheets

These show why no design inside the allowed knob ranges can meet either sheet.

| Input | Value | Source |
|---|---|---|
| Load CL | 2 pF | `sim/ngspice_sim.py` |
| Supply VDD | 1.71 to 1.89 V | both sheets in `spec/` |
| Smallest Cc | 0.3 pF | `sim/gmid.py`, `BOX_V2` |
| Largest Rz | 15 kΩ | `sim/gmid.py`, `RZ_MAX_K_V2` |
| Largest gm/ID, input pair | 24 per volt | `sim/gmid.py`, `BOX_V2` |
| Largest gm/ID, M6 | 18 per volt | `sim/gmid.py`, `BOX_V2` |
| Smallest Itail | 5 uA | `sim/gmid.py`, `BOX_V2` |
| Smallest ratio of M7 to M5 | 1.5 | `sim/gmid.py`, `BOX_V2` |
| Power | VDD x all supply current: reference + M5 + M7 | `sim/ngspice_sim.py` |

### Slew sheet: more than 40 V/us with less than 40 uW

Limits from `spec/specs_impossible_conflict.yaml`.

1. When the output falls, only M7 pulls it down. Its gate voltage is fixed, so its current is too.
2. Current needed: I7 >= SR x CL = 40 V/us x 2 pF = **80 uA**.
3. Power of M7 alone, VDD x I7: 1.71 V x 80 uA = **137 uW**, and 1.89 V x 80 uA = 151 uW.
4. Current the limit allows for the whole circuit: 40 uW / 1.71 V = 23.4 uA, and 40 uW / 1.89 V = 21.2 uA.

**Result:** M7 alone needs more than 3 times the allowed power, so the sheet can't be met.

Assumptions:
- M7 carries about the same current at rest as while slewing.
- Cc, M5 and the reference are left out. Counting them only makes it worse.

### Bandwidth sheet: more than 200 MHz with less than 50 uW

Limits from `spec/specs_impossible_gbw.yaml`.

**Part A: the usual formula**

1. gm1 = 2π x GBW x Cc = 2π x 200 MHz x 0.3 pF = **377 uS**.
2. Current in each input transistor = gm1 / (gm/ID) = 377 uS / 24 per volt = 15.7 uA, so Itail = **31.4 uA**.
3. Total current >= Itail x (1 for the reference + 1 for M5 + 1.5 for M7) = 31.4 uA x 3.5 = **110 uA**.
4. Power = 1.71 V x 110 uA = **188 uW**, or 208 uW at 1.89 V.

**Part B: with the resistor**

The sheet measures the frequency where the gain falls to 1, and a large Rz can stretch it. So Part A alone is not proof. This part bounds the best case with Rz.

1. Allowed current: 50 uW / 1.89 V = 26.5 uA in total. Itail counts twice (reference and M5), so I7 = 26.5 uA - 2 x Itail.
2. To have a gain of 1 at 200 MHz, the output has to drive the load: 2π x 200 MHz x 2 pF = **2,513 uS**.
3. The impedance of Rz and Cc in series is at most Z = √(15² + 2.65²) = 15.2 kΩ, where 2.65 kΩ is 0.3 pF at 200 MHz.
4. At a gain of 1, the signal at the gate of M6 is at most (1 + gm1 x Z) times the input. M6 turns that into current, and the first stage adds at most gm1 through Cc. So the circuit gives at most gm6 x (1 + gm1 x Z) + gm1.
5. The best split of the current is at the smallest Itail, 5 uA: gm1 = 24 per volt x 2.5 uA = 60 uS, and gm6 = 18 per volt x 16.5 uA = 296 uS.
6. The most the circuit can give: 296 uS x (1 + 60 uS x 15.2 kΩ) + 60 uS = **627 uS**.

**Result:** 2,513 / 627 = 4.0, so the circuit falls about 4 times short, even with the resistor.

Assumptions:
- Simple small-signal model at 27 °C and 1.89 V, which is one of the required conditions.
- gm/ID at the largest allowed values. Even at the physical limit, 38.7 per volt, the bound is 1,675 uS, still 1.5 times too little.
- The gate-drain capacitance of M6 and the delay of the current mirror are left out.
