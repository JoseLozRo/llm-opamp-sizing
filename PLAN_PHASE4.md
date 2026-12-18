# Phase 4 plan: v2 knobs, then the agent

Approved by Jose 2026-12-18: 12 knobs, 900-simulation medium budget, Claude Sonnet 5.5.
Work stops for his OK after each step in "Order". This file replaces the Phase 4 section of
`PLAN.md` where they differ.

## Why v2
From the Phase 3 training and worst-case data (v1 knobs). Of the 22 worst-case designs valid
at all 45 conditions, 3 meet CMRR and 3 meet swing.
- CMRR: with the tail M5 saturated, median CMRR is 63.5 dB when |VGS6| and |VGS3| are within
  30 mV, and 45.9 dB when they differ by more than 200 mV. v1 can't control that difference
  well. M5 is out of saturation in 27% of valid training rows.
- Swing needs low Vdsat in M6 and M7; the median gm/ID of M6 in v1 is only 6.4.

## 1. v2 knobs (12)
| Knob | Meaning | Starting range |
|---|---|---|
| `gmid_in`, `L_in` | input pair M1/M2 | 10-22 1/V, 0.15-2 um |
| `gmid_mir`, `L_mir` | mirror M3/M4 | 6-18 1/V, 0.15-2 um |
| `gmid_tail`, `L_tail` | tail M5, also MB and M7 | 8-20 1/V, 0.3-2 um |
| `gmid_6`, `L_6` | second stage M6 | 6-18 1/V, 0.15-1 um |
| `Itail` | tail current | 5-50 uA |
| `ratio` | M7/M5 width ratio = second-stage current / Itail | 2-8 |
| `Cc` | Miller capacitor | 0.3-3 pF |
| `Rz` | nulling resistor, 0 = off | 0-10 kOhm |

- The second-stage current and the M7/M5 ratio are one knob: I2 = ratio x Itail.
- M7 has no gm/ID or L of its own: it shares M5's gate, so the same L gives the same gm/ID,
  and a different L would spoil the current ratio.
- Rz goes to 10 kOhm because a Phase 3 winner (seed 101) sat exactly at the old 5 kOhm limit.

Lookup tables: one NMOS and one PMOS swept over VGS and L at tt / 27 C; ID/W stored against
gm/ID; W = ID / (ID/W). So gm/ID is a nominal target, and ngspice simulates the real W at every
corner. The models stop at W = 100 um; a design that needs more is rejected, never clipped.

v1 (raw W) stays the default mode. v2 gets its own data and model files.

Step 1 checks: v1 netlists byte-identical to before; Phase 0 point reproduces; all existing
tests pass; simulated gm/ID within 10% of the request on 20 designs at tt.

Step 1 results (2026-12-18):
- v1: 22,545 netlists (501 designs x 45 conditions) identical to the old code; Phase 0 point
  67.46 dB, 27.97 MHz, 61.42 deg, 230.3 uW; all existing tests pass.
- Original gm/ID check (within 10% of the request, 20 designs at tt): **not met: 12/20, worst
  17.5%.** In 8 of the 20 designs M5 is out of saturation, so the input pair gets less current
  than requested.
- Replacement checks, accepted by Jose 2026-12-18:
  1. Table within 10% of ngspice at the current a saturated device really carries: **met**, worst
     3.1% over 60 other designs (`tests/test_gmid.py`).
  2. Request to simulation, designs with M5 saturated: **11 of 12** have all five device groups
     within 10%. The failing design is off by +10.1% on M3 and -10.2% on M6. Cause: L_tail is
     short (0.35 um) and M5 has only 44 mV of headroom (Vds 136 mV, Vdsat 92 mV), so M5 carries
     19% less than requested, while M7, with the same short L at Vds = 0.9 V, carries 36% more.
     Less current raises gm/ID in M3; more current lowers it in M6.
- **M5 headroom is a design constraint for the step 3 sampler.** M5 was out of saturation in 8 of
  20 random designs at tt, 27 C, 1.8 V. The sampler must estimate M5's headroom (VCM - VGS1 -
  Vdsat5) and favour designs that have it. The exact rule is written here before the step 3 data
  is generated.
- About 40% of random v2 designs are rejected (1,201 of 2,000 usable): mostly short PMOS that
  can't reach the requested gm/ID, or M6 wider than 100 um.

## 2. Hard conditions (5)
`ss 125C 1.71V`, `fs -40C 1.71V`, `fs -40C 1.89V`, `sf -40C 1.71V`, `sf 125C 1.89V`

How they were chosen: every one of the C(45,5) = 1,221,759 sets was scored by how much of the
true 45-condition worst case it misses (relative margin, gap clipped at 1, averaged over designs
and the 8 medium specs), with two sources weighted equally:
- the 22 real worst-case designs that are valid at all 45 conditions;
- 300 new random designs predicted by the Phase 3 surrogate, which was fitted on training data
  only: the 300 nearest to passing of 2,155 predicted valid.

The held-out test set was not used. The chosen set had the smallest gap: 1.0% of the limit on
the real designs, 1.2% on the predicted ones. The worst single spec was GBW, 4.0% on the
predicted designs. It also flags all 8 of the 8 worst-case designs with a bad_op/fail condition.

Limits: this was chosen on v1 designs, so it is rechecked on the v2 worst-case set (step 3) and
then frozen before any benchmark run. Passing the 5 conditions is never a PASS.

## 3. Go/no-go probe
Simulations use the medium sheet's analyses.

**Margins.** Relative margin = (value - limit)/|limit| for ">" specs and (limit - value)/|limit|
for "<" specs, as in `check_spec`. A design's margin for a spec is its lowest over the
conditions simulated. Any `bad_op` or `fail` condition fails the design.

**Score** (used only to rank) = the smallest of: CMRR margin, swing margin, and (margin + 0.25)
for each of the other six specs (gain, GBW, PM, slew, PSRR, power). Designs with a failed
condition rank below all others, ordered by number of valid conditions.

**Stage A, sample:** 300 designs, Latin hypercube over the v2 ranges, seed 21, log scale for all
knobs except Rz (0 for a third of designs, else uniform). Designs needing W > 100 um or below the
model minimum, or a gm/ID the device can't reach, are replaced by the next design in the sequence and counted. Each runs at the
5 hard conditions: 1,500 simulations.

**Stage B, refine:** 3 rounds, seed 1021. Each round takes the 10 best-scoring designs so far and
makes 10 variations of each: every knob moves by a Gaussian step in its 0-1 scaled range
(std 0.08, 0.05, 0.03 in rounds 1, 2, 3), clipped to the range. Variations rejected for the same
reasons are redrawn. Each runs at the 5 hard conditions: 1,500 simulations.

**Stage C, confirm:** the 5 best-scoring designs run at the other 40 conditions: 200 simulations.

Total 3,200 simulations, about 17 min. No surrogate is used.

**Pass rule.** GO if at least one Stage C design meets all of these at all 45 conditions:
1. status `ok`;
2. CMRR > 60 dB and swing > 1.2 V;
3. each of the other six specs misses its limit by no more than 25% (margin >= -0.25), so a
   design can't win by giving up on being a usable amplifier.

Otherwise NO-GO: stop and discuss the topology or the sheet. No extra rounds, and no changes to
the rule after seeing results.

**GO is not a PASS.** GO only means the v2 knobs look able to reach the medium sheet, so the
training data is worth making. PASS still means every spec met at all 45 conditions, judged by
`check_spec`.

**The report shows, either way:**
- the best design's margin on all 8 specs;
- how many designs met CMRR alone, swing alone and both;
- how many designs are within 10% on all 8 specs (every margin >= -0.10);
- how many designs have M5 out of saturation (Vds < Vdsat) at each hard condition;
- the bad_op and fail counts, separately.

## 4. Training data, model, time
| Set | Simulations | Time at 0.31 s each |
|---|---|---|
| train | 8,000 | 42 min |
| test (new seed, used once) | 1,500 | 8 min |
| worst case, 60 designs x 45 | 2,700 | 14 min |
| total | 12,200 | about 64 min |

8,000 is an estimate. The learning curve is checked at 4,000; data is added only if
cross-validation misses the gates.

Model: the GP, with two changes. Fitting: hyperparameters tuned on 2,000 points, then
conditioned on all points. Screening: 5,000 candidates at the 5 hard conditions, then the best
300 at all 45. Fallback if the GP misses its gates or more than 10,000 valid points are needed:
an ensemble of 5 small neural networks.

Gates: the Phase 3 gates, plus worst-case CMRR bias under 2 dB (v1: +4.5 dB).
Total machine time for steps 2 and 3: about 2-2.5 h.

## 5. Agent
A plain Python loop on the Claude Messages API (Claude Sonnet 5.5, `claude-sonnet-5-5`), with
ngspice running locally.

**Tools take numbers only.** No tool argument is free text, a name, a path or code. Each is
checked for type and range before anything runs.

| Tool | Arguments | Returns |
|---|---|---|
| `simulate` | the 12 knob values; list of condition numbers 0-44 (the order of `pvt_grid()`) | design ID (a number) and measurements |
| `check_spec` | design ID | verdict and margins, judged on stored results |
| `surrogate_suggest` | n; optional low and high value per knob | candidates, labelled "prediction" |
| `get_history` | number of designs to list | designs tried, margins, budget left |

The prompt lists the condition numbers of the 5 hard conditions and of all 45. Rz = 0 switches
the resistor off, so there is no `set_topology` tool.

The one-line reason for each decision is not a tool argument. The agent writes it as text before
the call and the program logs it; a call without one is logged as "no reason given".

Guardrails, enforced in code:
- The program writes the verdict, not the LLM. PASS needs `check_spec` PASS on all 45 real
  simulations.
- Caps per run on the medium sheet: 900 simulations, $1, 60 min. Cost is checked before each API
  call. 45 simulations are reserved for the final check.
- Out-of-range values return an error. Repeated simulations come from cache.

Verdicts:
- PASS.
- CANNOT MEET: at least half the budget is used and even the surrogate's optimistic (+2 sd)
  search finds no candidate.
- NOT FOUND: a cap was hit without that evidence.

The last two report the best design with a full 45-condition check, its margins, and the blocking
spec and condition. They mean "not with this topology, ranges and budget", not a proof.

Test sheets for this: one absurd (GBW > 200 MHz under 50 uW), one where two specs conflict.

Phase 4 gate: easy sheet 5 of 5, both impossible sheets reported correctly, no cap exceeded.
One medium run as a preview; the 4-of-5 medium test stays in Phase 5.

## 6. Budget unit
One unit = one ngspice run at one condition. Medium = 900 per run (20 full checks, about 5 min of
simulation). Easy stays at 60. Every method, random search included, uses the same evaluator:
the 5 hard conditions first, then the other 40 only if those pass. Full checks are reported as a
second column, next to the surrogate's one-time offline cost.

## Order
1. v2 netlist, lookup tables, v1 regression. **Stop.**
2. Go/no-go probe. **Stop.**
3. Dataset, GP and gates. **Stop.**
4. Agent, guardrail tests, Phase 4 gate. **Stop.**
