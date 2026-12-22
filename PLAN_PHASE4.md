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
  20 random designs at tt, 27 C, 1.8 V. The exact rule is in section 4.2.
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

Limits: this was chosen on v1 designs, and the probe showed a gap: for all 5 finalists the worst
gain is at `fs 125C 1.71V`, which is not in the set, 4-5% of the limit below the worst the set
shows. This set was used for the probe only. **It is re-chosen from the v2 worst-case data and
then frozen: section 4.5.** Passing the 5 conditions is never a PASS.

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

### Probe result (2026-12-18): GO
All 5 finalists meet the GO rule at all 45 conditions; `check_spec` fails all 5 on the medium
sheet. The closest, #4, misses only gain, by 1.2%. Full report: `results/phase4/probe/report.txt`.
All 5 finalists descend from the same random design, and the 84 designs within 10% on all 8 specs
(hard conditions) from only 4. So they are weak evidence about where the best designs are.
(c) This caveat stays in the probe report and in the README.

## 4. Training data, model, time (step 3)
Approved by Jose 2026-12-18, with the additions marked (a), (b), (c).

Order: (1) worst-case set and near-pass designs; (2) pick and freeze the hard conditions; (3)
training set, then test set; (4) fit, cross-validation, gates. The test set stays sealed until the
gates run: its results are never printed, and the loader refuses to open it.

### 4.1 Box changes, all made at once
Positions are in the 0-1 scale of the probe's box (log scale; Rz linear). "Near an edge" = within
0.05 of 0 or 1.

| Finalist | Knobs within 5% of an edge | Within 10% (for information) |
|---|---|---|
| #1 | Cc 1.000 | L_tail 0.928, ratio 0.092 |
| #2 | Cc 1.000 | none |
| #3 | Cc 1.000 | none |
| #4 | Cc 0.975 | L_tail 0.926, ratio 0.083 |
| #5 | Cc 1.000 | L_tail 0.909 |

Because the finalists are one family, the 84 designs within 10% on all 8 specs were checked too.
Near the upper edge: Cc 30, gmid_in 29, gmid_tail 17, Rz 13, L_tail 13, L_in 6. Near the lower
edge: L_tail 5. No other knob.

| Knob | Probe box | Step 3 box | Why |
|---|---|---|---|
| `Cc` | 0.3-3 pF | **0.3-5 pF** | all 5 finalists, 30 of 84 |
| `gmid_in` | 10-22 | **10-24** | 29 of 84; the table ends at 25 |
| `gmid_tail` | 8-20 | **8-22** | 17 of 84 |
| `L_tail` | 0.3-2 um | **0.3-3 um** | 13 of 84, 3 finalists within 10% |
| `Rz` | 0-10 kOhm | **0-15 kOhm** | 13 of 84 |
| `ratio` | 2-8 | **1.5-8** | 2 finalists within 10%; weakest case, but cheap |

The other six knobs keep their range. L_in stays at 2 um: 6 of 84, no finalist.
Needed in code: lookup-table rows for L up to 3 um (the existing rows don't change), and the probe
keeps its own copy of the old box so it can still be reproduced. After this the box is frozen for
all methods.

### 4.2 M5 headroom rule
Headroom H = the lowest M5 (Vds - Vdsat) over the probe's 5 hard conditions, in mV. Estimated
before simulating, from four knobs, with a = gmid_in/10, b = ln(L_in), c = gmid_tail/10,
d = ln(L_tail), L in um:

    H_est = -527.1 + 118.1 a + 24.9 b + 398.9 c + 5.2 d
            + 12.2 a^2 - 1.8 b^2 - 88.9 c^2 - 1.9 d^2
            + 1.9 a b - 34.0 a c - 0.2 a d + 4.2 b c - 0.4 b d - 10.0 c d

Fitted on the 300 random Stage A designs only. 10-fold cross-validation: mean error 6.7 mV,
largest 44 mV. The rule H_est >= 0 kept 74 of 300, of which 66 were really saturated at all 5
conditions, and missed 3 of the 69 saturated ones. On the 300 Stage B designs it agreed with
ngspice on 97%.

**Rule, for each of the three sets:**
- **80% filtered:** usable designs with H_est >= 0 mV.
- **20% unfiltered:** usable designs, whatever H_est is. In the probe 69 of 300 (23%) of these were
  saturated at all 5 conditions, so this part shows the models the far side of the boundary.

"Usable" = every W and gm/ID is possible. Each part takes the first designs that qualify from its
own Latin hypercube sequence over the step 3 box (Rz = 0 for a third, as before). A column
records the part and H_est. The coefficients are fixed now and not refitted on step 3 data. The
new box goes slightly beyond the data behind the formula; the unfiltered part covers errors there.

The filter is for sampling only. A design with M5 out of saturation can still PASS if
`check_spec` says so.

### 4.3 Sets
| Set | Designs, filtered + unfiltered | Conditions | Simulations | Seed | Time at 0.31 s |
|---|---|---|---|---|---|
| train | 5,200 + 1,300 | one random of 45 each | 6,500 | 31 | 34 min |
| test, used once | 1,200 + 300 | one random of 45 each | 1,500 | 32 | 8 min |
| worst case | 48 + 12 | all 45 | 2,700 | 33 | 14 min |
| near-pass (b) | 24 probe designs | the 40 the probe did not run | 960 | - | 5 min |
| **new total** | | | **11,660** | | **about 60 min** |

Train is 6,500 new rows instead of 8,000. The 8,000 assumed about 80% valid rows; the probe had
100% valid. With the probe's 2,745 usable rows (4.4) the GP gets about 9,250, just under the 10,000 limit
set for it. The learning curve is checked at half the new rows; data is added only if
cross-validation misses the gates.

### 4.4 The probe's 600 designs
**Yes, they can be training data, and only training data.** They are real simulations with the
same testbench and analyses, and the old box lies inside the new one. But they are not a fair
sample: 300 are refined copies from 10 parents, and nearly all rows are at 5 conditions. So:
- **One family is held out completely: #265, the 5 finalists' family** (51 designs, 455 rows). It is
  not used to fit any model or to choose the hard conditions. So it can check both on near-pass
  designs neither has seen, and the surrogate doesn't start the benchmark already knowing the
  designs closest to passing. That leaves 549 designs and 2,745 rows for training. (The box and the
  headroom rule were set with this family included.)
- The 960 near-pass runs at the other 40 conditions are not training rows either; they were made to
  choose the hard conditions.
- They never go into the test or worst-case sets. Test and worst-case designs must be at least 0.10
  away (distance in 0-1 coordinates) from every probe and training design; closer ones are redrawn.
- In cross-validation they are always in the fitting part, never in the held-out part. Every
  cross-validation score comes from new training rows only.
- GP hyperparameters are tuned on 2,000 new training rows, not on probe rows.
- Cross-validation is run with and without them. They are kept unless the error on a gated
  output (gain, log10 GBW, PM, CMRR) gets more than 5% worse.
- Cross-validation errors are reported for all new rows and separately for filtered, unfiltered and
  near-limit rows. Near-limit, per spec: the simulated value is within 10% of that spec's medium
  limit. The keep/drop rule uses all new rows.
- **Result (2026-12-18): dropped.** With the probe rows, log10 GBW got 12.2% worse, over the 5%
  limit (gain -1.2%, PM -3.0%, CMRR -1.4%). **This verdict is sensitive to the noise floor (4.6):**
  with a floor of 0.001, GBW is only about 2% worse with them, and with the accepted 0.003 only 1.2%,
  so on the final model the rule would have kept them. They stay dropped (Jose): that is the rule's
  result on the model as planned, and the gains on the other outputs are small. The GP has 6,499 points.
- The final gates use only the new test and worst-case sets.
- Their 3,200 simulations count in the surrogate's one-time offline cost either way, because they
  also set the box and the headroom rule. Offline total, with the near-pass runs: 14,860.

### 4.5 Hard conditions, re-chosen and frozen
1. Data, two groups, designs valid at all 45 conditions:
   - the v2 worst-case set, 60 designs;
   - (b) 24 near-pass probe designs (within 10% on all 8 specs at the probe's hard conditions), run
     at the other 40 conditions too. Taken best score first, in turns from the 3 families
     that are not held out (#23, #237, #257).
2. For each of the 1,221,759 sets of 5: gap = worst relative margin within the set minus the worst
   over all 45, clipped at 1, per design and spec. Take the mean over designs for each of the 8
   specs in each group. Score = **the largest of the 16 means**, so one badly covered spec can't
   hide in an average, as gain did, and near-pass designs count as much as the others. Lowest score wins; scores within 0.001 are decided by the overall mean.
3. The set must also flag every design that has a bad_op or fail anywhere.
4. Check, not used to choose: the gap on the 5 probe finalists (all 45 conditions are known). If
   the mean gap of any spec is over 2%, stop and show Jose. Their family (#265) is in neither the
   choice nor the training data, so the check is independent of both. It is still one family.

**Result (2026-12-18), frozen:** `fs -40C 1.71V`, `fs -40C 1.89V`, `fs 125C 1.71V`,
`sf -40C 1.71V`, `sf 125C 1.71V`. Score 0.0216. Report: `results/phase4/hard_conditions.txt`.

**Exception to point 4: not met for PM, 2.47% against the 2% limit.** Accepted by Jose 2026-12-18;
the limit stays at 2%. The finalists' worst PM is at `sf -40C 1.89V`, which is not in the set, so
the 5 conditions show PM about 1.5 deg too good on the finalists (at most 3.2 deg on the near-pass
designs, 9.1 deg on one worst-case design). The other seven specs are within 0.6%. The rule's best
set of 6 conditions was looked at and not used: it fixes PM but misses GBW by 16% on the finalists.

**PM pessimism when screening: 2.5 deg.** At the 5 hard conditions a design needs PM > 62.5 deg,
both for surrogate predictions and for simulated results (`spec/screening.py`). The same rule holds
for every method. `check_spec` and any judging of 45 simulated conditions keep the sheet's 60 deg.
This margin is for the condition set, not for the model's bias (4.6). Cost of the rule:
a design between 60 and 62.5 deg at the hard conditions is not run at the other 40, so a few that
would pass may be missed.

5. Freeze: the 5 go into one constant in the code with a test, and are committed before the agent
   is written and before any benchmark run. All methods use them. No changes afterwards.

### 4.6 Models and gates
Regression: the GP, with two changes. Fitting: hyperparameters tuned on 2,000 points, then
conditioned on all points. Screening: 5,000 candidates at the 5 hard conditions, then the best
300 at all 45. Both steps use the margins for predicted worst cases (below). Fallback if the GP misses its gates or more than 10,000 valid points are needed:
an ensemble of 5 small neural networks.

**Noise floor (Jose, 2026-12-18; chosen after seeing the CV results):** the GBW and PM GPs get a
minimum noise term of 0.003 (normalized units). Their tuned noise was at or near its lower bound
and about 90% of CV results were within 2 sd, where 95% is ideal. Three values were tried on
training data (0.0001, 0.001, 0.003). With 0.003: GBW MAE 0.0266 -> 0.0259 and 90.7% -> 96.1%
within 2 sd; PM MAE 3.39 -> 3.31 deg and 89.6% -> 92.6%. Because the value was picked on these CV
results, they are slightly optimistic for it; the sealed test set is the fair check.

**CMRR margin for predictions: 1.4 dB** was taken from CV (1.44 dB bias near the limit) and
written here before the gates ran. Replaced after the gates by the margins below. The gates scored
the raw predictions, without any margin.

Saturation classifier (new): predicts whether M5 is saturated (Vds >= Vdsat) at a condition. It
helps rank candidates; it never decides a PASS.

| Gate, on the one-time test set (all 1,500 rows) | Limit |
|---|---|
| Gain MAE | < 1.5 dB |
| log10 GBW MAE | < 0.05 |
| PM MAE | < 5 deg |
| Saturation classifier, balanced accuracy | > 90%, reported with its 95% range |
| Validity classifier, balanced accuracy | > 90%, only if the test set has at least 30 bad_op/fail rows |
| Worst-case CMRR bias, on the worst-case set | under 2 dB either way (v1: +4.5 dB) |

Saturation gate range: the test set should have about 95 unsaturated rows (estimated from the
worst-case set), so the score is given
with a 95% bootstrap range (10,000 resamples, saturated and unsaturated rows resampled separately)
and both row counts. The verdict uses the score itself; if the range includes 90%, the report says
"PASS, uncertain" or "FAIL, uncertain". The test set is not changed for this, because extra
unsaturated designs would also shift the other gates.

Held-out family (information, not a gate): surrogate error on the 51 designs of family #265, per
spec, and on the worst case over 45 conditions of its 5 finalists.

The probe had no bad_op or fail, so the validity gate may have nothing to test. Then it is
reported as "not testable", not as passed. The saturation classifier is shown separately for the
filtered and unfiltered parts, with a confusion table. The gates run once: if one fails, nothing is
tuned or rerun on this test set. Results are also shown for the filtered and unfiltered
parts separately, for information.

**Gate results (2026-12-18, run once):**

| Gate | Result | Verdict |
|---|---|---|
| Gain MAE | 0.74 dB | PASS |
| log10 GBW MAE | 0.025 | PASS |
| PM MAE | 2.84 deg | PASS |
| Saturation, balanced accuracy | 92.6% (95% range 89.0-95.8) | PASS, uncertain |
| Validity | 0 bad rows in 1,500 | NOT TESTABLE |
| Worst-case CMRR bias | +4.22 dB, limit 2 dB | **FAIL** |

**The CMRR gate stays FAIL.** The model is kept as it is, with no tuning and no rerun (Jose,
2026-12-18); the neural-network fallback is not used. The filtered saturation score (66.7%) rests on
only 3 unsaturated rows, so it says very little. Report: `results/phase4/gates/report.txt`.

**Margins** (`spec/screening.py`), added to the sheet's limits:

| Spec | Margin | Corrects | Simulated, 5 hard conditions | Predicted worst case | `check_spec`, 45 simulated |
|---|---|---|---|---|---|
| PM | 2.5 deg | the condition set (4.5) | yes | yes | never |
| CMRR | 4.2 dB | the model's bias (+4.22) | no | yes | never |
| PSRR | 4.3 dB | the model's bias (+4.26) | no | yes | never |

- A predicted worst case is the surrogate's, over the 5 hard conditions or over all 45.
- The CMRR and PSRR margins are the mean errors on the 60 worst-case designs, so that set can't
  check them.
- **Warning on PM:** for the 5 finalists of the held-out family, the predicted worst PM is 6.3 deg
  too high, more than the 2.5 deg margin. On the 60 worst-case designs it is 1.1 deg too high. The
  margin stays at 2.5 deg, so near passing designs the model may still be too optimistic on PM.

**Independent check of the margins, before the Phase 5 benchmark:** a fresh worst-case set with a new
seed (34), 30 designs (24 filtered, 6 unfiltered) x 45 = 1,350 simulations, each at least 0.10 away
from every earlier design. For CMRR, PSRR and PM it reports the mean error of the predicted worst
case before and after the margin, and how many designs are still predicted too good after it. The
numbers are reported as they are: the model and the margins are not changed because of them. These
simulations are shown as a checking cost, separate from the 14,860 offline ones.

**Result (run 2026-12-18), as it is:** 29 of the 30 designs count; one had bad_op at 9 of its 45 conditions.

| Spec | Margin | Mean error | 90th percentile | Still predicted too good after the margin |
|---|---|---|---|---|
| CMRR | 4.2 dB | +3.26 dB | +9.85 dB | 9 of 29 |
| PSRR | 4.3 dB | +5.08 dB | +12.01 dB | 15 of 29 |
| PM | 2.5 deg | +0.15 deg | +3.37 deg | 4 of 29 |

**The margins cover the average error, not the tail**, and on these random designs the PSRR margin is
below its own mean error. No margin was changed, and the model stays as it is.

One of the 30 designs is the first v2 design with a bad_op: a filtered one (design 4, estimated
headroom only +1.1 mV), broken at all 9 fs conditions because M6 cannot source the current M7 sinks,
so the output sticks low. The headroom rule looks at M5 only, so it does not guard against this. Report: `results/phase4/margin_check.txt`.

### 4.7 Memory (a)
A GP keeps an n x n matrix: 9,700 points need 753 MB per GP, about 6 GB for the 8 GPs, on a 15 GB
machine. The step 3 report shows the saved-model size and `free -h` before loading, with the model
loaded, and during a prediction, for the real model. Measured beforehand on random inputs of the
same size (8 GPs, 9,700 points, 16 inputs, 2026-12-18):

| Moment | Available (`free -h`) |
|---|---|
| before | 14 GB |
| 8 GPs loaded | 8.5 GB (process 6.2 GB, peak 8.3 GB while predicting) |

Saved with their matrices: 6.0 GB. Conditioning all 8: 56 s. Mean and sd for 300 designs x 45
conditions: 39 s.

Rules: the saved file holds only hyperparameters and training points, and the matrices are rebuilt
at load (about 1 min). Never two GP processes at once, so benchmark runs go one after the other.
If less than 4 GB is available with the real model loaded, the matrices are kept in float32: 3.0 GB
instead of 6.0, and the sd changed by less than 0.1% in the test.

Checks before float32 is used, for each of the 8 GPs (Jose, 2026-12-18):
- The matrix is factorized (Cholesky) in float64 and only then stored in float32. The factorization
  must succeed with the fitted noise term alone, with no extra jitter. If it fails, stop and report
  it; don't add jitter.
- On 200 training-box points at random conditions (not test designs), float32 and float64 are
  compared: the mean must differ by less than 1% of the sd, and the sd by less than 1%. The report
  shows the largest differences. A GP that misses either limit stays in float64.

The test above used random inputs and a larger noise term (0.01) than some real GPs have (power in
Phase 3: 0.00002), so it doesn't replace these checks.

Open point for step 3: a screening round plus a model update would take about 2-3 min at this size,
so 15-20 rounds would nearly use up the agent's 60 min cap. The report gives the real time per
round, and the number of updates per run is settled before the agent is written.

### 4.8 Running and pausing the data run
Every result is saved as soon as it is ready. `python3 -m surrogate.dataset_v2 pause` stops after
the current chunk (at most 64 simulations, about 20 s). Ctrl-C, a crash or a reboot also loses
only the simulations in progress. The same command continues and runs only what is missing.

### 4.9 Slew measurement bug (found 2026-12-19, after gate attempt 2)
When a large offset kept the output from reaching 90% of the ideal step, the rising edge was not
measured and the result silently kept the falling edge only (Python's `min(5, nan)` is 5).

- Fixed in `sim/ngspice_sim.py`: both edges are required, an edge the ideal step misses is measured
  between the levels the output really reaches, and repeated time points are dropped.
- Rows with a missing edge: training 52 of 6,500 (35 were over 10% too high, 8 wrongly above
  10 V/us), worst-case 48 of 2,700, margin check 33 of 1,350, near-pass 0. Old and new values:
  `results/phase4/corrected_slew_rows.csv`. The test set was not opened; it may hold such rows too.
- All 7 medium PASS designs so far have both edges measured at all 45 conditions.
- Superseded by 4.10 the same day: the data and the slew GP now use the new definition. This re-check
  took 11,510 slew-only runs.

### 4.10 Slew redefined for Phase 5 (Jose, 2026-12-19)
**Phase 4 verdicts used the steepest slope between 10% and 90% of the step. Phase 5 uses the average
slope from 20% to 80%**, between the levels the output really has before and after the edge. Both edges
are required; a missing edge is NaN and fails. Phase 4 verdicts stay as they are.

Why: with a large Rz the output first jumps by about Itail x Rz and then slews slowly, and the steepest
slope picks up the jump. Full report: `results/phase4/slew_redefined.txt` (`surrogate/reslew.py`).

- All data outside the test set was re-measured (11,845 slew-only runs). **The sealed test set was not
  opened and keeps the old definition**; slew has no gate. `test.csv` must not be used to judge slew.
- Rows above 10 V/us: training 2,954 -> 2,263, near-pass 960 -> 469.
- Only the slew GP was refit, on 6,491 rows. The other 7 GPs give identical predictions, so their gate
  results still hold. CV error (MAE, log10): 0.0326 before, 0.0201 after; near the limit 0.0301 -> 0.0190.
  `results/phase4/cv/` still describes the model before this change.
- Predicted worst-case slew is still too good by 0.46 V/us on average (worst-case set) and 0.16
  (margin check). No margin was added.
- **The 5 hard conditions stay frozen.** The worst slew condition is one of them for 50 of 60 worst-case,
  20 of 24 near-pass, 27 of 29 margin-check designs and all 5 finalists. Mean gap at most 0.38% of the
  limit, largest 8.2%; no design passes slew at the 5 and fails at the 45.
- The 7 medium PASS designs also PASS with the new slew at all 45 conditions (lowest 10.12 V/us, paid
  seed 1), and none rings: residual ripple is 0.000 mV everywhere.
- The probe's 5 finalists have a worst slew of 4.8-5.8 V/us by the new definition, about half the limit,
  so they would not meet the GO rule today. The GO decision stands as made; real PASS designs followed.

**What bad_op and fail mean.** `bad_op`: the simulation ran to the end and the design is broken. Either
its DC operating point is wrong, or its output oscillates or doesn't complete the slew step. `fail`: the
simulator or testbench could not measure, for example a crash, a timeout or a transient that stopped early.
Only `fail` counts as a testbench problem.

**Oscillation check**, from the same slew transient: back-and-forth movement of more than 60 mV (10% of
the step) in the last 0.5 us of either output state is `bad_op`. All future simulations have it.

**Known limit of the stored data.** Only the 8 training rows whose slew could not be measured are labelled
bad_op. The check finds 113 oscillating rows among the 1,164 training rows with PM below 35 deg, and none in
a sample of 300 rows above that. So at least **105 are still marked ok**, and their slew values mean nothing. None can meet a sheet with PM > 60 deg. They stay in
for now; the other sets were not checked.

## 5. Agent
A plain Python loop on the Claude Messages API (Claude Sonnet 5.5, `claude-sonnet-5-5`), with
ngspice running locally.

**Tools take numbers only.** No tool argument is free text, a name, a path or code. Each is
checked for type and range before anything runs.

| Tool | Arguments | Returns |
|---|---|---|
| `simulate` | the 12 knob values; list of condition numbers 0-44 (the order of `pvt_grid()`) | design ID (a number) and measurements. The 5 hard conditions always run first; the others only if the design passes that screen |
| `check_spec` | design ID | verdict and margins, judged on stored results |
| `surrogate_suggest` | n; optional low and high value per knob | candidates, labelled "prediction" |
| `get_history` | number of designs to list | designs tried, margins, budget left |

The prompt lists the condition numbers of the 5 hard conditions and of all 45. Rz = 0 switches
the resistor off, so there is no `set_topology` tool.

The one-line reason for each decision is not a tool argument. The agent writes it as text before
the call and the program logs it; a call without one is logged as "no reason given". (Attempt 2 and the
paid runs of 2026-12-20 refused such calls once; since 7.4 they run.)

Guardrails, enforced in code:
- The program writes the verdict, not the LLM. PASS needs `check_spec` PASS on all 45 real
  simulations.
- Caps per run on the medium sheet: 900 simulations, $1, 60 min. Cost is checked before each API
  call. 45 simulations are reserved for the final check.
- Out-of-range values return an error. Repeated simulations come from cache.

**Approved budget for a medium run (Jose, 2026-12-19):**
- 900 simulations, 60 min, $1.
- At most 10 surrogate rounds. After each one all 8 GPs are updated by appending the new rows. The
  hyperparameters stay fixed. Every run starts with a full rebuild from the saved model, and a test
  checks that appending equals a full rebuild.
- At most 8 full checks (the 40 other conditions, after the 5-condition screen).
- The agent's own simulations go through the same 5-condition screen and count toward the 900. No
  simulation bypasses the budget.
- The 45 reserved simulations are for the closing report. It is the only step that may run the other
  40 conditions on a design that failed the screen, and it can't turn that design into a PASS by
  any other rule than `check_spec`.

Planned split: 200 for surrogate candidates (10 x 4 x 5), 320 for full checks (8 x 40), 335 for the
agent's own simulations, 45 reserved. Time: 0.5 min load, 11 surrogate, 10 simulation, 28 for Claude
(a limit, not an estimate), and no new round in the last 10 min.

Expected waste from the PM error, measured on the 24 near-pass designs and the 5 finalists: 5 of 21
designs that the surrogate liked failed PM at the 5 conditions (5 simulations each); 0 of 16 that
passed there failed PM at all 45 (95% upper bound about 17%).

Verdicts:
- PASS.
- CANNOT MEET: at least half the budget is used and even the surrogate's optimistic (+2 sd)
  search finds no candidate. (Phase 4 rule; replaced for Phase 5, see 7 and 7.2.)
- NOT FOUND: a cap was hit without that evidence.

The last two report the best design with a full 45-condition check, its margins, and the blocking
spec and condition. They mean "not with this topology, ranges and budget", not a proof.

Test sheets for this: one absurd (GBW > 200 MHz under 50 uW), one where two specs conflict.

Phase 4 gate: easy sheet 5 of 5, both impossible sheets reported correctly, no cap exceeded.
One medium run as a preview; the 4-of-5 medium test stays in Phase 5.

### 5.1 Gate attempt 1 (2026-12-19, Sonnet 5.5): NOT MET
Eight paid runs, run by Jose, $0.18 in total. Verdicts are as the program wrote them.

| Sheet | Seed | Verdict | Stopped by | Simulations | Rounds | Replies | Cost |
|---|---|---|---|---|---|---|---|
| easy | 1-5 | PASS, 5 of 5 | pass | 1 each | 1 each | 2 each | $0.008-0.013 each |
| impossible_gbw | 1 | **NOT FOUND** | the agent stopped | 5 + 40 closing | 1 | 7 | $0.048 |
| impossible_conflict | 1 | **NOT FOUND** | the agent stopped | 5 + 40 closing | 1 | 5 | $0.034 |
| medium (preview) | 1 | PASS | pass | 55 | 1 | 6 | $0.051 |

- Easy: met. Caps: met. **Impossible sheets: not met**, so the gate is not met.
- On both impossible sheets the agent's main argument was right (for the conflict sheet, 40 V/us into
  2 pF needs about 80 uA in M7, which alone is about 151 uW against a 40 uW limit). But it stopped
  after 1 simulated design and 1 of 10 rounds. CANNOT MEET needs half the simulations or half the
  rounds, so NOT FOUND is the correct verdict under the rule, and it stays.
- The agent was told to test until about half the budget was used, but not that stopping earlier
  decides the verdict, and the reminder offered to end the run.
- 6 replies with tool calls gave no reason: the second reply of every easy run and one on impossible_gbw.
- Medium: the agent raised Cc of a surrogate candidate from 0.646 to 0.8 pF to fix its phase margin and
  passed all 45 conditions. Swing is again the tightest spec, +0.9%. One run, so no claim about the
  agent against the no-LLM script (60-80 simulations in its 5 runs).

### 5.2 Gate attempt 2 (2026-12-19, Sonnet 5.5): MET by the rule as written, with a caveat
Same model and verdict rule; new prompt, reminder and reason check (commit `8126109`); new seeds.
Eight paid runs, run by Jose, $0.32 in total. Verdicts are as the program wrote them.

| Sheet | Seed | Verdict | Stopped by | Simulations | Designs | Rounds | Replies | Cost |
|---|---|---|---|---|---|---|---|---|
| easy | 6 | PASS | pass | 1 | 1 | 1 | 3 | $0.019 |
| easy | 7 | PASS | pass | 5 | 5 | 1 | 10 | $0.057 |
| easy | 8 | PASS | pass | 1 | 1 | 1 | 3 | $0.027 |
| easy | 9 | PASS | pass | 1 | 1 | 1 | 3 | $0.021 |
| easy | 10 | PASS | pass | 1 | 1 | 1 | 3 | $0.013 |
| impossible_gbw | 6 | CANNOT MEET | the agent stopped | 5 + 40 closing | **1** | 5 | 6 | $0.061 |
| impossible_conflict | 6 | CANNOT MEET | the agent stopped | 10 + 40 closing | **2** | 5 | 8 | $0.083 |
| medium (preview) | 6 | PASS | pass | 55 | 3 | 1 | 4 | $0.039 |

**Caveat: both CANNOT MEET verdicts came through the 5-rounds path, with only 1 (gbw) and 2 (conflict)
simulated designs.** The agent asked for rounds to reach the threshold and said so in its reasons.
Most rounds had no new results to learn from, so the evidence is mainly the offline surrogate, not
this run's simulations. The rule allowed it; a tighter rule is to be decided before Phase 5.

- Optimistic (+2 sd) score of the closing search: -0.78 (gbw) and -0.66 (conflict); above 0 would
  have meant NOT FOUND.
- 6 replies with tool calls gave no reason, all on the easy sheet. All were refused, and the next
  reply gave one.
- Medium: the agent lowered Cc of a surrogate candidate from 0.628 to 0.54 pF to raise its GBW and
  passed all 45 conditions. Swing is again the tightest spec, +0.8%.

## 6. Budget unit
One unit = one ngspice run at one condition. Medium = 900 per run (20 full checks, about 5 min of
simulation). Easy stays at 60. Every method, random search included, uses the same evaluator:
the 5 hard conditions first, then the other 40 only if those pass. Full checks are reported as a
second column, next to the surrogate's one-time offline cost.

## 7. Phase 5 benchmark: additions (Jose, 2026-12-19)

**Why.** In free rehearsals a script without an LLM passed the medium sheet in 5 of 5 runs (seeds
1-5, real ngspice, real surrogate). So success rate on medium can't show whether the LLM helps.

| Seed | Simulations to first PASS | Worst-case power | Tightest spec |
|---|---|---|---|
| 1 | 80 | 143 uW | swing +2.0% |
| 2 | 80 | 119 uW | swing +4.5% |
| 3 | 80 | 164 uW | swing +1.7% |
| 4 | 60 | 239 uW | swing +1.8% |
| 5 | 60 | 257 uW | swing +0.4% |

Every medium PASS so far is within 4.5% of the limit on swing, and swing is the tightest spec in all
five. These are passes with little margin, and swing may limit how far power can go down.
These runs stopped at the first PASS, so their powers are not a benchmark result.

**Baseline without an LLM.** The script (`agent/fake.py`) asks the surrogate for 4 designs,
simulates them, fully checks those that pass the 5-condition screen, and repeats. It is the
"surrogate-only" method of `PLAN.md` for the v2 knobs. It uses the same tools, surrogate, screen
and caps as the agent, so the only difference is who decides.

**Continue after the first PASS.** A new mode, used identically by every method: the run does not
stop at the first PASS but goes on to lower the worst-case power until the budget ends. Same
simulations, rounds, full checks and time limit for all. Only designs with a `check_spec` PASS on
all 45 real simulations count. Built 2026-12-20 (`--continue`), details in 7.3.

**CANNOT MEET rule for Phase 5 (approved by Jose 2026-12-19, before any Phase 5 run).** It replaces
"half the simulations or half the rounds". Every method needs 1 and 3; methods that use the surrogate
also need 2:
1. At least **20** different designs simulated at the sheet's screening conditions. The closing report
   doesn't count.
2. Surrogate methods only: at least **5** surrogate rounds that count. After the first, a round counts only if at least **2**
   new designs were simulated since the previous round.
3. The optimistic (+2 sd) search finds no candidate, and then the program simulates the 5 best designs
   of that search at the screening conditions and all 5 fail. These simulations (25 on medium) are
   reserved from the 900, like the 45 of the closing report.

Anything less is NOT FOUND. Phase 4 verdicts stay as they are. Under this rule both attempt 2 verdicts
would have been NOT FOUND (1 and 2 designs). Built 2026-12-20, details in 7.2.
Random search and hand gm/ID use no surrogate, so rule 2 does not apply to them (Jose, 2026-12-19). The
final test in rule 3 is run by the program for them too, with the same surrogate search.

**Comparison**, per method and seed, within the same budget:
1. Lowest worst-case power (highest of the 45 conditions) among the designs that PASS.
2. Simulations to the first PASS.
3. Dollars (API cost; 0 for methods without an LLM).

**GBW (Jose, 2026-12-19).** The sheets' `gbw_MHz` is the unity-gain frequency. A large Rz stretches it
without making the amplifier faster: easy seed 7 goes from 9.7 to 47 MHz between Rz = 0 and
12.9 kOhm, while gm1/(2 pi Cc) stays at 10 MHz and settling slows from 58 to 109 ns.
**9 of the 10 Sonnet easy PASSes (seeds 1-10) meet the GBW limit only this way**: their gain x
frequency is 7-16 MHz; only seed 4 is above 20 (24.1 MHz). On medium, 6 of the 7 PASS designs stay
above 20 MHz at all 45 conditions; paid seed 1 falls to 18.2 MHz (30 of 45 above 20).
- The medium limit stays as it is for Phase 5.
- Two columns are **required in every Phase 5 result**, as worst case over the sheet's conditions:
  true gain x frequency, taken where the gain is 20 dB, and settling time (to 2%, 10 mV step, unity
  gain buffer, 2 pF). Built 2026-12-20, see 7.1.
- The hard sheet will use the true gain-bandwidth as its limit.

Runs without a PASS are reported as such, never dropped. The surrogate's one-time offline cost
(14,860 simulations, plus 1,350 for checks) is shown next to the per-run cost.

### 7.1 The two report columns (approved by Jose, 2026-12-20)
**Gain x frequency** (`gain_freq_MHz`): 10 x the frequency where the gain falls to 20 dB, from the AC sweep
every simulation already runs. No extra simulation. Worst case = lowest.
- If the gain crosses 20 dB more than once (peaking), the first fall counts: the lowest value.
- Missing if the gain is not above 20 dB at 1 Hz, or never falls to 20 dB. This changes no status.

**Settling time** (`settling_ns`): unity-gain buffer, 2 pF, 10 mV step up and down. From the middle of the
input edge until the output last leaves +-2% of the step around its real final level. Slower edge, worst
case = highest. Small-signal only; large-signal speed is covered by slew.
- Missing if an edge is too small, cut short or never settles. If any condition is missing, no worst case
  is given, only how many conditions were measured.
- One extra ngspice run per condition, about 12 s for 45 (the sheet's own 45-condition check takes 15 s).
  It is a run of its own because it needs tighter solver settings (0.5 ns step, reltol 1e-5) and because a
  4th op-amp in the main netlist would change slew slightly (up to 0.0003%).

**In the report.** After the verdict is decided and logged, the program measures the reported design and
every other design with a PASS, at most 8, lowest power first. These "report simulations" (45 per
design on medium) follow the same rule for every method, don't count against the 900, and are shown
separately, like their time. No method sees
either number. Sheets, `check_spec`, data and model are unchanged.

### 7.2 CANNOT MEET rule, details (approved by Jose, 2026-12-20)
- **Different designs.** Two designs closer than 0.05 in the 12 scaled knobs (0-1 each, log scale, Rz
  linear) are the same design. This one spacing is used for the 20 designs, for the 2 new designs per
  round, and for the 5 designs of the final test, which must also be that far from every design already
  simulated.
- **What counts.** A design counts once it was simulated at all screening conditions. `bad_op` (broken
  design) counts as a failing design. `fail` (could not be measured) is not evidence: such a design
  doesn't count among the 20, and one among the final 5 gives NOT FOUND.
- **Rounds.** The first round counts; a later one only after at least 2 new designs since the round
  before it. A round that returns no candidates does not count.
- **Final test**, run by the program after the method has finished and only with enough evidence. The
  surrogate learns the run's last results. The optimistic (+2 sd) search and the 5 designs are both judged
  at the screening conditions with the sheet's plain limits, without the extra 2.5 deg of PM. A candidate
  above the limits, fewer than 5 new designs, or one of the 5 that meets the limits gives NOT FOUND.
- **Limit of the final test.** The 5 designs test the area the surrogate finds most promising, not the whole
  design space, and they can be similar: on impossible_gbw (free rehearsal, seed 31) the closest two were
  0.052 apart. CANNOT MEET is strong evidence, not a proof.
- **No PASS from it.** If one of the 5 meets the limits, `summary.json` shows it with a note. The program
  found it, not the method, so the run has no PASS, also on the easy sheet.
- **Budget.** Kept back from the method: 45 + 25 on medium (it can use 830 of the 900), 1 + 5 on easy.
- The agent's prompt, reminder and tool replies show the same counts the verdict uses. It never sees the
  results of the final test.
- Phase 4 verdicts stay as recorded. A test replays the calls of gate attempt 2 under the new rule: 1 and 2
  different designs, 1 counted round each, so NOT FOUND.

#### Paid runs under the new CANNOT MEET rule (2026-12-20, Sonnet 5.5, commit `ba3118c`)
Run by Jose, seed 32, $0.45 in total. Verdicts are as the program wrote them.

| Sheet | Verdict | Simulations | Different designs | Counted rounds | Replies | Cost | Final test |
|---|---|---|---|---|---|---|---|
| impossible_gbw | CANNOT MEET | 165 | 20 | 5 of 5 | 15 | $0.27 | all 5 failed, best GBW 33 of 200 MHz |
| impossible_conflict | CANNOT MEET | 170 | 21 | 5 of 5 | 12 | $0.18 | all 5 failed, best slew 9.7 of 40 V/us |

- Both agents stopped by themselves right after the evidence was enough.
- **The ERROR folders `impossible_gbw_seed32_paid_20261220_095200` and `_095414` are key-setup failures** (a
  badly pasted key): the API refused the first token count, so no reply, 0 simulations, $0. They are not
  agent failures and don't count as runs.
- Both agents thought power has a floor of about 65-84 uW. It has none: 34 uW at Itail 5 uA and ratio 1.5
  (4 highest-power conditions). They had raised the ratio while lowering Itail. `power_uW` is the whole VDD
  current: reference + M5 + M7, so VDD x Itail x (2 + ratio) has every term. Simulated power was on average
  13% above it (up to 45%), because M7 carries 2-71% more than ratio x Itail: it is one wide transistor, not
  copies of MB, and in the models current is not proportional to width. Open: say so in the agent's prompt.

### 7.3 Continue after the first PASS, details (approved by Jose, 2026-12-20)
`python3 -m agent.run --continue`, for every Phase 5 run. Without the option a run stops at its first PASS,
as in Phase 4.
- **Goal after a PASS:** the lowest worst-case power among designs with a `check_spec` PASS at all the
  sheet's conditions. The lowest-power PASS is reported, not the first or the last.
- **Surrogate.** After a PASS it ranks candidates by **pessimistic** worst-case power (mean + 1 sd in log
  power, as the Phase 3 optimizer did), among those predicted to meet every limit with the usual margins and
  to beat the best PASS. If there are too few, the rest are the ones closest to that. New candidates are
  drawn around the 3 cheapest PASS designs and at random. The same for the agent and the script.
- **Full checks: 10 per run, the same for every method** (8 without `--continue`, as in Phase 4). A full
  check is refused, at no cost, if the design's power at the screening conditions is not below the best
  PASS: it can't win.
- **Pre-check (Jose, 2026-12-20).** The worst power over 45 conditions can be 5.0% above that at the 5. So
  after a PASS the two conditions with the highest power outside the 5 run first: fs 125C 1.89V and sf -40C
  1.89V. If the power there is not below the best PASS, the full check is refused and not used. The
  simulations count against the 830. On 89 stored designs the largest underestimate falls from 5.0% to 0.7%.
  Why: in the first 5 rehearsals 13 of 40 full checks went to designs that passed but did not beat the best.
  With 8 checks and the pre-check, 4 of 5 rehearsals still used all 8 with 154-212 simulations left, so Jose
  raised the limit to 10 (2026-12-20).
- **Caps are frozen (Jose, 2026-12-20).** 10 full checks is final. No cap changes before or during the
  benchmark, whatever the rehearsals show: simulations, surrogate rounds, full checks, time and money stay as
  written here, for every method.
  Bug fixes are still allowed (fixing a crash is not a cap change), but each one must be reported to Jose,
  tested, and recorded in this plan. The rehearsals with 10 checks only check that it works; they are not used
  to pick settings.
- **Budget.** 830 simulations on medium for the whole run; the 70 reserved ones are not released after a
  PASS. 10 rounds and 60 min as before.
- **Money: $2 for paid runs with `--continue`**, $1 for all others, fixed before any benchmark. A continue run
  is estimated at $0.80-1.35, and the program stops early to keep money for the next reply, so $1 would have
  ended the rehearsal runs at 520-680 of 720 simulations. Dollars are reported for every run.
- **A PASS is never lost:** after a crash, a cap or Ctrl-C the best PASS is reported with the stop reason.
- **Baseline setting, fixed before any benchmark: the script asks for 8 designs per round** and runs full
  checks lowest screening power first. The Phase 4 rehearsals used 4 per round; with 4 it could use at most
  600 of the 830 simulations, with 8 up to 800, plus pre-checks that end in a refusal.
  It pays nothing, so the money cap does not apply to it. The cap applies to every paid run.
- **Report:** every PASS in order (simulations, rounds, minutes, dollars, power, tightest spec), the first
  PASS, the best power after 200, 400, 600 and 830 simulations, full checks used, failed and refused, and the
  margins of each PASS design next to its gain x frequency and settling time. Low-power designs sit close to
  the limits, so the margins must be read together with the power.

### 7.4 Prompt corrections before the benchmark (approved by Jose, 2026-12-20)
- **Wrong M5 sentence.** The prompt said "High gmid_in lowers VGS1 and can push M5 out of saturation". The
  effect is the opposite: the inputs sit at VDD/2, so a lower VGS1 gives M5 more voltage. In the training data
  M5 is saturated in 78% of the rows with the lowest quarter of gmid_in (10-16) and 100% with the highest
  (22-24). Now: "Low gmid_in raises VGS1 and can push M5 out of saturation, which hurts CMRR."
- **All Phase 4 paid runs and the paid runs of 2026-12-20 (seed 32) used the wrong sentence.** Their verdicts stay
  as recorded; they rest on simulations. The two key failures of that day never reached the agent.
- **Power sentence added:** simulated power is usually 3-16% above Itail x (2 + ratio) x VDD (middle half of about
  6,000 training rows, median 7%), and over 25% for one in ten.
- **Replies without a reason are no longer refused.** The calls run, the last result carries a short reminder, and
  the log says "no reason given". Refusing made the agent pay twice: 30% of the dollars of the paid
  impossible_gbw run (seed 32) and 7% of impossible_conflict. The reason never affects a verdict.

### 7.5 Benchmark protocol (approved by Jose, 2026-12-20)
- **Sheets:** easy, medium, impossible_gbw, impossible_conflict. The hard sheet is a separate later stage.
- **Methods:** agent (Sonnet 5.5, medium effort), the surrogate script, random search, hand gm/ID (7.6), and on
  medium only the agent without the surrogate tool (7.7).
- **Seeds:** 51-55, the same for every method. Hand gm/ID has no randomness: one run per sheet, labelled so.
- **Runs:** 20 agent, 20 script, 20 random, 4 hand, 5 agent without surrogate = 69, all with `--continue` and the
  frozen caps (7.3).
- **Order:** sheet by sheet, then seed by seed, one run at a time, nothing else heavy running. Jose starts the
  paid runs.
  - Changed by Jose on 2026-12-20, before the first benchmark run: the free runs (script, random, hand) go in
    protocol order on their own, overnight if need be (`python3 -m bench.phase5 run-free`), skipping the paid ones;
    Jose does the paid runs in their own protocol order in separate sessions. Reason: runs are independent (a fresh
    model each run, nothing carried over, and the lock in 7.10 stops two runs overlapping), so the order between
    methods can't change any result.
- **Repeats:** only runs with 0 simulations and $0; the failed folder is kept and listed. Every other run
  counts, including crashes and cap stops.
- **Bug fixes during the benchmark:** reported, tested and recorded here. Earlier runs stay in the table marked
  "before the fix" and are not repeated.
- **Frozen before the first run:** code commit, prompt, surrogate file (with its checksum), seeds, caps, hand recipe.
- **Reported for every run:** verdict and stop reason; simulations to the first PASS; lowest worst-case power and
  that design's margins; gain x frequency and settling time; full checks, minutes, dollars; and, for methods
  that use the surrogate, its one-time offline cost next to these.
- **Early stops (Jose, 2026-12-20):** the program still answers at most 2 times when the agent stops calling
  tools; the third stop ends the run. Every run's table row shows simulations used next to the best power after
  200, 400, 600 and 830 simulations (15, 30, 45, 54 on easy), so a run that stopped early is compared at the
  same simulation counts. A mark past the run's last simulation shows its final value, labelled as such.
- **Summary:** every run is shown, plus PASS count out of 5, median and range. A run without a PASS ranks below
  every PASS; with fewer than 3 PASSes there is no median power.
- **Wording:** only "lower in n of 5 seeds in this benchmark". 5 seeds support no strong claim: no
  significance tests, no general statement that one method is better.
- **Impossible sheets:** CANNOT MEET and NOT FOUND are reported as they are. A PASS there would mean a bug.

### 7.6 Hand gm/ID recipe: FROZEN 2026-12-20, before any simulation of it
Name in every table: **"textbook gm/ID recipe, written by Claude Code from textbook rules, approved by Jose before
any simulation"**. Claude Code had seen many earlier results of this circuit, so it is not a blind design. It uses
formulas and the gm/ID lookup table, never the surrogate. It is never adjusted after seeing results.

**First design** (CL = 2 pF; a sheet without a limit puts no demand on that step)
1. Cc = 0.22 CL = 0.44 pF (textbook rule for 60 deg).
2. gm1 = 2 pi x GBW limit x Cc x 1.33 (gm lost at 125 C; 1.1 on the easy sheet).
3. gmid_in = 18.
4. Itail = the larger of 2 gm1 / gmid_in and 1.2 x slew limit x Cc (1.1 on the easy sheet).
5. gmid_6 = gmid_mir = 14, L_6 = L_mir = 0.5 um: matched, so M6 and M7 stay balanced.
6. ratio from gm6 = 10 gm1 (second pole at 2.2 x GBW): ratio = 10 gmid_in / (2 gmid_6) = 6.43.
   Output-stage slew: also ratio x Itail >= 1.2 x slew limit x (CL + Cc) (1.1 on the easy sheet). If not met, raise
   ratio, up to 8, then Itail. On medium it already holds: 52.5 uA against 29.3 uA needed. On
   impossible_conflict too: 135.8 uA against 117.1 uA. The other two sheets have no slew limit.
7. gmid_tail = 15, L_tail = 1 um, L_in = 0.5 um.
8. Rz = 1/gm6, recalculated after every change.
9. Clip to the knob ranges. M6 too wide: gmid_6 and gmid_mir -1, down to 6. M7 too wide: gmid_tail -1, down to
   8. Still too wide: ratio in 10% steps, then Itail in 10% steps.

Medium: Itail 8.17 uA, ratio 6.43, Rz 1.36 kOhm, about 130 uW by hand.

**After a failed simulation:** one change, for the spec that misses its limit by the largest percentage.

| Problem | Change |
|---|---|
| Broken bias point, or M5 not saturated (handled first) | gmid_in +2 and gmid_tail +2 |
| Gain | L_in, L_mir, L_6 x 1.25 |
| GBW or slew | Itail x 1.15 |
| Phase margin | ratio x 1.2; if already at 8, Cc and Itail x 1.2 |
| Swing | gmid_tail, gmid_6, gmid_mir +1.5 |
| CMRR | L_tail, L_mir x 1.25 |
| PSRR | L_mir, L_6, L_tail x 1.25 |
| Power | Itail x 0.9 |

If a change is impossible or repeats an earlier design, take the next failing spec. If none is left, stop.

**After the first PASS**
1. Lower Itail in 8% steps, at the screening conditions only, until one fails. Go back one step and do the same
   with ratio.
2. Full-check the cheapest design that passed the screen. If it fails, full-check the next cheapest.
3. Repeat with 4% steps, then 2%, then stop.

On the impossible sheets it may run out of changes before 20 designs and end as NOT FOUND. That is reported as it
is; no designs are added to reach 20.

**Clarifications, decided by Jose on 2026-12-20 before any simulation of the recipe** (the text above is unchanged;
these settle details it left open, found while coding it in `bench/handgmid.py`):
- **B. Step 9 after a change.** After a fix-table change, step 9 is applied to make the design buildable (M6 too
  wide: gmid_6 and gmid_mir -1; M7 too wide: gmid_tail -1; then ratio, then Itail). "Impossible" means a change that
  can't move any knob (all at the end of their range). The next failing spec is taken if the change is impossible,
  if step 9 can't make it buildable (a transistor too narrow or a gm/ID out of the table), or if the result repeats
  an earlier design. Reason: without this the baseline stalls on width bookkeeping, not circuit physics (on medium a
  second gain change, L x 1.25 twice, already makes M6 wider than 100 um at gmid_6 = 14).
- 1. At the 5 screening conditions a miss is measured against the screening limits (PM 62.5 deg); elsewhere
  against the sheet's limits.
- 2. A spec that could not be measured counts as the largest miss.
- 3. "Broken bias point" means `bad_op` only; a simulator `fail` is not one (its unmeasured specs fall under 2).
- 4. A full check that the program refuses (pre-check, or not below the best PASS) is treated like a failed one:
  the recipe goes on to the next cheapest design.
- Noted, no change: with Cc = 0.22 CL and ratio 6.43 the output-stage slew condition of step 6 always holds
  (6.43 x 1.2 x 0.44 > 1.2 x 2.44), so its "raise ratio, then Itail" branch never runs; it is coded and tested.
  If the cheapest designs keep failing their full checks, the rule as written can use all 10.
- The recipe has no randomness; `--seed` only sets the surrogate seed of the program's final test for CANNOT MEET.
- Bug fix, 2026-12-20, found in the first free rehearsal (medium, seed 61, commit `64928df`): the code read a too-wide
  width from the error text, which rounds to 3 digits, so M7 at about 100.2 um ("100 um") was not seen as too wide
  and step 9 did not run; the swing change after design 7 was dropped and the run ended NOT FOUND after 7 designs.
  Fixed in the code only (the recipe text is unchanged), with a test; the rehearsal was run again.
- Free rehearsals, medium, seed 61 (not a benchmark seed), recipe frozen throughout:
  1. Before the fix: NOT FOUND, stopped after 7 designs because of the bug above (75 simulations).
  2. After the fix: NOT FOUND after 9 designs and 85 simulations (45 by the recipe, 40 for the closing report), no
     full check, 0.7 min. Design 1 had M5 out of saturation (gmid_in, gmid_tail +2); designs 2-7 fixed PM and swing
     in turn; from design 7 only swing failed, and the swing change (+1.5) made M7 too wide, so step 9 took
     gmid_tail back down: designs 8 and 9 alternate, the next would repeat design 8, and no other spec failed, so
     the recipe stopped as written. Reported design: design 6 (GBW -2.0%, swing -1.6%). The recipe is not changed.

### 7.7 Agent without the surrogate tool (approved by Jose, 2026-12-20)
`python3 -m agent.run --sheet medium --continue --no-surrogate`: medium sheet only, with `--continue` only.
- Same model, caps, screen, pre-check, prompt and verdict rules as the agent. Only `surrogate_suggest` is
  removed: from the tools, from the prompt (the lines about the tool, its predictions and its rounds) and from
  the budget shown to the agent. Everything else in the prompt is word for word the same (a test checks this).
- CANNOT MEET needs 20 different designs and the program's final test; no surrogate rounds (7, rule 2). The final
  test is the program's, so it still uses the surrogate.
- Folder names end in `_continue_nosurrogate`; `summary.json` has `"method": "agent without surrogate tool"`.
- The free stand-in for it (`ScriptedLLM(own=True)`) simulates random buildable designs from a fixed seed. It
  only tests the program and is not a benchmark method.
- Runs: a paid trial on seed 61 first, then seeds 51-55, both by Jose. Expected $0.30-1.50 a run.

### 7.8 Pre-benchmark paid trials with --continue (seed 61, 2026-12-20)
Run by Jose to test the final prompt. Not benchmark runs: seed 61 is not a benchmark seed. The agent runs used
commit `907e3df`; the run without the surrogate tool used `8bf1e16`, whose agent prompt is byte-identical.

| Method | Sheet | Verdict | Best power | Simulations used | Rounds | Full checks | Replies (no reason) | Cost | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| agent | easy | PASS | 54.2 uW | 23 of 54 | 3 | none needed | 25 (3) | $0.23 | 3.7 |
| agent | medium | PASS | 79.8 uW | 325 of 830 | 2 | 6 used, 0 failed | 26 (3) | $0.29 | 6.1 |
| agent without surrogate tool | medium | PASS | 78.9 uW | 320 of 830 | none | 6 used, 0 failed | 30 (1) | $0.26 | 5.1 |

- No crashes. 3 tool errors, each refused without a simulation: Itail 4.8 below its range, and two designs too
  wide to build.
- The 6 replies without a reason ran with the reminder. All came right after a surrogate round.
- Both runs ended because the agent stopped a third time. After the first two stops the program's answer
  ("unused budget has no value") made it go on, and both times it found lower power. Medium left 505
  simulations, 8 rounds and 4 full checks unused.
- Cost was below the estimate of $0.80-1.35: about 25 replies, not 40, and at most 34k tokens of context, not
  92k. About $0.011 a reply.
- Tightest margins of the best designs: PM 0.4% (easy); slew 0.6%, GBW 3.7% (medium).
- Without the surrogate tool: no crashes, only `simulate` was used. 5 tool errors, none simulated: Rz written as
  3000 (ohms, not kOhm; the agent corrected it in the next reply) and 4 designs too wide to build. First PASS at
  75 simulations (201 uW), best at 320 (78.9 uW); tightest margins swing 2.2%, GBW 3.3%. It stopped three times
  like the agent and left 510 simulations and 4 full checks unused. Its best power is within 1.2% of the agent's
  on this one seed: no conclusion from one run.
- In both agent runs the best design was an unchanged surrogate suggestion, from a round made after the agent's own
  edits (3-8 knobs changed) had found lower power. The attribution analysis (classes a/b/c, origins labelled
  "inferred") is built after the freeze.

### 7.9 Random search on the 12 knobs (approved by Jose, 2026-12-20)
`python3 -m bench.random12 --sheet <sheet> --seed <N>`, out in `results/phase5/random12/`.
- Designs drawn like the training data (log-uniform over the box, Rz = 0 for a third, else 0-15 kOhm) from
  numpy's `default_rng(seed)`, **without the M5 headroom filter**: that rule was fitted on simulations. A design
  that can't be built is drawn again at no cost; the summary counts these (`redrawn_unbuildable`).
- Each design goes through the agent's `Session`: screen first, full check only if the screen passes, the same
  refusals, pre-check, caps, closing report, verdict and final test. No surrogate rounds; CANNOT MEET needs 20
  different designs and the final test. The surrogate is loaded only if the final test runs.
- It stops at the simulation cap, the time cap, or when no full checks are left (no further design could
  become a PASS).
- The end-of-run code (verdict, progress, report columns, summary.json) moved from `agent/run.py` to
  `bench/record.py`, unchanged, so every method writes the same summary. Checked: the agent's prompts, first
  messages and tools are byte-identical to `907e3df`, and a scripted easy run gives the same summary.json
  (same keys and types; same values apart from timings).
- Free rehearsal, medium, seed 61 (not a benchmark seed): NOT FOUND after 870 simulations (830 plus the closing
  report), 166 designs, 148 unbuildable draws redrawn. No design passed the screen, so no full check; the final
  test's optimistic search found a candidate. 12 min.

### 7.10 Runner and results table (approved by Jose, 2026-12-20)
`bench/phase5.py`, out in `results/phase5/<method>/` (agent, agent_nosurrogate, script, random12, handgmid).
- `list`: the 69 runs in protocol order (per sheet: the hand recipe once with seed 51, then seed by seed: agent,
  agent without surrogate on medium, script, random), each done / missing / repeat allowed, and the next commands.
  Paid runs are only printed; nothing in the runner can start one.
- `run-free`: every free run still to do, in protocol order, one at a time (7.5). It waits while another run holds
  the lock, and tries a run that ended with 0 simulations and $0 once more; any other run counts.
- Lock: every method takes `results/phase5/.running` (its pid) and refuses to start (exit 75) while a live run
  holds it, from either terminal; a dead run's lock is cleared.
- `agent.run --benchmark`: needs `--continue`, seeds 51-55, one of the 4 sheets and the default model; writes to
  `results/phase5/`, takes the lock and adds the stamp. Without it nothing changes (checked: prompts, first messages
  and tools byte-identical to `907e3df`, SHA-256 `ce9fac9f...`; a scripted easy run gives the same summary.json).
- Stamp in every benchmark summary.json: git commit and whether the tree was clean, the surrogate file's SHA-256,
  the prompt's SHA-256 (agent runs) and the caps. `FROZEN_COMMITS` in `bench/phase5.py` lists the freeze and each
  later bug fix; the table marks "before the fix: ...", "not a frozen commit" and "uncommitted changes".
- `table`: `results/phase5/table.md` and `table.csv`. Per run: verdict, stop reason, simulations used (before the
  closing report), simulations to the first PASS, best power after 200/400/600/830 (15/30/45/54 on easy), with
  marks past the last simulation shown as "(final)", lowest worst-case power and its two tightest margins, gain x
  frequency, settling, full checks, minutes, dollars, the offline surrogate cost for methods that use it ("final
  test used it" for the others when it ran), and notes (repeated folders, crashes, fixes). Per sheet and method:
  PASS count, median (none below 3 PASSes) and range. Comparisons only as "agent lower in n of 5 seeds in this
  benchmark", paired by seed; the hand recipe's one run is compared with each seed.

### 7.11 Free rehearsal of the runner (approved by Jose, 2026-12-20)
`bench/rehearse_phase5.py`: script, random and hand on the 4 sheets with seed 71 (12 runs), one at a time. It checks
that everything works, not settings: nothing frozen changes after it except bug fixes.
- It runs the real `run_free` with the output folder (`results/phase5_rehearsal/`) and the seeds replaced; the
  script goes through `--benchmark`. Nothing may be written to `results/phase5/`.
- Each run is its own process, so the surrogate's memory is freed before the next one starts (peak 6.82 GB, on the medium script run of the rehearsal); earlier
  parallel rehearsals ran out of memory. Each run's peak memory is logged.
- At the end: every run's verdict and stamp, the table, the lock, and the real `list` (must show 0 done) and
  `run-free --dry-run` (must show 44).

### 7.12 Before the freeze: rehearsal result, changes and known limits (Jose, 2026-12-21)
**Rehearsal (7.11), run by Jose on 2026-12-21:** 12 runs in 85 min, all stamped, lock released, `results/phase5/`
untouched, real `list` 0 done and 44 free commands. Peak memory 6.82 GB (medium script).
- Hand recipe on both impossible sheets: NOT FOUND after 166 designs and 830 simulations, while random gets
  CANNOT MEET. It is the rule as written, not a bug, and stays unchanged: from about design 3 nearly every change
  is Itail x 0.9 (power) or Itail x 1.15 (GBW or slew), and 0.9 x 1.15 = 1.035, so Itail wanders without an exact
  repeat and the recipe never runs out of changes. Most of those designs are within 0.05 of one already counted:
  only 14 (impossible_gbw) and 9 (impossible_conflict) different designs against the 20 required, so there is no
  final test and the verdict is NOT FOUND. Reported as it is.

**Changes before the freeze** (no change to methods, caps, seeds, prompt, recipe or evaluator). Two prompt references,
both checked on non-empty output (Claude Code's comparison script, 2026-12-21):
- the agent: system prompts and first messages for the 4 sheets with and without `--continue`, plus the tool list,
  identical to `907e3df`, SHA-256 `ce9fac9f933f107e24fac132bb1173a17fee62e57c0dc31c965ea43ae2ba35d8` (38,131 bytes);
- the agent without the surrogate tool (medium, `--continue`): system prompt, first message and tool list identical
  to `8bf1e16`, where that method was committed, SHA-256
  `6978e5e4df3aa21f5e6253cbbc2c8a5ecc13c2c6b3419f0e817f2e730c387504` (6,608 bytes). Its hash differs from the
  agent's because it is a different text (no `surrogate_suggest`, a different budget line), not because it changed.
- Stop reason of the scripted stand-in: "the script stopped" (it said "the agent stopped"). The paid agent is unchanged.
- Code fingerprint in the stamp: SHA-256 over every tracked file in agent/, bench/, sim/, spec/ and surrogate/ as
  it is in the working tree, data files included (spec YAML, gm/ID table); untracked files there that git doesn't
  ignore are listed and marked; files git ignores (the surrogate's data, the test set) are not read, and the
  surrogate file has its own SHA-256. `bench/frozen.json` (freeze, fixes, "reporting only" entries) is outside it,
  and so is `analysis/`, where analysis code written after the freeze goes. A later "fix" marks earlier runs
  "before the fix"; a "reporting only" entry (a table fix) does not.
- The stamp also holds a SHA-256 over the 25 SKY130 files ngspice reads (the 5 mini corner files and every file they
  include, followed down; a missing include is an error) and the versions of ngspice, Python, numpy and
  scikit-learn. It is taken at the start of a run, before any simulation.
- Table: verdict counts per method, the stop reason next to every verdict, and a note that the program's final
  test uses the surrogate for every method.
- Offline knowledge shared by every method, shown in the table: the 5 screening conditions were chosen on 3,780
  stored simulations (60 worst-case designs x 45 and 24 near-pass designs x 45; 4.5), inside the 14,860. The 2
  pre-check conditions were chosen on 4,005: the 89 stored designs valid at all 45 conditions, the same 60
  worst-case designs (2,700, inside the 14,860) and 29 of the 30 margin-check designs (1,305 of the 1,350; one had
  bad_op). Rule: the lowest largest power underestimate (0.69%, tied with ff -40C 1.89V + fs 125C 1.89V), then the
  lowest mean (0.046% against 0.050%). Together 5,085 different simulations, all inside the 14,860 + 1,350.
- Fixes, each with a test: the free runner reads the lock once per pass (it read it twice and could crash if it
  was released in between); a lock file is written in full before it appears, and an unreadable one is treated as
  held while it is under 30 s old, so a lock being created is never removed; random search and the hand recipe keep
  a PASS found before a crash or Ctrl-C, as the agent does (7.3). A PASS first found in the closing report was
  tested through finish, summary.json and the table: no crash, nothing changed.

**Known and unchanged:**
- The pre-check tests power only: a design can pass it and then fail another spec in the full check.
- The hand recipe's step-down after a PASS stops (the run ends with an error stop, keeping its PASS) if a step
  makes a transistor too narrow to build.
- In the agent, thinking text counts as a reason: a reply whose only text is thinking is not counted as a reply
  without a reason.

**Freeze record (2026-12-22).** The frozen code is commit `1efd190`; an outside review of it found no problems. The
freeze commit after it changes no code: it adds this record, the entry in `bench/frozen.json` and the rehearsal files,
and gets the local tag `phase5-freeze`. After the benchmark, the analysis checks that every run's stamp matches these
values:

| Stamp field | Frozen value |
|---|---|
| `code_sha256` | `a7c18cd8f1569f541e8bb7eb41c4ebe874433a08a9d3447ca229597c716e8a11` |
| `untracked_code`, `clean_tree` | none, true |
| `surrogate_sha256` | `fc3aca23cf3583c7612e7b855e2d04f20e7645bf34f1a77bdeb5a7e4064c9cd3` |
| `sky130_models_sha256` | `15aa6b4e92e2650bf796857a759849b13995788edf42f24876db26969d049d76` (25 files) |
| `versions` | ngspice-45.2, Python 3.14.4, numpy 2.5.5, scikit-learn 1.10.0 |
| `prompt_sha256`, agent and script | `89d7fb25ac16fb16825ce38dac91b7ed75a1f17da80ebf2b2047a560caea211e` |
| `prompt_sha256`, agent without the surrogate tool | `c812af13e67fab9e12ae81173aa519bace39210bea4f957385328ce5f63345ef` |

- What each prompt hash covers: `ce9fac9f...` is the agent's full text in one file (system prompt and first message for
  the 4 sheets with and without `--continue`, plus the tool list, 38,131 bytes) and `6978e5e4...` the same for the agent
  without the surrogate tool (medium with `--continue` only, 6,608 bytes); `89d7fb25...` and `c812af13...` are what a
  run's stamp holds, the system prompt and tool list of one `--continue` run of each, without the first message, so
  they are the same on every sheet. Compared again on 2026-12-22: the full texts are still byte-identical to `907e3df`
  and `8bf1e16`, and both commits' texts give the same two stamp hashes. The first message is covered by
  `code_sha256`. Random search and the hand recipe have no prompt and no `prompt_sha256`.
- The stamp's `commit` can differ from `1efd190` (the freeze commit and later ones come after it); `code_sha256` is
  what must match.
- ngspice start-up files: there is no `.spiceinit` in the home folder or in the project, so there is no hash to record.
  Each simulation runs in its own temporary folder, where the simulator (inside the code fingerprint) writes a
  `.spiceinit` with one line, `set num_threads=1`. Tested with a fake home folder: ngspice reads the one in the
  running folder and then not the home one. It also reads the system file `/usr/share/ngspice/scripts/spinit`,
  SHA-256 `963181b37ae3ab514fb74672133e63621cfd762171735e459dd4fde7035e6367`. The stamp doesn't hold these files:
  check them again by hand after the benchmark.
- Frozen with the code: sheets and seeds 51-55, the caps, the prompt, the hand recipe (7.6) and the protocol (7.5).
- Checks on 2026-12-22: 277 tests pass (1 expected failure); `list` shows 0 runs done; `run-free --dry-run` shows 44
  commands; one free easy run (random search, seed 72, outside the project folder) ended PASS after 54 simulations
  and its stamp holds the values above.

## Order
1. v2 netlist, lookup tables, v1 regression. **Stop.**
2. Go/no-go probe. **Stop.**
3. Dataset, GP and gates. **Stop.**
4. Agent, guardrail tests, Phase 4 gate. **Stop.**
