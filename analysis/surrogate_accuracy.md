# How good were the surrogate's predictions for its own suggestions in Phase 5?

**Exploratory. This analysis was not planned before the runs.** It reads the stored logs only: no new simulations, and the sealed test set was not opened. Made by `python -m analysis.surrogate_accuracy`; one row per design and spec in `surrogate_accuracy.csv`.

## What the logs contain

- Every suggestion is logged with its knobs, its round, and for each spec the predicted worst case and the condition where it occurs. Every ngspice reply has the design's worst case per spec, its condition, and how many conditions were known.
- Not logged: the value at every condition. Most designs ran at the 5 screening conditions only, while the prediction is the worst over all 45. A pair is used only if ngspice ran the condition of the predicted worst case; then both worst cases cover the same conditions. This leaves few pairs for swing, whose predicted worst case is usually at a condition that was not simulated.

## Matched designs

**1605** of 1966 suggestions were simulated exactly as suggested, 370 of them at all the sheet's conditions. Designs the agent changed first are not counted; 3 of those only had a knob rounded.

| Method | Sheet | Suggested | Designs simulated | Exactly as suggested |
|---|---|---|---|---|
| agent | easy | 93 | 77 | 32 |
| agent | medium | 64 | 69 | 21 |
| agent | impossible_gbw | 174 | 104 | 31 |
| agent | impossible_conflict | 155 | 109 | 51 |
| surrogate script (scripted, no LLM) | easy | 280 | 270 | 270 |
| surrogate script (scripted, no LLM) | medium | 400 | 400 | 400 |
| surrogate script (scripted, no LLM) | impossible_gbw | 400 | 400 | 400 |
| surrogate script (scripted, no LLM) | impossible_conflict | 400 | 400 | 400 |

## Error per spec, against the model's normal data

Error = predicted - ngspice, in the model's units (0.01 in log10 is about 2.3%). Bias above 0 = predicted too good, except for power, where it is the other way round. Ranges are 95%, resampling whole runs.

- Cross-validation: 6,491 training rows, each predicted by a model that did not see it, one condition per row.
- Margin check: worst case over 45 conditions of 29 fresh designs that the model did not choose. The kind of number is the same as in the runs, but there are few designs.

| Spec | Unit | Pairs | Average error | Bias | CV average error | CV bias | Margin check average error | Margin check bias |
|---|---|---|---|---|---|---|---|---|
| gain_dB | dB | 1033 of 1174 | 0.37 (0.32 to 0.43) | +0.09 (+0.04 to +0.15) | 0.77 | -0.00 | 1.43 | +1.03 |
| gbw_MHz | log10 MHz | 669 of 1154 | 0.0118 (0.0090 to 0.0151) | +0.0039 (+0.0014 to +0.0067) | 0.0259 | +0.0001 | 0.0315 | -0.0134 |
| pm_deg | deg | 470 of 1154 | 1.93 (1.53 to 2.24) | -0.10 (-0.45 to +0.22) | 3.32 | +0.05 | 3.16 | +0.15 |
| power_uW | log10 uW | 635 of 1605 | 0.0016 (0.0010 to 0.0023) | +0.0002 (-0.0002 to +0.0006) | 0.0032 | +0.0000 | 0.0043 | +0.0008 |
| slew_V_per_us | log10 V/us | 777 of 872 | 0.0090 (0.0076 to 0.0110) | +0.0033 (+0.0018 to +0.0052) | 0.0201 | -0.0002 | 0.0355 | +0.0191 |
| swing_V | V | 61 of 421 | 0.0026 (0.0020 to 0.0036) | -0.0008 (-0.0020 to +0.0003) | 0.0082 | +0.0001 | 0.0145 | +0.0063 |
| cmrr_dB | dB | 346 of 421 | 1.19 (1.02 to 1.48) | +0.77 (+0.48 to +1.09) | 4.15 | +0.04 | 3.87 | +3.26 |
| psrr_dB | dB | 349 of 421 | 4.09 (3.70 to 4.49) | +2.71 (+2.16 to +3.29) | 3.66 | +0.02 | 5.28 | +5.08 |

From round 2 on, the model had also learned the run's own ngspice results, so this is not a test of the saved model alone. Round 1 in the table further down is.

## Predicted pass, ngspice fail

The surrogate predicted that 623 matched designs meet every limit of their sheet (easy and medium only; it never predicted a pass on the impossible sheets). **ngspice said fail for at least 132 of 623 (21%), and at most 352 of 623 (57%).** 271 passed at all conditions, and 220 are not settled: no failure at the conditions simulated, but they never ran at all 45. The upper bound is the case where all 220 would fail. Of those simulated at all conditions, 71 of 342 (21%) failed.
With the extra screening margins on PM, CMRR and PSRR that the program itself used: 130 of 612 (21%).

Specs that failed in those designs (a design can fail more than one): gbw_MHz 82, slew_V_per_us 38, pm_deg 13, gain_dB 8, cmrr_dB 2, swing_V 1.

Per spec, same conditions only. Cross-validation is judged against the medium limits:

| Spec | Suggested designs: predicted pass, failed | Cross-validation: predicted pass, failed |
|---|---|---|
| gain_dB | 10 of 968 (1%) | 104 of 3762 (3%) |
| gbw_MHz | 84 of 557 (15%) | 55 of 2581 (2%) |
| pm_deg | 11 of 447 (2%) | 116 of 3565 (3%) |
| power_uW | 0 of 444 (0%) | 6 of 5617 (0%) |
| slew_V_per_us | 38 of 384 (10%) | 51 of 2262 (2%) |
| swing_V | 1 of 61 (2%) | 64 of 4232 (2%) |
| cmrr_dB | 16 of 346 (5%) | 546 of 3128 (17%) |
| psrr_dB | 0 of 349 (0%) | 209 of 5013 (4%) |
| all 8 together | - | 19 of 104 (18%), at one condition |

## Does it get worse in later rounds?

Average error by round (pairs in brackets), and the change per round inside a run with its 95% range:

| Spec | Round 1 | Round 2-4 | Round 5-7 | Round 8-10 | Change per round |
|---|---|---|---|---|---|
| gain_dB | 0.53 (109) | 0.48 (397) | 0.29 (317) | 0.19 (210) | -0.044 (-0.061 to -0.029) |
| gbw_MHz | 0.0362 (77) | 0.0134 (249) | 0.0053 (221) | 0.0047 (122) | -0.00268 (-0.00430 to -0.00156) |
| pm_deg | 4.64 (58) | 2.25 (206) | 0.88 (158) | 0.70 (48) | -0.488 (-0.649 to -0.296) |
| power_uW | 0.0021 (99) | 0.0022 (282) | 0.0008 (185) | 0.0004 (69) | -0.00021 (-0.00032 to -0.00012) |
| slew_V_per_us | 0.0176 (66) | 0.0145 (245) | 0.0061 (232) | 0.0037 (234) | -0.00167 (-0.00205 to -0.00131) |
| swing_V | 0.0010 (1) | 0.0034 (26) | 0.0023 (23) | 0.0015 (11) | -0.00018 (-0.00048 to +0.00020) |
| cmrr_dB | 3.10 (43) | 1.15 (115) | 0.85 (91) | 0.72 (97) | -0.190 (-0.248 to -0.126) |
| psrr_dB | 3.85 (42) | 3.79 (122) | 4.16 (85) | 4.49 (100) | +0.061 (-0.294 to +0.289) |

False passes by round. Tightest margin = the smallest predicted margin of a design, in % of the limit; miss = how far past the limit the worst spec was in ngspice (medians):

| Sheet and round | Predicted pass | ngspice fail | Not settled | Tightest predicted margin | Miss when it failed |
|---|---|---|---|---|---|
| easy, round 1 | 45 | 0 of 45 (0%) | 0 | 24.6% | - |
| easy, round 2-4 | 144 | 41 of 144 (28%) | 0 | 4.4% | 2.4% |
| easy, round 5-7 | 100 | 25 of 100 (25%) | 0 | 1.1% | 0.7% |
| medium, round 1 | 7 | 2 of 7 (29%) | 4 | 1.7% | 14.9% |
| medium, round 2-4 | 122 | 22 of 122 (18%) | 78 | 1.4% | 1.5% |
| medium, round 5-7 | 106 | 23 of 106 (22%) | 65 | 1.2% | 0.4% |
| medium, round 8-10 | 99 | 19 of 99 (19%) | 73 | 1.2% | 0.8% |

Change of the false pass share per round inside a run: +1.3 points (95% range -1.4 to +3.9), so no clear trend over all rounds.

## Limits of this analysis

- Exploratory: many numbers were looked at, and none was a planned test.
- The matched designs are not a random sample. The surrogate chose them, the agent chose which to simulate, and the script supplies 1470 of the 1605.
- Which designs give a pair depends on where the predicted worst case is, and on the medium sheet only designs that passed the screen ran at all 45 conditions.
- Cross-validation scores one condition per row over the whole design space; the runs score worst cases of designs picked by the model. The two are not the same test.
- Later rounds hold different designs and sheets: easy ends at round 7, and no agent run went past round 5.

## Checks

- The 818 logged round 1 predictions (value and condition) were computed again from the saved model, and all agree within 0.1%. The script stops if one does not.
- A separate throwaway script, with its own matching code, gave the same number of matched designs, the same pairs, average errors and biases per spec, and the same pass, fail and unsettled counts.
- The cross-validation was computed again with the stored kernels and folds. GBW and slew match the stored reports; gain and PM differ by less than 0.005, because 8 of the 6,499 rows became invalid when slew was redefined on 2026-12-19.
- The margin check biases for PM, CMRR and PSRR match results/phase4/margin_check.txt.
- No simulation was run. test.csv was not opened, and the script stops if anything in it tries. The published Phase 4 gates report, which has test set scores, was displayed while this was written; none of its numbers is used here.
