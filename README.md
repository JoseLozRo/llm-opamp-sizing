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

The surrogate is trained once offline on these simulations; that one-time cost is
reported next to each method's per-run cost in the Phase 5 benchmark.
