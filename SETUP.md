# Setup notes for Claude Code (read with PLAN.md)

Machine: Windows desktop, WSL Ubuntu. ngspice, git, numpy, scipy, scikit-learn and matplotlib are already installed.

## Files in this folder
- `PLAN.md`: the full plan with phases and check gates. Work one phase at a time; a phase is done only when its check passes.
- `sim/ngspice_sim.py`: full SKY130 two-stage op-amp testbench (Phase 1). `simulate(sizes, conditions)` returns one result dict per design and PVT condition: gain, GBW, PM, power, CMRR, DC PSRR (at 1 Hz), slew, swing, input noise at 1 kHz and 1 MHz, the operating point of every transistor, plus `status` (`ok` / `bad_op` / `fail`), `reason` and `warnings`. Knobs: W_in um, L um, Itail uA, W6 um, Cc pF, Rz kOhm (0 = off). `pvt_grid()` gives the 45 corner/temp/VDD conditions.
- `ngspice_sim.py` (top level): the old interface, kept for the surrogate script. `simulate(X)` takes rows of [W_in, L, Itail, W6, Cc] at tt/27C/1.8V and returns [gain_dB, log10_GBW, PM_deg, power_uW].
- `surrogate_sizing_ngspice.py`: Gaussian-process surrogate loop that uses `simulate()`.
- `sim/mini_tt.spice`: minimal SKY130 tt library (nfet_01v8 + pfet_01v8 only). The simulator writes `mini_tt/ff/ss/fs/sf.spice` from it into `pdk/fd_pr/models/` by itself; they load the same files as the official `models/corners/<corner>.spice`.
- `tests/test_sim.py`: Phase 0 and Phase 1 checks.

## Getting the SKY130 models (Phase 0, step 1)
```bash
mkdir -p pdk && cd pdk
git clone --depth 1 --filter=blob:none --sparse https://github.com/google/skywater-pdk-libs-sky130_fd_pr fd_pr
cd fd_pr
git sparse-checkout set models cells/nfet_01v8 cells/pfet_01v8
cd ../..
```
The corner files are generated on the first simulation. To use models somewhere else, set `SKY130_MODEL_DIR` to that `models/` folder.

Note on speed: the system ngspice startup file (`/usr/share/ngspice/scripts/spinit`) sets `num_threads=8`. With many runs in parallel those threads stall each other, so the simulator writes a `.spiceinit` with `set num_threads=1` into each run's temp folder and runs one process per core instead. A full 45-condition PVT sweep of one design takes about 16 s on 16 cores.

## Phase 0 check
```bash
python3 -c "from ngspice_sim import simulate; print(simulate([[3.27, 0.429, 17.3, 55.4, 0.633]]))"
```
Expected (from the cloud run): gain about 67.4 dB, log10_GBW about 7.447 (28.0 MHz), PM about 61.4 deg, power about 231 uW.
Pass if within 0.5 dB, 3% on GBW, 2 deg and 3% on power.

## Rules for working with Jose
- He is learning: explain what you changed and why after each step, in plain words.
- Do one phase at a time and stop for his OK before starting the next.
- Never commit API keys or `.env`.

## Phase 1 checks
```bash
python3 -m unittest -v tests.test_sim      # about 40 s
```

## Phase 2 checks (spec checker)
```bash
python3 -m unittest -v tests.test_check_spec   # about 15 s (one real 45-condition sweep)
```
Spec sheets live in `spec/specs_easy.yaml` and `spec/specs_medium.yaml`; `spec/check_spec.py` judges results against them (PASS / FAIL / INCOMPLETE).
