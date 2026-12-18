# Setup notes for Claude Code (read with PLAN.md)

Machine: Windows desktop, WSL Ubuntu. ngspice, git, numpy, scipy, scikit-learn and matplotlib are already installed.

## Files in this folder
- `PLAN.md`: the full plan with phases and check gates. Work one phase at a time; a phase is done only when its check passes.
- `ngspice_sim.py`: SKY130 two-stage op-amp testbench. `simulate(X)` takes rows of [W_in um, L um, Itail uA, W6 um, Cc pF] and returns [gain_dB, log10_GBW, PM_deg, power_uW].
- `surrogate_sizing_ngspice.py`: Gaussian-process surrogate loop that uses `simulate()`.
- `mini_tt.spice`: minimal SKY130 tt library (nfet_01v8 + pfet_01v8 only). It goes in `pdk/fd_pr/models/` after the models are downloaded.

## Getting the SKY130 models (Phase 0, step 1)
```bash
mkdir -p pdk && cd pdk
git clone --depth 1 --filter=blob:none --sparse https://github.com/google/skywater-pdk-libs-sky130_fd_pr fd_pr
cd fd_pr
git sparse-checkout set models cells/nfet_01v8 cells/pfet_01v8
cp ../../mini_tt.spice models/
cd ../..
```
`ngspice_sim.py` loads `pdk/fd_pr/models/mini_tt.spice` by default. Override with the env var `SKY130_MODEL_LINE` if needed.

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
