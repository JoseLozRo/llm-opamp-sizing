"""
Surrogate-model sizing of a two-stage Miller op-amp in SKY130, simulated with ngspice.

Flow:
  1. Latin hypercube sample the design space
  2. Simulate each point in ngspice (ngspice_sim.py; set your sky130 path there)
  3. Fit one Gaussian process per spec (gain, GBW, PM, power)
  4. Check accuracy on held-out points (MAE)
  5. Search thousands of candidates through the surrogate for the best feasible design
  6. Verify the top candidates with the real simulator, add them to the data, retrain, repeat

Run:  python surrogate_sizing.py
"""
import warnings
warnings.filterwarnings("ignore")  # GP optimizer convergence chatter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

rng = np.random.default_rng(0)

# ---------------------------------------------------------------- design space
# name, low, high, log-scale?
VARS = [("Win_um", 1.0, 20.0, True),     # input pair width (um)
        ("L_um", 0.15, 2.0, True),       # channel length, all devices (um)
        ("Itail_uA", 5.0, 50.0, True),   # first-stage tail current (uA)
        ("W6_um", 2.0, 60.0, True),      # 2nd-stage PMOS width (um)
        ("Cc_pF", 0.3, 3.0, True)]       # Miller cap (pF)
NAMES = [v[0] for v in VARS]
LO = np.array([v[1] for v in VARS]); HI = np.array([v[2] for v in VARS])
LOG = np.array([v[3] for v in VARS])

# specs: gain > 65 dB, PM > 60 deg, power < 250 uW; maximize GBW
SPEC = dict(gain_min=65.0, pm_min=60.0, power_max=250.0)
OUTS = ["gain_dB", "log10_GBW", "PM_deg", "power_uW"]


def to_unit(x):
    """Design values -> [0,1] coordinates (log vars in log space). GP works here."""
    x = np.where(LOG, np.log(x), x)
    lo = np.where(LOG, np.log(LO), LO); hi = np.where(LOG, np.log(HI), HI)
    return (x - lo) / (hi - lo)


def from_unit(u):
    lo = np.where(LOG, np.log(LO), LO); hi = np.where(LOG, np.log(HI), HI)
    x = lo + u * (hi - lo)
    return np.where(LOG, np.exp(x), x)


# ---------------------------------------------------------------- the simulator (ngspice + SKY130)
from ngspice_sim import simulate


# ---------------------------------------------------------------- surrogate
def fit(U, Y):
    models = []
    for j in range(Y.shape[1]):
        k = ConstantKernel(1.0) * Matern(length_scale=[0.5] * U.shape[1], nu=2.5) + WhiteKernel(1e-3)
        gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0)
        models.append(gp.fit(U, Y[:, j]))
    return models


def predict(models, U):
    mu, sd = zip(*[m.predict(U, return_std=True) for m in models])
    return np.column_stack(mu), np.column_stack(sd)


def feasible(Y, margin=None):
    m = np.zeros(3) if margin is None else margin
    return (Y[:, 0] > SPEC["gain_min"] + m[0]) & (Y[:, 2] > SPEC["pm_min"] + m[1]) & \
           (Y[:, 3] < SPEC["power_max"] - m[2])


# ---------------------------------------------------------------- main loop
N0, ROUNDS, PER_ROUND, NCAND, NTEST = 60, 5, 5, 20000, 100
U = qmc.LatinHypercube(d=5, seed=1).random(N0)
X = from_unit(U); Y = simulate(X)
good = ~np.isnan(Y).any(1); U, Y = U[good], Y[good]

# held-out test set, used only to report surrogate accuracy
Ut = qmc.LatinHypercube(d=5, seed=2).random(NTEST); Yt = simulate(from_unit(Ut))
good = ~np.isnan(Yt).any(1); Ut, Yt = Ut[good], Yt[good]

best_hist = []
for r in range(ROUNDS + 1):
    models = fit(U, Y)
    if r == 0:
        mu_t, _ = predict(models, Ut)
        mae0 = np.abs(mu_t - Yt).mean(axis=0)
    ok = feasible(Y)
    best_hist.append(10 ** Y[ok, 1].max() / 1e6 if ok.any() else np.nan)
    print(f"round {r}: {len(Y)} sims, best verified feasible GBW = {best_hist[-1]:.2f} MHz")
    if r == ROUNDS:
        break
    # search the surrogate: pessimistic on constraints (mean - 1 sd), optimistic on GBW (UCB)
    Uc = rng.random((NCAND, 5))
    mu, sd = predict(models, Uc)
    safe = feasible(mu - sd * np.array([1, 0, 1, -1]))
    score = np.where(safe, mu[:, 1] + 1.0 * sd[:, 1], -np.inf)
    pick = Uc[np.argsort(score)[-PER_ROUND:]]
    Yp = simulate(from_unit(pick)); ok_p = ~np.isnan(Yp).any(1)
    U = np.vstack([U, pick[ok_p]]); Y = np.vstack([Y, Yp[ok_p]])

mu_t, _ = predict(models, Ut)
mae = np.abs(mu_t - Yt).mean(axis=0)

# baseline: plain random search with the same number of simulations
Ub = rng.random((len(Y), 5)); Yb = simulate(from_unit(Ub)); okb = feasible(Yb) & ~np.isnan(Yb).any(1)
bf = 10 ** Yb[okb, 1].max() / 1e6 if okb.any() else float("nan")

i = np.where(feasible(Y))[0][np.argmax(Y[feasible(Y), 1])]
xb = from_unit(U[i:i + 1])[0]
print("\nSurrogate accuracy on held-out points (MAE)")
for n, a0, a in zip(OUTS, mae0, mae):
    print(f"  {n:10s} initial {a0:.3f}  final {a:.3f}")
print("\nBest design (verified):")
for n, v in zip(NAMES, xb):
    print(f"  {n:9s} = {v:.3g}")
print(f"  gain {Y[i,0]:.1f} dB, GBW {10**Y[i,1]/1e6:.2f} MHz, PM {Y[i,2]:.1f} deg, power {Y[i,3]:.0f} uW")
print(f"\nSims used: {len(Y)}   random search with the same budget: best {bf:.2f} MHz ({okb.sum()} feasible)")

# ---------------------------------------------------------------- plots
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for j, (n, c) in enumerate([("gain_dB", "C0"), ("PM_deg", "C1")]):
    jj = [0, 2][j]
    ax[j].scatter(Yt[:, jj], mu_t[:, jj], s=8, c=c)
    lim = [Yt[:, jj].min(), Yt[:, jj].max()]
    ax[j].plot(lim, lim, "k--", lw=1)
    ax[j].set(xlabel=f"simulated {n}", ylabel=f"surrogate {n}", title=f"Held-out parity: {n}")
ax[2].plot(range(len(best_hist)), best_hist, "o-", label="surrogate loop")
ax[2].axhline(bf, color="gray", ls="--", label="random search, same # sims")
ax[2].set(xlabel="round", ylabel="best feasible GBW (MHz)", title="Optimization progress")
ax[2].legend()
plt.tight_layout(); plt.savefig("surrogate_results_sky130.png", dpi=110)
np.savetxt("dataset_sky130.csv", np.column_stack([from_unit(U), Y]), delimiter=",",
           header=",".join(NAMES + OUTS), comments="")
