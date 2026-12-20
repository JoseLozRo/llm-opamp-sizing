"""
Surrogate for the v2 knobs (PLAN_PHASE4.md 4.4-4.7): inputs, training rows and GP fitting.

Inputs (16): the 12 knobs (0-1 over the step 3 box: log scale, Rz linear), corner as NMOS and
PMOS speed (-1, 0, 1), temperature and VDD scaled to 0-1. One GP per measurement, same outputs and
kernel as Phase 3. Two steps: hyperparameters are tuned on 2,000 new training rows, then the GP is
conditioned on all rows with them fixed. No jitter is added: the fitted noise term alone must make
the matrix factorizable, otherwise the Cholesky step raises.
"""
import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from sim import gmid
from surrogate import dataset_v2 as dv
from surrogate.surrogate import SPEED, TARGETS, TEMP_RANGE, VDD_RANGE, _limit_threads, fwd, run_parallel

KEYS = list(TARGETS)
N_INPUTS = 16
N_HYPER = 2000
NOISE_FLOOR = {"gbw_MHz": 3e-3, "pm_deg": 3e-3}     # PLAN_PHASE4.md 4.6, chosen after seeing CV
MODEL = os.path.join(dv.DATA_DIR, "model_v2.joblib")
PROBE_SIMS = os.path.join(os.path.dirname(dv.PROBE_DESIGNS), "sims.jsonl")
COLS = gmid.KNOBS_V2 + ("corner", "temp", "vdd", "status", "m5_sat") + tuple(KEYS)


# ----------------------------------------------------------------------------- rows
def encode(d):
    """Dict of arrays (knobs, corner, temp, vdd) -> (n, 16) inputs."""
    cols = [np.log(np.asarray(d[k], float) / lo) / np.log(hi / lo) for k, (lo, hi) in gmid.BOX_V2.items()]
    cols.append(np.asarray(d["Rz"], float) / gmid.RZ_MAX_K_V2)
    sp = np.array([SPEED[str(c)] for c in d["corner"]], float).reshape(-1, 2)
    cols += [sp[:, 0], sp[:, 1],
             (np.asarray(d["temp"], float) - TEMP_RANGE[0]) / (TEMP_RANGE[1] - TEMP_RANGE[0]),
             (np.asarray(d["vdd"], float) - VDD_RANGE[0]) / (VDD_RANGE[1] - VDD_RANGE[0])]
    return np.column_stack(cols)


def train_rows():
    d = dv.load("train")
    return {k: d[k] for k in COLS + ("part",)}


def probe_rows(held_out=False):
    """The probe's simulations without the held-out family, or only that family."""
    key = lambda s: json.dumps(s, sort_keys=True)
    family = {key(p["sizes"]): p["family"] for p in dv.probe_designs()}
    rows = []
    with open(PROBE_SIMS) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if (family[key(r["sizes"])] == dv.HELD_OUT_FAMILY) != held_out:
                continue
            m5 = r["op"]["m5"]
            rows.append({**r["sizes"], **r["cond"], "status": r["status"],
                         "m5_sat": float(abs(m5["vds"]) >= abs(m5["vdsat"])), **{k: r[k] for k in KEYS}})
    return {k: np.array([r[k] for r in rows]) for k in COLS}


# ----------------------------------------------------------------------------- GP
def kernel():
    return (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(N_INPUTS), (1e-2, 1e2), nu=2.5)
            + WhiteKernel(1e-2, (1e-6, 1.0)))


def tune(X, y, threads=None):
    """Fitted kernel (hyperparameters by maximum likelihood, one optimizer start) and seconds."""
    with _limit_threads(threads or os.cpu_count()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = time.time()
        gp = GaussianProcessRegressor(kernel(), alpha=0.0, normalize_y=True, random_state=0).fit(X, y)
        return gp.kernel_, time.time() - t


def condition(k, X, y):
    """GP on these rows with the hyperparameters fixed. Raises LinAlgError if the matrix can't be
    factorized with the fitted noise term alone."""
    return GaussianProcessRegressor(k, alpha=0.0, normalize_y=True, optimizer=None).fit(X, y)


def noise_level(k):
    return float(k.k2.noise_level)


def with_floor(k, floor):
    """The kernel with its noise term raised to floor if it is lower."""
    return k if not floor or noise_level(k) >= floor else k.k1 + WhiteKernel(floor)


def saturation_classifier(X, sat):
    """P(M5 saturated at this condition)."""
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=0, max_iter=300).fit(X, sat.astype(int))


# ----------------------------------------------------------------------------- the model
class SurrogateV2:
    """8 GPs and the saturation classifier. The file holds kernels and points only; the matrices
    are rebuilt here (PLAN_PHASE4.md 4.7). Predictions are raw: no screening margin."""

    def __init__(self, saved):
        self.saved = saved
        own = saved.get("X_for", {})                      # an output refitted later can have its own rows
        self.gps = {k: condition(saved["kernels"][k], own.get(k, saved["X"]), saved["y"][k]) for k in KEYS}
        self.sat = saved["sat"]

    def predict(self, X, chunk=5000):
        """{output: (mean, sd)} in transformed units (log10 for GBW, slew and power)."""
        out = {}
        for k, g in self.gps.items():
            parts = [g.predict(X[s:s + chunk], return_std=True) for s in range(0, len(X), chunk)]
            out[k] = tuple(np.concatenate(p) for p in zip(*parts))
        return out

    def append(self, X, values):
        """Add simulated rows (inputs, and {output: values in sheet units}) to the GPs of those
        outputs: all 8 on the medium sheet, fewer on a sheet that measures less.

        Gives the same model as conditioning on all rows from scratch, about 10 times faster: the
        existing Cholesky factor is extended instead of rebuilt. Hyperparameters stay fixed, and
        the saved file and the saturation classifier are not touched, so load() always starts a run
        from the original model. Only for rows with status ok."""
        X = np.atleast_2d(np.asarray(X, float))
        y = {k: np.atleast_1d(fwd(TARGETS[k], np.asarray(values[k], float))) for k in values}
        if not y or any(len(v) != len(X) for v in y.values()) or not all(np.isfinite(v).all() for v in y.values()):
            raise ValueError("append needs one finite value per row for every output given")
        new = {}
        for k in y:                                       # all of them first, so a failure changes nothing
            g = self.gps[k]
            n, m = len(g.X_train_), len(X)
            B = solve_triangular(g.L_, g.kernel_(g.X_train_, X), lower=True, check_finite=False)
            L = np.zeros((n + m, n + m))
            L[:n, :n], L[n:, :n] = g.L_, B.T
            L[n:, n:] = np.linalg.cholesky(g.kernel_(X) - B.T @ B)
            raw = np.r_[g.y_train_ * g._y_train_std + g._y_train_mean, y[k]]
            mean, std = raw.mean(), raw.std()             # the y scaling a rebuild would use
            ys = (raw - mean) / std
            new[k] = L, np.vstack([g.X_train_, X]), ys, mean, std, cho_solve((L, True), ys, check_finite=False)
        for k in y:
            g = self.gps[k]
            g.L_, g.X_train_, g.y_train_, g._y_train_mean, g._y_train_std, g.alpha_ = new[k]

    def saturated(self, X):
        return self.sat.predict(X)

    @classmethod
    def load(cls, path=MODEL):
        return cls(joblib.load(path))


def fit(d, n_hyper=N_HYPER, seed=4201):
    """Saved form of the model for these rows: tune on n_hyper of them, raise the noise floors."""
    ok = d["status"] == "ok"
    X = encode(d)
    sub = [i for i in np.random.default_rng(seed).permutation(len(X)) if ok[i]][:n_hyper]
    res = run_parallel(tune, [(X[sub], fwd(TARGETS[k], d[k][sub])) for k in KEYS], n_jobs=4)
    tuned = {k: r[0] for k, r in zip(KEYS, res)}
    known = np.isfinite(d["m5_sat"])
    return {"kernels": {k: with_floor(tuned[k], NOISE_FLOOR.get(k)) for k in KEYS},
            "tuned_noise": {k: noise_level(tuned[k]) for k in KEYS},
            "X": X[ok], "y": {k: fwd(TARGETS[k], d[k][ok]) for k in KEYS},
            "sat": saturation_classifier(X[known], d["m5_sat"][known])}


def main():
    """The final fit: new training rows only, probe rows dropped."""
    if os.path.exists(MODEL):
        sys.exit(f"{MODEL} exists; the final fit is done once")
    t = time.time()
    saved = fit(train_rows())
    joblib.dump(saved, MODEL)
    print(f"tuned and saved in {time.time() - t:.0f} s: {len(saved['X'])} points, {os.path.getsize(MODEL) / 1e6:.2f} MB")
    t = time.time()
    m = SurrogateV2.load()
    print(f"matrices rebuilt in {time.time() - t:.0f} s, jitter 0")
    for k in KEYS:
        print(f"  {k:14s} noise tuned {saved['tuned_noise'][k]:.1e}, used {noise_level(m.gps[k].kernel_):.1e}")
    os.system("free -h | sed -n 1,2p")


if __name__ == "__main__":
    main()
