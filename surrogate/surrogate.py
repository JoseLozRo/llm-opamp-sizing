"""
Gaussian-process surrogate for the SKY130 two-stage op-amp (Phase 3).

Inputs (10 numbers, see encode): the 5 sizes log-scaled to 0-1 over the dataset box,
Rz / 5 kOhm, the corner as NMOS and PMOS speed (-1, 0, +1), temperature and VDD scaled
to 0-1. One model covers all 45 PVT conditions.

Outputs: one GP per measurement, trained on valid ('ok') results only, in the space
where it behaves smoothly (dB or degrees as-is, GBW / power / slew / gm6 as log10; see
TARGETS). Kernel: constant * Matern(nu=5/2, one length scale per input) + white noise;
hyperparameters by maximizing the log marginal likelihood (L-BFGS, optional restarts).
A gradient-boosted classifier predicts whether a design is valid at a condition.

PM has two methods:
  "A"  plain GP on PM.
  "B"  physics + correction. GBW and gm6 come from their own GPs, then
           PM_phys = 90 - atan(GBW / f_p2) - atan(2 pi GBW Cc (1/gm6 - Rz)),
           f_p2 = gm6 / (2 pi C_L)
       and a GP learns the remainder PM - PM_phys. The zero term is written with
       (1/gm6 - Rz) on top, not as GBW / f_z, so Rz = 1/gm6 (zero at infinity) gives 0
       instead of a division by zero; Rz > 1/gm6 (left-half-plane zero) adds phase.
"""
import os
import time
import warnings

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from sim import ngspice_sim as ns
from spec.check_spec import cond_str, load_spec
from surrogate.dataset import BOX, RZ_MAX_K

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

SPEED = {"tt": (0, 0), "ff": (1, 1), "ss": (-1, -1), "fs": (1, -1), "sf": (-1, 1)}
FEATURES = ("W_in", "L", "Itail", "W6", "Cc", "Rz", "n_speed", "p_speed", "temp", "vdd")
TEMP_RANGE, VDD_RANGE = (-40.0, 125.0), (1.71, 1.89)

# measurement -> how the GP sees it ("lin" as-is, "log" = log10)
TARGETS = {"gain_dB": "lin", "gbw_MHz": "log", "pm_deg": "lin", "power_uW": "log",
           "slew_V_per_us": "log", "swing_V": "lin", "cmrr_dB": "lin", "psrr_dB": "lin"}
AUX = {"m6_gm": "log"}            # only used by PM method B
UNITS = {"gain_dB": "dB", "gbw_MHz": "log10 MHz", "pm_deg": "deg", "power_uW": "log10 uW",
         "slew_V_per_us": "log10 V/us", "swing_V": "V", "cmrr_dB": "dB", "psrr_dB": "dB",
         "m6_gm": "log10 S"}


def fwd(kind, v):
    v = np.asarray(v, dtype=float)
    return np.log10(v) if kind == "log" else v


def inv(kind, v):
    v = np.asarray(v, dtype=float)
    return 10 ** v if kind == "log" else v


# ----------------------------------------------------------------------------- inputs
def encode(rows):
    """Dict of arrays (knobs, corner, temp, vdd) -> (n, 10) array of model inputs."""
    cols = []
    for k, (lo, hi) in BOX.items():
        cols.append((np.log(np.asarray(rows[k], float)) - np.log(lo)) / (np.log(hi) - np.log(lo)))
    cols.append(np.asarray(rows["Rz"], float) / RZ_MAX_K)
    sp = np.array([SPEED[str(c)] for c in rows["corner"]], dtype=float).reshape(-1, 2)
    cols += [sp[:, 0], sp[:, 1]]
    cols.append((np.asarray(rows["temp"], float) - TEMP_RANGE[0]) / (TEMP_RANGE[1] - TEMP_RANGE[0]))
    cols.append((np.asarray(rows["vdd"], float) - VDD_RANGE[0]) / (VDD_RANGE[1] - VDD_RANGE[0]))
    return np.column_stack(cols)


def design_condition_rows(designs, conditions):
    """Every design x every condition, design-major, as a dict of arrays for encode()."""
    designs = [ns.as_sizes(d) for d in designs]
    rows = {k: [] for k in ns.KNOBS + ("corner", "temp", "vdd")}
    for d in designs:
        for c in conditions:
            for k in ns.KNOBS:
                rows[k].append(d[k])
            rows["corner"].append(c["corner"]); rows["temp"].append(c["temp"]); rows["vdd"].append(c["vdd"])
    return {k: np.array(v) for k, v in rows.items()}


def pm_phys(gbw_MHz, gm6, Cc_pF, Rz_k):
    """Two-pole + zero phase margin estimate (degrees). Safe for any Rz, including 1/gm6."""
    gbw = np.asarray(gbw_MHz, float) * 1e6
    gm6 = np.asarray(gm6, float)
    cl = ns.LOAD_PF * 1e-12
    pole2 = np.degrees(np.arctan(2 * np.pi * gbw * cl / gm6))                   # GBW / f_p2
    zero = np.degrees(np.arctan(2 * np.pi * gbw * np.asarray(Cc_pF, float) * 1e-12
                                * (1 / gm6 - np.asarray(Rz_k, float) * 1e3)))    # RHP > 0, LHP < 0
    return 90.0 - pole2 - zero


# ----------------------------------------------------------------------------- GP fitting
def make_gp(restarts=0, seed=0):
    k = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.ones(len(FEATURES)), (1e-2, 1e2), nu=2.5)
         + WhiteKernel(1e-2, (1e-6, 1.0)))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=restarts,
                                    random_state=seed)


def _limit_threads(threads):
    """Cap the BLAS/OpenMP threads of this process (like the one-thread ngspice fix):
    several fits run side by side, each on its own share of the cores."""
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=threads)


def fit_gp(X, y, restarts=0, seed=0, threads=None):
    with _limit_threads(threads or os.cpu_count()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # optimizer bound / convergence chatter
            t = time.time()
            gp = make_gp(restarts, seed).fit(X, y)
            gp.fit_time_s_ = time.time() - t
    return gp


def predict_gp(gp, X, batch=5000, threads=None):
    """Mean and std in batches, so memory stays ~2 GB even for 45 conditions x many designs."""
    mus, sds = [], []
    with _limit_threads(threads or os.cpu_count()):
        for s in range(0, len(X), batch):
            m, sd = gp.predict(X[s:s + batch], return_std=True)
            mus.append(m); sds.append(sd)
    return (np.concatenate(mus), np.concatenate(sds)) if mus else (np.zeros(0), np.zeros(0))


def run_parallel(func, jobs, n_jobs=3):
    """Run func(*job, threads=share) for each job in n_jobs worker processes, each limited
    to cpu_count // n_jobs BLAS/OpenMP threads (env vars for new processes + threadpoolctl)."""
    threads = max(1, (os.cpu_count() or 2) // n_jobs)
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: str(threads) for k in keys})
    try:
        return Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(func)(*job, threads=threads) for job in jobs)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ----------------------------------------------------------------------------- the model
class Surrogate:
    """One GP per measurement plus a validity classifier. See module docstring."""

    def __init__(self, pm_method="A"):
        if pm_method not in ("A", "B"):
            raise ValueError("pm_method is 'A' (plain GP) or 'B' (physics + correction)")
        self.pm_method = pm_method
        self.gps, self.clf, self.info = {}, None, {}

    # ---- training
    def fit(self, data, restarts=3, n_jobs=3, seed=0):
        """data: dict of arrays as returned by surrogate.dataset.load('train')."""
        t0 = time.time()
        X = encode(data)
        ok = data["status"] == "ok"
        jobs, names = [], []
        for key, kind in {**TARGETS, **(AUX if self.pm_method == "B" else {})}.items():
            if key == "pm_deg" and self.pm_method == "B":
                continue
            y = fwd(kind, data[key])
            m = ok & np.isfinite(y)
            jobs.append((X[m], y[m], restarts, seed)); names.append(key)
        if self.pm_method == "B":     # remainder after the physics formula (simulated GBW, gm6)
            r = data["pm_deg"] - pm_phys(data["gbw_MHz"], data["m6_gm"], data["Cc"], data["Rz"])
            m = ok & np.isfinite(r)
            jobs.append((X[m], r[m], restarts, seed)); names.append("pm_resid")
        gps = run_parallel(fit_gp, jobs, n_jobs)
        self.gps = dict(zip(names, gps))
        self.clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed,
                                                  max_iter=300).fit(X, ok.astype(int))
        self.info = {"n_rows": int(len(X)), "n_ok": int(ok.sum()), "restarts": restarts,
                     "pm_method": self.pm_method, "fit_time_s": time.time() - t0,
                     "kernels": {k: str(g.kernel_) for k, g in self.gps.items()}}
        return self

    def update(self, data):
        """Re-condition every GP on (bigger) data with its hyperparameters FIXED, and refit
        the classifier. Used inside an optimizer run after each batch of real simulations:
        about 0.3 s per GP instead of minutes for a full hyperparameter search."""
        X = encode(data)
        ok = data["status"] == "ok"
        ys = {k: fwd(kind, data[k]) for k, kind in {**TARGETS, **AUX}.items() if k in data}
        if "pm_resid" in self.gps:
            ys["pm_resid"] = data["pm_deg"] - pm_phys(data["gbw_MHz"], data["m6_gm"], data["Cc"], data["Rz"])
        for key, gp in list(self.gps.items()):
            y = ys[key]
            m = ok & np.isfinite(y)
            self.gps[key] = GaussianProcessRegressor(gp.kernel_, normalize_y=True,
                                                     optimizer=None).fit(X[m], y[m])
        self.clf = HistGradientBoostingClassifier(class_weight="balanced", random_state=0,
                                                  max_iter=300).fit(X, ok.astype(int))
        self.info["n_rows_updated"] = int(len(X))
        return self

    # ---- prediction
    def predict(self, X, keys=None):
        """{measurement: (mean, std)} in the GP's space (see TARGETS: log10 for 'log').
        keys: only these measurements (default all), to save time when screening."""
        keys = list(TARGETS) if keys is None else list(keys)
        need = set(keys) | ({"gbw_MHz"} if self.pm_method == "B" and "pm_deg" in keys else set())
        out = {}
        for key in TARGETS:
            if key not in need or (key == "pm_deg" and self.pm_method == "B"):
                continue
            out[key] = predict_gp(self.gps[key], X)
        if self.pm_method == "B" and "pm_deg" in keys:
            gm6_t, _ = predict_gp(self.gps["m6_gm"], X)
            rows_cc = _decode_cc_rz(X)
            phys = pm_phys(10 ** out["gbw_MHz"][0], 10 ** gm6_t, *rows_cc)
            r_mu, r_sd = predict_gp(self.gps["pm_resid"], X)
            # std of the correction GP only; uncertainty of the GBW and gm6 predictions
            # is not propagated (the calibration report shows whether that matters)
            out["pm_deg"] = (phys + r_mu, r_sd)
        return out

    def p_valid(self, X):
        """Probability that the design is valid (status ok) at each row's condition."""
        return self.clf.predict_proba(X)[:, 1]

    def predict_worst_case(self, designs, spec, k=0.0):
        """Worst case over the sheet's conditions, per design, following each spec's direction.

        '>' specs: the lowest value over conditions; '<' specs: the highest. With k > 0 the
        value is made pessimistic by k standard deviations in the spec's bad direction
        (mean - k*sd for '>', mean + k*sd for '<'), in the GP's space.
        Returns one dict per design: {"specs": {key: {value, margin, at}}, "p_valid_min",
        "p_valid_at", "objective"}.
        """
        sp = load_spec(spec)
        conds = sp["conditions"]
        designs = ns.as_design_list(designs)
        X = encode(design_condition_rows(designs, conds))
        keys = [l["key"] for l in sp["limits"]] + ([sp["goal"]["key"]] if sp["goal"] else [])
        pred = self.predict(X, keys=keys)
        nd, nc = len(designs), len(conds)
        pv = self.p_valid(X).reshape(nd, nc)
        out = [{"specs": {}, "p_valid_min": float(pv[i].min()),
                "p_valid_at": conds[int(pv[i].argmin())]} for i in range(nd)]
        for lim in sp["limits"]:
            key = lim["key"]
            if key not in TARGETS:
                raise ValueError(f"the surrogate does not model {key!r}")
            mu, sd = (a.reshape(nd, nc) for a in pred[key])
            upper = lim["op"].startswith("<")
            val_t = mu + k * sd if upper else mu - k * sd
            idx = val_t.argmax(1) if upper else val_t.argmin(1)
            for i in range(nd):
                v = float(inv(TARGETS[key], val_t[i, idx[i]]))
                margin = lim["limit"] - v if upper else v - lim["limit"]
                out[i]["specs"][key] = {"value": v, "margin": margin, "at": conds[idx[i]]}
        if sp["goal"]:
            key, mx = sp["goal"]["key"], sp["goal"]["direction"] == "minimize"
            mu, sd = (a.reshape(nd, nc) for a in pred[key])
            val_t = mu + k * sd if mx else mu - k * sd           # worst case for the goal
            idx = val_t.argmax(1) if mx else val_t.argmin(1)
            for i in range(nd):
                out[i]["objective"] = {"value": float(inv(TARGETS[key], val_t[i, idx[i]])),
                                       "at": conds[idx[i]]}
        return out

    # ---- storage
    def save(self, path=None):
        path = path or os.path.join(MODEL_DIR, f"surrogate_{self.pm_method}.joblib")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path):
        return joblib.load(path)


def _decode_cc_rz(X):
    """Cc (pF) and Rz (kOhm) back from encoded inputs (columns 4 and 5)."""
    lo, hi = BOX["Cc"]
    cc = np.exp(np.log(lo) + X[:, 4] * (np.log(hi) - np.log(lo)))
    return cc, X[:, 5] * RZ_MAX_K


def describe_worst(w):
    """One readable line per spec of a predict_worst_case entry."""
    return "; ".join(f"{k} {v['value']:.3g} (margin {v['margin']:+.3g}) at {cond_str(v['at'])}"
                     for k, v in w["specs"].items())
