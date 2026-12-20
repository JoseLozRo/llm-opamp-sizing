"""
Surrogate screening for the v2 knobs: the engine behind the surrogate_suggest tool.

One round: 5,000 buildable candidates (half of them near the best simulated designs, once there are
any) are screened at the hard conditions, then the best 300 at all the sheet's conditions. Score =
lowest relative margin of the predicted worst case, against limits that include the screening
margins (spec/screening.py). Nothing here is a verdict.
"""
import numpy as np

from agent import config as cfg
from sim import gmid
from sim import ngspice_sim as ns
from spec.check_spec import load_spec
from spec.screening import HARD_CONDITIONS, screening_limits
from surrogate import dataset_v2 as dv
from surrogate import surrogate_v2 as s2
from surrogate.surrogate import TARGETS

KNOBS = gmid.KNOBS_V2
BOX = {**gmid.BOX_V2, "Rz": (0.0, gmid.RZ_MAX_K_V2)}
GRID = ns.pvt_grid()
LOCAL_SIGMA = (0.02, 0.10)           # local steps in 0-1 coordinates, drawn per candidate
MIN_DIST = 0.05                      # closer than this = the same design: for suggestions, for the evidence
                                     # CANNOT MEET needs, and for the final test


def sheet_conditions(sheet):
    """Grid numbers of all the sheet's conditions, and of the ones every design runs first."""
    key = lambda c: (c["corner"], c["temp"], c["vdd"])
    grid = [key(c) for c in GRID]
    every = [grid.index(key(c)) for c in load_spec(sheet)["conditions"]]
    hard = [grid.index(h) for h in HARD_CONDITIONS]
    return every, hard if set(hard) <= set(every) else every


def tidy(d):
    """Knobs at 4 significant digits, inside the box, so a design has one exact identity."""
    return {k: float(min(max(float(f"{d[k]:.4g}"), lo), hi)) for k, (lo, hi) in BOX.items()}


def at_coords(u):
    d = {k: float(np.exp(np.log(lo) + u[j] * np.log(hi / lo))) for j, (k, (lo, hi)) in enumerate(gmid.BOX_V2.items())}
    d["Rz"] = float(u[11] * gmid.RZ_MAX_K_V2)
    return tidy(d)


def far_from(u, others):
    """True if the position u (0-1 coordinates) is at least MIN_DIST from every other position."""
    return not len(others) or float(np.linalg.norm(np.asarray(others) - u, axis=1).min()) >= MIN_DIST


def rows_of(designs, conds):
    d = {k: np.repeat([s[k] for s in designs], len(conds)) for k in KNOBS}
    for c in ("corner", "temp", "vdd"):
        d[c] = np.tile([GRID[i][c] for i in conds], len(designs))
    return s2.encode(d)


class Suggester:
    def __init__(self, sheet, model=None, seed=0, n=cfg.N_CANDIDATES, n_second=cfg.N_SECOND):
        self.model = model if model is not None else s2.SurrogateV2.load()      # full rebuild: fresh run
        self.every, self.hard = sheet_conditions(sheet)
        self.limits, self.sheet_limits = screening_limits(sheet, predicted=True), load_spec(sheet)["limits"]
        self.rng = np.random.default_rng(seed)
        self.n, self.n_second = n, n_second

    # ---- candidates
    def _box(self, low, high):
        if low is None and high is None:
            return np.zeros(12), np.ones(12)
        lo = dv.coords([{k: (low or {}).get(k, BOX[k][0]) for k in KNOBS}])[0]
        hi = dv.coords([{k: (high or {}).get(k, BOX[k][1]) for k in KNOBS}])[0]
        return lo, hi

    def _random(self, n, lo, hi, headroom=True):
        out = []
        for _ in range(12):
            u = lo + self.rng.random((4 * n, 12)) * (hi - lo)
            if lo[11] == 0:
                u[self.rng.random(len(u)) < dv.RZ_ZERO_FRAC, 11] = 0.0
            for x in u:
                d = at_coords(x)
                if (not headroom or dv.headroom_est(d) >= 0) and dv.reject_reason(d) is None:
                    out.append(d)
                    if len(out) == n:
                        return out
        return out

    def _near(self, n, centres, lo, hi, sigma=LOCAL_SIGMA):
        out, c = [], dv.coords(centres)
        for _ in range(12):
            base = c[self.rng.integers(len(c), size=2 * n)]
            u = base + self.rng.normal(size=base.shape) * self.rng.uniform(*sigma, (len(base), 1))
            for x in np.clip(u, lo, hi):
                d = at_coords(x)
                if dv.reject_reason(d) is None:
                    out.append(d)
                    if len(out) == n:
                        return out
        return out

    # ---- predictions
    def margins(self, designs, conds, limits, k_sd=0.0):
        """{spec: (worst relative margin, worst value, its condition)} as arrays over the designs.
        k_sd > 0 = optimistic: every prediction moved k_sd standard deviations to the good side."""
        X, shape, out = rows_of(designs, conds), (len(designs), len(conds)), {}
        for l in limits:
            k, sign = l["key"], 1 if l["op"].startswith(">") else -1
            g, y = self.model.gps[k], []
            for s in range(0, len(X), 5000):
                if k_sd:
                    mu, sd = g.predict(X[s:s + 5000], return_std=True)
                    y.append(mu + sign * k_sd * sd)
                else:
                    y.append(g.predict(X[s:s + 5000]))
            v = np.concatenate(y).reshape(shape)
            v = 10 ** v if TARGETS[k] == "log" else v
            j = (sign * v).argmin(1)
            w = v[np.arange(len(v)), j]
            out[k] = sign * (w - l["limit"]) / abs(l["limit"]), w, np.array(conds)[j]
        return out

    @staticmethod
    def score(m):
        return np.min([x[0] for x in m.values()], 0)

    # ---- the round
    def _cheap_first(self, designs, conds, beat):
        """Order for runs that already have a PASS with worst-case power `beat` (uW): designs predicted to
        meet every limit (with the margins) and to beat it, lowest pessimistic power first; then the rest,
        closest to that first. Pessimistic = mean + 1 sd. Returns (order, margins, score, power, good)."""
        limits = [{**l, "limit": beat} if l["key"] == "power_uW" else l for l in self.limits]
        power = self.margins(designs, conds, [l for l in limits if l["key"] == "power_uW"], k_sd=-cfg.PESSIMIST_SD)["power_uW"][1]
        m = self.margins(designs, conds, limits)
        s = self.score(m)
        good = (s >= 0) & (power < beat)
        return np.lexsort((np.where(good, power, -s), ~good)), m, s, power, good

    def suggest(self, n, tried=(), best=(), low=None, high=None, beat=None):
        """n new candidates, ranked by predicted margin, or, once there is a PASS to beat, by power."""
        lo, hi = self._box(low, high)
        inside = [d for d in best if (dv.coords([d])[0] >= lo - 1e-9).all() and (dv.coords([d])[0] <= hi + 1e-9).all()]
        cands = self._near(self.n // 2, inside, lo, hi) if inside else []
        cands += self._random(self.n - len(cands), lo, hi)
        if len(cands) < 10 * n:
            cands += self._random(self.n - len(cands), lo, hi, headroom=False)
        if not cands:
            return []
        sat = self.model.saturated(rows_of(cands, self.hard)).reshape(len(cands), -1).min(1)
        if beat is None:
            first = self.score(self.margins(cands, self.hard, self.limits))
            order = np.lexsort((-first, -sat))[:self.n_second]         # M5 predicted saturated goes first
        else:
            first = self._cheap_first(cands, self.hard, beat)[0]
            order = first[np.argsort(-sat[first], kind="stable")][:self.n_second]
        short = [cands[i] for i in order]
        if beat is None:
            m = self.margins(short, self.every, self.limits)
            s = self.score(m)
            order = np.argsort(-s, kind="stable")
        else:
            order, m, s, power, good = self._cheap_first(short, self.every, beat)
        U = dv.coords(short)
        taken = dv.coords(list(tried)) if len(tried) else np.zeros((0, 12))
        out = []
        for i in order:
            if not far_from(U[i], taken):
                continue
            taken = np.vstack([taken, U[i]])
            out.append({"sizes": short[i], "score": float(s[i]),
                        "worst": {k: (float(x[1][i]), float(x[0][i]), int(x[2][i])) for k, x in m.items()}})
            if beat is not None:
                out[-1].update(pessimistic_power=float(power[i]), beats_best_pass=bool(good[i]))
            if len(out) == n:
                break
        return out

    def optimistic(self, n, tried=(), best=(), steps=4, pool_size=cfg.N_OPTIMISTIC):
        """The search of the final test: every prediction is taken 2 sd to the good side, against the
        sheet's own limits (no margins) at the hard conditions.

        Returns (highest score, the n best designs). A score above 0 means an optimist still sees a
        solution; the search then stops and returns no designs. The designs are at least MIN_DIST
        from every tried design and from each other."""
        lo, hi = self._box(None, None)
        pool, top, seen, scores = self._random(pool_size, lo, hi, headroom=False) + list(best), -np.inf, [], []
        for step in range(steps):
            s = self.score(self.margins(pool, self.hard, self.sheet_limits, k_sd=2.0))
            seen, scores, top = seen + pool, scores + list(s), max(top, float(s.max()))
            if top > 0:
                return top, []
            if step < steps - 1:
                pool = self._near(pool_size, [pool[i] for i in np.argsort(-s)[:20]], lo, hi)
        taken, out = list(dv.coords(list(tried))) if len(tried) else [], []
        for i in np.argsort(-np.array(scores), kind="stable"):
            u = dv.coords([seen[i]])[0]
            if far_from(u, taken):
                taken.append(u)
                out.append({"sizes": seen[i], "score": float(scores[i])})
                if len(out) == n:
                    break
        return top, out

    def update(self, results):
        """Add the new simulated rows with status ok to the GPs of every spec the sheet measures
        (all 8 on the medium sheet)."""
        keys = [l["key"] for l in self.sheet_limits]
        ok = [r for r in results if r["status"] == "ok" and all(np.isfinite(r.get(k, np.nan)) and (
            TARGETS[k] != "log" or r[k] > 0) for k in keys)]
        if ok:
            d = {k: np.array([r["sizes"][k] for r in ok]) for k in KNOBS}
            d.update({c: np.array([r["cond"][c] for r in ok]) for c in ("corner", "temp", "vdd")})
            self.model.append(s2.encode(d), {k: np.array([r[k] for r in ok]) for k in keys})
        return len(ok)
