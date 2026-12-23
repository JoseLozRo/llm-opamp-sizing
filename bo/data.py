"""
What BO knows about the designs of its run: raw worst-case values, limits, constraints, and the region centre
(PLAN_BO.md section 6). Constraints are worked out from the raw values each time they are asked for, so a limit
that moves applies to every earlier design at once.
"""
import math

import numpy as np

from bo import config as bc
from spec.check_spec import load_spec
from spec.screening import screening_limits
from surrogate import dataset_v2 as dv


def bilog(c):
    return np.sign(c) * np.log1p(np.abs(c))


class Row:
    def __init__(self, design_id, sizes, worst):
        self.id, self.u = design_id, np.clip(dv.coords([sizes])[0], 0.0, 1.0)
        self.worst = worst                               # {spec: worst value at the screening conditions}, None = broken
        self.broken = worst is None


class Data:
    def __init__(self, sheet, screened):
        limits = load_spec(sheet)["limits"]
        self.keys = [l["key"] for l in limits]
        self.higher = {l["key"]: l["op"].startswith(">") for l in limits}
        self.own = {l["key"]: l["limit"] for l in limits}                    # the sheet's
        self.screen = {l["key"]: l["limit"] for l in (screening_limits(sheet) if screened else limits)}
        self.limit = dict(self.screen)                                       # BO's: these move
        self.gap = dict.fromkeys(self.keys, 0.0)                             # largest seen, screening against 45
        self.rows, self.first = [], 0                                        # first = first row since the restart

    # ---- raw values
    def worst(self, results):
        """{spec: worst raw value over these results}; None if a condition is not "ok" or a value is missing."""
        if any(r["status"] != "ok" for r in results):
            return None
        out = {k: (min if self.higher[k] else max)(float(r.get(k, math.nan)) for r in results) for k in self.keys}
        fine = all(math.isfinite(float(r.get(k, math.nan))) for r in results for k in self.keys)
        return out if fine and out["power_uW"] > 0 else None

    def add(self, design_id, sizes, results):
        self.rows.append(Row(design_id, sizes, self.worst(results)))
        return self.rows[-1]

    def row(self, design_id):
        return next(r for r in self.rows if r.id == design_id)

    def restart(self):
        self.first = len(self.rows)

    def active(self):
        """The designs the models and the region centre use: those since the last restart."""
        return self.rows[self.first:]

    def valid(self):
        return [r for r in self.active() if not r.broken]

    # ---- constraints: above 0 = fails
    def constraints(self, row):
        """Before bilog, one per limit of the sheet. A moved limit goes in the top part only."""
        return np.array([(self.limit[k] - row.worst[k] if self.higher[k] else row.worst[k] - self.limit[k]) / abs(self.own[k])
                         for k in self.keys])

    def meets(self, row):
        return not row.broken and bool((self.constraints(row) <= 0).all())

    def miss(self, row):
        """Total miss: the constraints above 0, summed before bilog (PLAN_BO.md 12.2)."""
        return float(np.clip(self.constraints(row), 0, None).sum())

    def centre(self):
        """The cheapest valid design that meets BO's limits; if none, the one with the smallest total miss."""
        valid = self.valid()
        good = [r for r in valid if self.meets(r)]
        if good:
            return min(good, key=lambda r: r.worst["power_uW"])
        return min(valid, key=self.miss, default=None)

    def success(self, row, centre):
        """Is this new design a success against the centre it was chosen around?"""
        if row.broken:
            return False
        if self.meets(centre):
            return self.meets(row) and row.worst["power_uW"] <= (1 - bc.MIN_GAIN) * centre.worst["power_uW"]
        return self.meets(row) or self.miss(row) < self.miss(centre)

    # ---- what the models learn
    def targets(self):
        """(X, Y) of the active designs: 0-1 coordinates; Y = -log(power), then bilog of each constraint.
        A broken design gets the worst values among the valid ones. Needs at least one valid design."""
        rows, valid = self.active(), self.valid()
        c = np.array([self.constraints(r) for r in valid])
        logp = np.log([r.worst["power_uW"] for r in valid])
        broken = np.concatenate([[-logp.max()], bilog(np.maximum(c.max(0), bc.BROKEN_MIN))])
        good = iter(np.column_stack([-logp, bilog(c)]))
        return np.array([r.u for r in rows]), np.array([broken if r.broken else next(good) for r in rows])

    # ---- full checks
    def full_check(self, design_id, results):
        """Learn from a full check. A broken condition or a value that is missing: the design counts as broken, no gap
        is seen (12.3).
        Returns the specs whose limits this check asks to move: those that fail the sheet's own limit."""
        row = self.row(design_id)
        full = self.worst(results)
        if full is None:
            row.broken = True
            return set()
        failed = set()
        for k in self.keys:
            sign = 1 if self.higher[k] else -1
            self.gap[k] = max(self.gap[k], sign * (row.worst[k] - full[k]))
            if sign * (full[k] - self.own[k]) <= 0:
                failed.add(k)
        return failed

    def move(self, failed):
        """Move the limits of the failed specs: the sheet's limit made stricter by the largest gap seen, never
        looser than the screen's. Returns {spec: new limit} for those that changed."""
        moved = {}
        for k in failed:
            new = max(self.screen[k], self.own[k] + self.gap[k]) if self.higher[k] else min(self.screen[k], self.own[k] - self.gap[k])
            if new != self.limit[k]:
                moved[k] = self.limit[k] = new
        return moved
