"""
The agent's four tools and the run's budget. All rules are enforced here, not in the prompt:
numbers only, ranges, the 5-condition screen before any other condition, at most 8 full checks (10 with --continue),
10 surrogate rounds, and the simulation budget with the parts of the closing report and of the
final test kept back. The evidence for CANNOT MEET and the final test are here too.
"""
import math

from agent import config as cfg
from agent.suggest import BOX, GRID, KNOBS, far_from, sheet_conditions, tidy
from sim import ngspice_sim as ns
from spec.check_spec import analyses_for, check_spec, load_spec
from spec.screening import passes_screen, screening_limits
from surrogate import dataset_v2 as dv

UNITS = {"L_in": "um", "L_mir": "um", "L_tail": "um", "L_6": "um", "Itail": "uA", "Cc": "pF", "Rz": "kOhm"}


class ToolError(Exception):
    """Sent back to the LLM as an error; nothing was simulated beyond what the message says."""


def _num(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ToolError(f"{name} must be a finite number")
    return float(x)


def _int(x, name, lo, hi):
    v = _num(x, name)
    if v != int(v) or not lo <= v <= hi:
        raise ToolError(f"{name} must be a whole number from {lo} to {hi}")
    return int(v)


def _only(args, allowed):
    if not isinstance(args, dict):
        raise ToolError("arguments must be an object")
    extra = set(args) - set(allowed)
    if extra:
        raise ToolError("unknown argument(s); allowed: " + ", ".join(allowed))


def schemas(surrogate=True):
    num = lambda k: {"type": "number", "description": f"{BOX[k][0]:g} to {BOX[k][1]:g}" + (f" {UNITS[k]}" if k in UNITS else "")}
    obj = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}
    knobs = {k: num(k) for k in KNOBS}
    bound = lambda w: {"type": "array", "items": {"type": "number"},
                       "description": f"optional: 12 {w} bounds, in the order {', '.join(KNOBS)}"}
    tool = lambda name, desc, schema: {"name": name, "description": desc, "strict": True, "input_schema": schema}
    out = [
        tool("simulate", "Run real ngspice simulations of one design. The screening conditions always run first. The other "
             "conditions you list run only if the design passes the screen. Results already known are free.",
             obj({**knobs, "conditions": {"type": "array", "items": {"type": "integer"}, "description":
                  "extra condition numbers; empty = screening conditions only; list all of them for a full check"}},
                 list(KNOBS) + ["conditions"])),
        tool("check_spec", "Judge a simulated design against the sheet using its stored results. Free.",
             obj({"design_id": {"type": "integer"}}, ["design_id"])),
        tool("surrogate_suggest", "One surrogate round: learns from all results so far, then returns new candidate designs with "
             "PREDICTED worst cases. Predictions can be wrong; only simulations count.",
             obj({"n": {"type": "integer", "description": f"1 to {cfg.MAX_SUGGEST}"}, "low": bound("lower"), "high": bound("upper")}, ["n"])),
        tool("get_history", "The best designs so far with their tightest specs, and the budget left. Free.",
             obj({"n": {"type": "integer", "description": "1 to 20"}}, ["n"])),
    ]
    return out if surrogate else [t for t in out if t["name"] != "surrogate_suggest"]


class Session:
    """Everything one run knows: simulated designs, counters, limits."""

    def __init__(self, sheet, suggester, time_left, simulate=ns.simulate, budget=None, uses_surrogate=True, keep_going=False):
        self.sheet, self.spec = sheet, load_spec(sheet)
        self.every, self.hard = sheet_conditions(sheet)
        self.screened = len(self.hard) < len(self.every)       # the easy sheet has one condition: no screen
        self.budget = budget or cfg.BUDGETS.get(sheet, cfg.DEFAULT_BUDGET)
        self.final_reserve = cfg.FINAL_DESIGNS * len(self.hard)  # for the final test
        self.reserve = len(self.every) + self.final_reserve      # the closing report too
        self.uses_surrogate = uses_surrogate                     # False: random search, hand gm/ID
        self.suggester, self.time_left, self._simulate = suggester, time_left, simulate
        self.analyses = analyses_for(sheet)
        self.designs, self.ids = {}, {}                          # id -> {"sizes", "results", "full"}
        self.sims = self.rounds = self.full_checks = 0
        self.passed = None                                       # first design with a real PASS
        self.sims_at_pass = None
        self.keep_going = keep_going                             # True: after a PASS, go on to lower the power
        self.passes = []                                         # every PASS in order: design, power, counters
        self.refused = {"cannot_beat_the_best_pass": 0, "pre_check_power_too_high": 0, "no_full_checks_left": 0}
        self.precheck = [c for c in self.every if tuple(GRID[c][x] for x in ("corner", "temp", "vdd")) in cfg.PRECHECK]
        self.precheck_sims = 0
        self.different = []                                      # positions of the designs that count as evidence
        self.counted_rounds = 0
        self._at_last_round = 0                                  # len(self.different) at the previous round
        self._new = []                                           # results the surrogate hasn't learned yet

    # ---- budget
    def sims_left(self):
        return self.budget["sims"] - self.reserve - self.sims

    def left(self):
        out = {"simulations": self.sims_left(), "surrogate_rounds": self.budget["rounds"] - self.rounds,
               "full_checks": self.full_check_limit() - self.full_checks, "minutes": round(self.time_left() / 60, 1)}
        if not self.uses_surrogate:
            del out["surrogate_rounds"]
        return out

    def evidence(self):
        """How much there is of what the final test needs before it may run. The agent's texts and
        the verdict both use this."""
        out = {"different_designs": f"{len(self.different)} of {cfg.EVIDENCE_DESIGNS}"}
        enough = len(self.different) >= cfg.EVIDENCE_DESIGNS
        if self.uses_surrogate:
            out["counted_rounds"] = f"{self.counted_rounds} of {cfg.EVIDENCE_ROUNDS}"
            enough = enough and self.counted_rounds >= cfg.EVIDENCE_ROUNDS
        return {**out, "enough": enough}

    def _count_design(self, i):
        """A design is evidence if it was simulated at all screening conditions, every one could be
        measured (bad_op counts, fail does not), and it is not a near-copy of one already counted."""
        res = self.designs[i]["results"]
        if any(c not in res or res[c]["status"] == "fail" for c in self.hard):
            return False
        u = dv.coords([self.designs[i]["sizes"]])[0]
        if not far_from(u, self.different):
            return False
        self.different.append(u)
        return True

    def _run(self, i, conds, closing=False):
        """Simulate the missing conditions of design i. The only place that runs
        ngspice for the method; final_test runs its own designs."""
        d = self.designs[i]
        todo = [c for c in conds if c not in d["results"]]
        if not todo:
            return 0
        room = self.budget["sims"] - self.final_reserve - self.sims if closing else self.sims_left()
        if len(todo) > room:
            raise ToolError(f"needs {len(todo)} simulations, {max(room, 0)} left")
        self.sims += len(todo)                                   # counted even if ngspice fails
        for c, r in zip(todo, self._simulate(d["sizes"], [GRID[c] for c in todo], analyses=self.analyses)):
            d["results"][c] = r
            self._new.append(r)
        if all(p["design_id"] != i for p in self.passes) and self.report(i)["verdict"] == "PASS":
            if self.passed is None:
                self.passed, self.sims_at_pass = i, self.sims
            self.passes.append({"design_id": i, "power_uW": self.power(i), "sims": self.sims, "rounds": self.rounds,
                                "full_checks": self.full_checks + (self.screened and not d["full"])})
        return len(todo)

    def full_check_limit(self):
        return cfg.FULL_CHECKS_CONTINUE if self.keep_going else self.budget["full_checks"]

    def power(self, i):
        """Highest simulated power of design i, uW."""
        return max(r["power_uW"] for r in self.designs[i]["results"].values())

    def best_pass(self):
        """The PASS to report: the lowest worst-case power in a run that goes on, else the only one."""
        return min(self.passes, key=lambda p: p["power_uW"]) if self.passes else None

    def _pre_check(self, i, rest):
        """Before a full check in a run that already has a PASS: the conditions with the highest power first.
        They count as simulations. None if there is nothing to check or no room for the full check anyway."""
        todo = [c for c in self.precheck if c not in self.designs[i]["results"]]
        if not (self.keep_going and self.passes and todo) or self.designs[i]["full"] or len(set(rest) | set(todo)) > self.sims_left():
            return None
        ran = self._run(i, todo)
        self.precheck_sims += ran
        return {"ran": ran, "too_high": self.power(i) >= self.best_pass()["power_uW"]}

    def _goal(self):
        """What the tool replies add once a run that goes on has a PASS."""
        if not self.keep_going or not self.passes:
            return {}
        b = self.best_pass()
        return {"best_pass": {"design_id": b["design_id"], "worst_power_uW": round(b["power_uW"], 2)}}

    # ---- judging, always on stored real results
    def report(self, i):
        return check_spec(list(self.designs[i]["results"].values()), self.sheet)

    def screen_ok(self, i):
        res = self.designs[i]["results"]
        if not self.screened:
            return self.report(i)["verdict"] == "PASS"
        return all(c in res for c in self.hard) and passes_screen([res[c] for c in self.hard], self.sheet)

    def score(self, i):
        """Lowest relative margin over the design's simulated conditions; -inf if any run is not ok."""
        rows = [s["worst"]["rel_margin"] for s in self.report(i)["specs"].values()]
        return -math.inf if any(r is None for r in rows) else min(rows)

    def ranked(self):
        return sorted((i for i in self.designs if self.designs[i]["results"]), key=self.score, reverse=True)

    def _worst(self, i):
        return self._worst_in(self.report(i))

    @staticmethod
    def _worst_in(report):
        out = {}
        for k, s in report["specs"].items():
            w = s["worst"]
            c = GRID.index({x: w["cond"][x] for x in ("corner", "temp", "vdd")})
            out[k] = {"limit": s["limit"], "worst": None if w["value"] is None else float(f"{w['value']:.4g}"),
                      "margin_pct": None if w["rel_margin"] is None else round(100 * w["rel_margin"], 1), "at": c}
        return out

    # ---- tools
    def call(self, name, args):
        f = {"simulate": self.simulate, "check_spec": self.check, "get_history": self.history,
             **({"surrogate_suggest": self.suggest} if self.uses_surrogate else {})}.get(name)
        if f is None:
            raise ToolError("unknown tool")
        return f(args)

    def simulate(self, args):
        _only(args, list(KNOBS) + ["conditions"])
        sizes = {}
        for k in KNOBS:
            v, (lo, hi) = _num(args.get(k), k), BOX[k]
            if not lo <= v <= hi:
                raise ToolError(f"{k} = {v:g} is outside {lo:g} to {hi:g}")
            sizes[k] = v
        sizes = tidy(sizes)
        conds = args.get("conditions")
        if not isinstance(conds, list):
            raise ToolError("conditions must be a list of condition numbers")
        conds = list(dict.fromkeys(_int(c, "condition", 0, len(GRID) - 1) for c in conds))
        if set(conds) - set(self.every):
            raise ToolError("some conditions are not in this sheet")
        why = dv.reject_reason(sizes)
        if why:
            raise ToolError("this design can't be built: a transistor would need " +
                            ("a width outside the models' range" if why == "W" else "a gm/ID the models can't reach"))
        key = tuple(sizes.values())
        new = key not in self.ids
        i = self.ids.setdefault(key, len(self.ids) + 1)
        self.designs.setdefault(i, {"sizes": sizes, "results": {}, "full": False})
        try:
            ran = self._run(i, self.hard)
        except ToolError:
            if new:
                del self.ids[key], self.designs[i]
            raise
        ok, d, note = self.screen_ok(i), self.designs[i], None
        if "counted" not in d:
            d["counted"] = self._count_design(i)
        rest = [c for c in conds if c not in d["results"]]
        if rest and not ok:
            note = "other conditions not run: the design does not pass the screen"
        elif rest and self.keep_going and self.passes and self.power(i) >= self.best_pass()["power_uW"]:
            self.refused["cannot_beat_the_best_pass"] += 1       # power at 45 conditions is never below that at 5
            note = "other conditions not run: the power at the screening conditions is not below the best PASS (no full check used)"
        elif rest:
            if not d["full"] and self.full_checks >= self.full_check_limit():
                self.refused["no_full_checks_left"] += 1
                note = "other conditions not run: no full checks left"
            elif (pre := self._pre_check(i, rest)) and pre["too_high"]:
                ran += pre["ran"]
                self.refused["pre_check_power_too_high"] += 1
                note = ("other conditions not run: a pre-check at the 2 conditions with the highest power shows this design "
                        "can't beat the best PASS (no full check used)")
            else:
                ran += pre["ran"] if pre else 0
                rest = [c for c in rest if c not in d["results"]]
                try:
                    ran += self._run(i, rest)
                    self.full_checks += not d["full"]
                    d["full"] = True
                except ToolError as e:
                    note = f"other conditions not run: {e}"
        out = {"design_id": i, "ran": ran, "conditions_known": len(d["results"]), "passes_screen": ok,
               "verdict": self.report(i)["verdict"], "specs": self._worst(i)}
        trouble = sorted({r["reason"][:120] for r in d["results"].values() if r["status"] != "ok"})
        unsat = sorted({x.strip() for r in d["results"].values() if r["status"] == "ok" and "not saturated:" in r["warnings"]
                        for x in r["warnings"].split("not saturated:")[1].split(";")[0].split(",")})
        out.update({k: v for k, v in (("note", note), ("broken", trouble[:2]), ("not_saturated", unsat)) if v})
        if not d["counted"]:
            out["not_counted_as_evidence"] = "too close to a design already counted, or a condition could not be measured"
        out.update(left=self.left(), **(self._goal() or {"cannot_meet_evidence": self.evidence()}))
        return out

    def check(self, args):
        _only(args, ["design_id"])
        i = _int(args.get("design_id"), "design_id", 1, max(self.designs, default=0) or 1)
        if i not in self.designs:
            raise ToolError("no such design")
        r = self.report(i)
        return {"design_id": i, "verdict": r["verdict"], "conditions": f"{r['n_simulated']} of {r['n_required']}",
                "specs": self._worst(i)}

    def suggest(self, args):
        _only(args, ["n", "low", "high"])
        n = _int(args.get("n"), "n", 1, cfg.MAX_SUGGEST)
        bounds = {}
        for w in ("low", "high"):
            b = args.get(w)
            if b is None:
                bounds[w] = None
                continue
            if not isinstance(b, list) or len(b) != 12:
                raise ToolError(f"{w} needs 12 numbers, in the order {', '.join(KNOBS)}")
            bounds[w] = {k: _num(v, f"{w} {k}") for k, v in zip(KNOBS, b)}
            for k, v in bounds[w].items():
                if not BOX[k][0] <= v <= BOX[k][1]:
                    raise ToolError(f"{w} {k} = {v:g} is outside {BOX[k][0]:g} to {BOX[k][1]:g}")
        if bounds["low"] and bounds["high"] and any(bounds["low"][k] > bounds["high"][k] for k in KNOBS):
            raise ToolError("a lower bound is above its upper bound")
        if self.rounds >= self.budget["rounds"]:
            raise ToolError("no surrogate rounds left")
        if self.time_left() < cfg.LAST_ROUND_S:
            raise ToolError("too little time left for a surrogate round")
        self.rounds += 1
        learned, self._new = self.suggester.update(self._new), []
        beat = self.best_pass()["power_uW"] if self._goal() else None
        near = [p["design_id"] for p in sorted(self.passes, key=lambda p: p["power_uW"])] if beat else \
            [i for i in self.ranked()[:3] if self.score(i) > -math.inf]
        picks = self.suggester.suggest(n, [d["sizes"] for d in self.designs.values()],
                                       [self.designs[i]["sizes"] for i in near[:3]],
                                       bounds["low"], bounds["high"], **({"beat": beat} if beat else {}))
        if not picks:
            raise ToolError("no buildable design found inside these bounds (the round is used)")
        if not self.counted_rounds or len(self.different) - self._at_last_round >= cfg.NEW_PER_ROUND:
            self.counted_rounds += 1
        self._at_last_round = len(self.different)
        lim = {l["key"]: l["limit"] for l in screening_limits(self.sheet, predicted=True)}
        if beat:
            lim["power_uW"] = beat
        extra = lambda p: {"pessimistic_power_uW": round(p["pessimistic_power"], 1),
                           "predicted_to_beat_best_pass": p["beats_best_pass"]} if beat else {}
        return {"kind": "PREDICTION, not a result", "rows_learned": learned,
                "limits_used": {k: round(v, 2) for k, v in lim.items()},
                "candidates": [{"knobs": p["sizes"], "predicted_margin_pct": round(100 * p["score"], 1),
                                "predicted_worst": {k: {"value": float(f"{v:.4g}"), "at": c} for k, (v, _, c) in p["worst"].items()}, **extra(p)}
                               for p in picks], "left": self.left(), **(self._goal() or {"cannot_meet_evidence": self.evidence()})}

    def history(self, args):
        _only(args, ["n"])
        out = []
        for i in self.ranked()[:_int(args.get("n"), "n", 1, 20)]:
            w = self._worst(i)
            tight = sorted(w, key=lambda k: -math.inf if w[k]["margin_pct"] is None else w[k]["margin_pct"])[:3]
            out.append({"design_id": i, "knobs": self.designs[i]["sizes"], "conditions_known": len(self.designs[i]["results"]),
                        "passes_screen": self.screen_ok(i), "verdict": self.report(i)["verdict"],
                        "tightest": {k: w[k] for k in tight}})
        return {"designs_tried": len(self.designs), "best": out, "left": self.left(),
                **(self._goal() or {"cannot_meet_evidence": self.evidence()})}

    # ---- end of the run
    def closing(self):
        """The best design with all the sheet's conditions simulated, using the reserved simulations."""
        if self.passed is not None:
            return self.best_pass()["design_id"] if self.keep_going else self.passed
        ranked = self.ranked()
        if not ranked:
            return None
        self._run(ranked[0], self.every, closing=True)
        return ranked[0]

    def final_test(self):
        """The program's own attempt to disprove CANNOT MEET, after the method has finished.

        Returns a dict; result = "all failed" is the only one that allows CANNOT MEET. The designs are
        kept apart from the method's: they can't become its PASS or its best design."""
        self.suggester.update(self._new)
        self._new = []
        best = [self.designs[i]["sizes"] for i in self.ranked()[:3]]
        top, picks = self.suggester.optimistic(cfg.FINAL_DESIGNS, [d["sizes"] for d in self.designs.values()], best)
        out = {"optimistic_score": top, "result": None, "sims": 0, "designs": []}
        if top > 0:
            return {**out, "result": "the optimistic search found a candidate"}
        if len(picks) < cfg.FINAL_DESIGNS:
            return {**out, "result": "too few new designs to test"}
        for p in picks:
            if self.sims + len(self.hard) > self.budget["sims"]:
                raise RuntimeError("the final test would pass the simulation budget")
            self.sims += len(self.hard)
            out["sims"] += len(self.hard)
            res = self._simulate(p["sizes"], [GRID[c] for c in self.hard], analyses=self.analyses)
            rep = check_spec(list(res), self.sheet)               # the sheet's own limits, no margins
            row = {"knobs": p["sizes"], "optimistic_score": round(p["score"], 4)}
            reasons = sorted({r["reason"][:120] for r in res if r["status"] != "ok"})
            if reasons:
                row["broken"] = reasons[:2]
            if any(r["status"] == "fail" for r in res):           # the simulator failed, not the design
                row["outcome"] = "could not be measured"
            elif rep["verdict"] == "FAIL":                        # bad_op included: a broken design fails
                row["outcome"] = "fails"
                worst = self._worst_in(rep)
                row["failing_specs"] = {k: worst[k] for k, s in rep["specs"].items() if s["n_fail"]}
            else:
                row["outcome"] = "meets the limits"
                row["specs"] = self._worst_in(rep)
                row["note"] = (f"meets every limit at the {len(self.hard)} screening condition(s); found by the program's "
                               "final test, not by the method, so it is not a PASS of this run")
            out["designs"].append(row)
        outcomes = [d["outcome"] for d in out["designs"]]
        out["result"] = ("a design meets the limits" if "meets the limits" in outcomes else
                         "a design could not be measured" if "could not be measured" in outcomes else "all failed")
        return out
