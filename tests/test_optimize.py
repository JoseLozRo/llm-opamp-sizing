"""Phase 3 step 3.3 quick checks: optimizer and random search with a stub model and a fake
simulator (no ngspice, no 384 MB model; a few seconds).

Run:  python3 -m unittest -v tests.test_optimize
"""
import os
import unittest

import numpy as np

from bench import random_search
from bench.runlog import evaluate_designs
from sim import ngspice_sim as ns
from surrogate import dataset
from surrogate import optimize as opt
from surrogate import surrogate as sg

HAVE_TRAIN = os.path.exists(dataset.path_for("train"))


def fake_simulate(gain=70.0, calls=None):
    """A stand-in for sim.simulate: every design gets the same numbers; gain is settable."""
    def simulate(designs, conds, analyses=None):
        out = []
        for d in ns.as_design_list(designs):
            for c in conds:
                if calls is not None:
                    calls.append(1)
                sz = ns.as_sizes(d)
                out.append({"sizes": sz, "cond": dict(c), "status": "ok", "reason": "", "warnings": "",
                            "sat_ok": True, "sim_time_s": 0.0,
                            "op": {dev: {p: 0.0 for p in ns.OP_PARAMS} for dev in ns.DEVICES},
                            "gain_dB": gain, "gbw_MHz": 30.0, "pm_deg": 65.0,
                            "power_uW": 100 + 5 * sz["Itail"], "vout_dc_V": c["vdd"] / 2})
        return out
    return simulate


class StubModel:
    """Predicts every candidate passes with P(valid)=1; objective = 100 + 5*Itail."""

    def __init__(self):
        self.updates = 0

    def predict_worst_case(self, designs, sheet, k=0.0):
        out = []
        for d in ns.as_design_list(designs):
            s = ns.as_sizes(d)
            out.append({"p_valid_min": 1.0, "p_valid_at": {},
                        "specs": {k_: {"value": 1.0, "margin": 10.0, "at": {}}
                                  for k_ in ("gain_dB", "gbw_MHz", "pm_deg", "power_uW")},
                        "objective": {"value": 100 + 5 * s["Itail"], "at": {}}})
        return out

    def update(self, data):
        self.updates += 1
        return self


@unittest.skipUnless(HAVE_TRAIN, "needs surrogate/data/train.csv")
class TestSurrogateOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = {k: v[:50] for k, v in dataset.load("train").items()}
        opt.N_GLOBAL, opt.N_LOCAL = 400, 100       # small pools: these are logic tests

    def make(self, seed=101, budget=23, gain=70.0, calls=None):
        return opt.SurrogateOptimizer("easy", budget=budget, batch=5, seed=seed, model=StubModel(),
                                      train_data=self.train, simulate=fake_simulate(gain, calls),
                                      verbose=False)

    def test_budget_is_used_exactly_and_never_exceeded(self):
        calls = []
        rec = self.make(budget=23, calls=calls).run()
        self.assertEqual(rec["sims_used"], 23)          # 5+5+5+5+3
        self.assertEqual(len(calls), 23)
        self.assertEqual([r["n"] for r in rec["rounds"]], [5, 5, 5, 5, 3])

    def test_pass_only_from_check_spec(self):
        # the model says everything passes, the "simulator" says gain is 10 dB
        rec = self.make(gain=10.0).run()
        self.assertFalse(rec["passed"])
        self.assertGreater(rec["predicted_pass_designs"], 0)
        self.assertEqual(rec["predicted_pass_really_passed"], 0)
        self.assertEqual(rec["final_verdict"], "FAIL")

    def test_pass_found_and_recorded(self):
        rec = self.make(gain=70.0).run()
        self.assertTrue(rec["passed"])
        self.assertEqual(rec["sims_to_first_pass"], 1)
        self.assertEqual(rec["best_objective"], min(h["objective"] for h in rec["history"]))

    def test_after_a_pass_picks_must_improve(self):
        # pretend a real PASS at 200 uW exists; candidates span roughly 125-600 uW, so many can beat it
        o = self.make()
        o.entries = [{"sizes": ns.as_sizes([3.27, 0.429, 20.0, 55.4, 0.633, 0.0]), "verdict": "PASS",
                      "objective": 200.0, "min_rel_margin": 0.1, "n_sims": 1, "bad_op": 0}]
        o.tried = opt.knob_unit([o.entries[0]["sizes"]])
        picks, mode = o.suggest(5)
        self.assertEqual(mode, "predicted pass")
        self.assertEqual(len(picks), 5)
        self.assertTrue(all(p["predicted"]["objective"]["value"] < 200.0 for p in picks))

    def test_same_seed_same_picks_different_seed_differs(self):
        a = [p["sizes"] for p in self.make(seed=101).suggest(5)[0]]
        b = [p["sizes"] for p in self.make(seed=101).suggest(5)[0]]
        c = [p["sizes"] for p in self.make(seed=102).suggest(5)[0]]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_runs_do_not_share_state(self):
        n0 = len(self.train["i"])
        o1 = self.make(seed=101)
        o1.run()
        o2 = self.make(seed=101)
        self.assertEqual(len(self.train["i"]), n0)          # source data untouched
        self.assertEqual(len(o2.data["i"]), n0)             # new run starts fresh
        self.assertEqual(len(o1.data["i"]), n0 + 23)        # run 1 kept its own additions
        self.assertGreater(o1.model.updates, 0)

    def test_no_predicted_improvement_keeps_to_predicted_pass(self):
        # a real PASS at 50 uW: StubModel predicts >= ~125 uW for everything, so nothing improves
        o = self.make(budget=6)          # 1 sim for the PASS below + one round of 5
        e = evaluate_designs([[3.27, 0.429, 20.0, 55.4, 0.633, 0.0]], "easy", simulate=fake_simulate())[0][0]
        self.assertEqual(e["verdict"], "PASS")
        e.update(objective=50.0, round=-1, predicted_pass=True, predicted_rel_margin=0.1)
        o.entries = [e]
        o.tried = opt.knob_unit([o.entries[0]["sizes"]])
        picks, mode = o.suggest(5)
        self.assertEqual(mode, "no predicted improvement")
        self.assertTrue(all(p["predicted_pass"] for p in picks))
        objs = [p["predicted"]["objective"]["value"] for p in picks]
        cands = o.model.predict_worst_case(o._candidates(), "easy")
        self.assertLess(max(objs), np.percentile([c["objective"]["value"] for c in cands], 5))
        rec = o.run()
        self.assertEqual(rec["rounds"][0]["mode"], "no predicted improvement")

    def test_only_improving_candidate_is_a_duplicate_batch_still_full(self):
        # run 105's bug: exactly one candidate beats the best PASS and it sits next to a tried
        # design; the batch must still be filled (from the next tier) and the run must go on
        o = self.make(budget=60)
        cands = opt.designs_from_unit(np.random.default_rng(0).random((50, 6)))
        o._candidates = lambda: [dict(c) for c in cands]
        objs = [200.0 + j for j in range(50)]
        objs[0] = 100.0                                        # the only one below the PASS at 150
        class M(StubModel):
            def predict_worst_case(self, designs, sheet, k=0.0):
                out = super().predict_worst_case(designs, sheet, k)
                for x, v in zip(out, objs):
                    x["objective"]["value"] = v
                return out
        o.model = M()
        e = evaluate_designs([cands[0]], "easy", simulate=fake_simulate())[0][0]
        e.update(objective=150.0)
        o.entries = [e]
        o.tried = opt.knob_unit([cands[0]])                    # candidate 0 = already simulated
        picks, mode = o.suggest(5)
        self.assertEqual(len(picks), 5)
        self.assertEqual(mode, "no predicted improvement")
        self.assertEqual({p["tier"] for p in picks}, {"no predicted improvement"})
        self.assertEqual([p["predicted"]["objective"]["value"] for p in picks], objs[1:6])

    def test_pool_runs_out_records_stopped_early(self):
        o = self.make(budget=60)
        one = opt.designs_from_unit(np.random.default_rng(0).random((1, 6)))
        o._candidates = lambda: [dict(one[0])]                 # only one design ever offered
        rec = o.run()
        self.assertEqual(rec["sims_used"], 1)
        self.assertIn("no non-duplicate candidate", rec["stopped_early"])

    def test_full_run_records_no_early_stop_and_tiers(self):
        rec = self.make(budget=20).run()
        self.assertIsNone(rec["stopped_early"])
        self.assertTrue(all(sum(r["picks_per_tier"].values()) == r["n"] == 5 for r in rec["rounds"]))

    def test_append_fills_missing_columns(self):
        o = self.make()
        n0 = len(o.data["i"])
        r = fake_simulate()([[3.27, 0.429, 17.3, 55.4, 0.633, 0.0]],
                            [{"corner": "tt", "temp": 27.0, "vdd": 1.8}])[0]
        o._append([r])                                  # no slew/swing/cmrr/... in this result
        self.assertEqual(len(o.data["i"]), n0 + 1)
        self.assertTrue(np.isnan(o.data["slew_V_per_us"][-1]))
        self.assertEqual(o.data["corner"][-1], "tt")
        self.assertEqual(o.data["status"][-1], "ok")

    def test_each_run_loads_its_own_model_from_disk(self):
        from unittest import mock
        with mock.patch.object(opt.Surrogate, "load", side_effect=lambda path: StubModel()) as ld:
            a = opt.SurrogateOptimizer("easy", train_data=self.train, verbose=False)
            b = opt.SurrogateOptimizer("easy", train_data=self.train, verbose=False)
        self.assertEqual(ld.call_count, 2)
        self.assertIsNot(a.model, b.model)

    def test_picks_are_not_duplicates(self):
        o = self.make(budget=30)
        o.run()
        U = opt.knob_unit([e["sizes"] for e in o.entries])
        d = np.linalg.norm(U[:, None] - U[None], axis=-1) + np.eye(len(U)) * 9
        self.assertGreaterEqual(d.min(), opt.MIN_DIST)


class _EdgeModel(sg.Surrogate):
    """Real predict_worst_case on hand-set predictions: every design is predicted just inside
    the easy limits at k = 0 (gain 65.5 +- 1 dB vs > 65; power 290 uW, 0.02 decades, vs < 300),
    so it passes at k = 0 and fails at k = 1. Which spec sits at the edge is selectable."""

    def __init__(self, edge="gain", p_valid=1.0):
        super().__init__("A")
        self.edge, self.pv = edge, p_valid

    def predict(self, X, keys=None):
        n = len(X)
        out = {k: (np.zeros(n), np.full(n, 0.1)) for k in sg.TARGETS}
        out["gain_dB"] = (np.full(n, 65.5 if self.edge == "gain" else 75.0), np.full(n, 1.0))
        out["gbw_MHz"] = (np.full(n, np.log10(40.0)), np.full(n, 0.01))
        out["pm_deg"] = (np.full(n, 70.0), np.full(n, 1.0))
        p = 290.0 if self.edge == "power" else 150.0
        out["power_uW"] = (np.full(n, np.log10(p)), np.full(n, 0.02))  # +1 sd: 290 -> 304 uW
        return out

    def p_valid(self, X):
        return np.full(len(X), self.pv)

    def update(self, data):
        return self


@unittest.skipUnless(HAVE_TRAIN, "needs surrogate/data/train.csv")
class TestScreening(unittest.TestCase):
    """The optimizer's screen: P(valid) > 0.9 and every spec's mean -/+ k*sd worst case inside
    its limit, in the spec's own direction."""

    @classmethod
    def setUpClass(cls):
        cls.train = {k: v[:50] for k, v in dataset.load("train").items()}
        opt.N_GLOBAL, opt.N_LOCAL = 400, 100

    def suggest(self, model, k):
        o = opt.SurrogateOptimizer("easy", budget=60, k=k, seed=101, model=model,
                                   train_data=self.train, simulate=fake_simulate(), verbose=False)
        return o.suggest(5)

    def test_greater_than_spec_k0_passes_k1_rejects(self):
        picks, mode = self.suggest(_EdgeModel("gain"), k=0.0)
        self.assertEqual(mode, "predicted pass")
        self.assertAlmostEqual(picks[0]["predicted"]["specs"]["gain_dB"]["value"], 65.5)
        picks, mode = self.suggest(_EdgeModel("gain"), k=1.0)
        self.assertEqual(mode, "closest to passing")
        self.assertFalse(any(p["predicted_pass"] for p in picks))
        self.assertAlmostEqual(picks[0]["predicted"]["specs"]["gain_dB"]["value"], 64.5)   # 65.5 - 1 sd

    def test_less_than_spec_k0_passes_k1_rejects(self):
        picks, mode = self.suggest(_EdgeModel("power"), k=0.0)
        self.assertEqual(mode, "predicted pass")
        picks, mode = self.suggest(_EdgeModel("power"), k=1.0)
        self.assertEqual(mode, "closest to passing")
        v = picks[0]["predicted"]["specs"]["power_uW"]["value"]
        self.assertAlmostEqual(v, 290 * 10 ** 0.02, places=6)                               # mean + 1 sd
        self.assertGreater(v, 300.0)

    def test_default_k_is_one(self):
        o = opt.SurrogateOptimizer("easy", model=_EdgeModel(), train_data=self.train,
                                   simulate=fake_simulate(), verbose=False)
        self.assertEqual(o.k, 1.0)
        self.assertEqual(o.p_valid_min, 0.9)

    def test_low_p_valid_is_never_predicted_pass(self):
        picks, mode = self.suggest(_EdgeModel("none", p_valid=0.85), k=1.0)
        self.assertEqual(mode, "most likely valid")
        self.assertFalse(any(p["predicted_pass"] for p in picks))


class TestRandomSearch(unittest.TestCase):
    def test_budget_seed_and_judging(self):
        calls = []
        a = random_search.run("easy", budget=60, seed=201, simulate=fake_simulate(70.0, calls))
        b = random_search.run("easy", budget=60, seed=201, simulate=fake_simulate(70.0))
        c = random_search.run("easy", budget=60, seed=202, simulate=fake_simulate(10.0))
        self.assertEqual(len(calls), 60)
        self.assertEqual(a["sims_used"], 60)
        self.assertEqual(a["history"], b["history"])        # same seed, same designs
        self.assertTrue(a["passed"])
        self.assertFalse(c["passed"])                       # judged by check_spec, not assumed


class TestKnobUnit(unittest.TestCase):
    def test_roundtrip(self):
        d = [{"W_in": 3.27, "L": 0.429, "Itail": 17.3, "W6": 55.4, "Cc": 0.633, "Rz": 1.2}]
        back = opt.designs_from_knob_unit(opt.knob_unit(d))[0]
        for k, v in d[0].items():
            self.assertAlmostEqual(back[k], v, places=9)


if __name__ == "__main__":
    unittest.main()
