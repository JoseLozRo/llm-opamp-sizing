"""Tests for bo/: Bayesian optimization through the agent's Session (PLAN_BO.md section 8). Fake simulations only: no
ngspice, no surrogate file.

Run:   python3 -m unittest -v tests.test_bo
"""
import contextlib
import io
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import torch
from botorch.exceptions.errors import ModelFittingError

from agent import config as cfg
from agent.suggest import KNOBS, at_coords, tidy
from agent.tools import Session
from bench import phase5, random12
from bench.record import finish, report_columns
from bo import config as bc
from bo import models as bm
from bo import run as bo_run
from bo import timing_replay
from bo.data import Data, bilog
from bo.models import Models, Proposer
from bo.search import Region, Search, search
from surrogate import dataset_v2 as dv
from tests.test_agent import BAD_GAIN, EVERY, GOOD, HARD, FakeSim, FakeSuggester

ROOT = phase5.ROOT
FROZEN_CODE = "a7c18cd8f1569f541e8bb7eb41c4ebe874433a08a9d3447ca229597c716e8a11"
BROKEN = {"status": "bad_op", "reason": "fake", "slew_V_per_us": math.nan}
OTHERS = [c for c in EVERY if c not in HARD]


def setUpModule():
    warnings.filterwarnings("ignore", module="botorch|gpytorch|linear_operator|torch")
    torch.set_num_threads(bc.THREADS)


def session(change=lambda d, c: {}, sheet="medium", budget=None):
    sim = FakeSim(change)
    s = Session(sheet, FakeSuggester(), lambda: 3600.0, simulate=sim, budget=budget, uses_surrogate=False, keep_going=True)
    return s, sim


def usable(sims):
    """A budget that leaves the search this many simulations on a screened sheet."""
    return {"sims": sims + 70, "rounds": 10, "full_checks": 8}


def by_order(f):
    """change(design, condition) from f(number of the design in the run, 1 = first; condition)."""
    seen = {}
    return lambda d, c: f(seen.setdefault(tuple(sorted(d.items())), len(seen) + 1), c)


def smooth(d, c):
    """Made-up op-amp: every value depends smoothly on the knobs, and a little on the condition."""
    u = dv.coords([d])[0]
    return {"power_uW": 60 * math.exp(2.2 * u[8] + 0.8 * u[9]) * (1 + 0.001 * c), "gain_dB": 55 + 20 * u[1] + 8 * u[3] - 4 * u[8],
            "gbw_MHz": 8 * math.exp(2 * u[8] + u[0] - 1.5 * u[10]), "pm_deg": 50 + 25 * u[10] + 12 * u[9] - 0.02 * c}


class Quick(Proposer):
    """Random untried designs in the region instead of the models, so that a whole run takes seconds."""

    def __init__(self, seed=1):
        super().__init__(seed, "A")
        self.rng, self.calls = np.random.default_rng(seed), []

    def propose(self, data, size, tried):
        c = data.centre()
        self.calls.append((c.id, size))
        while True:
            d = at_coords(np.clip(c.u + size * (self.rng.random(12) - 0.5), 0, 1))
            if dv.reject_reason(d) is None and tuple(d.values()) not in tried:
                return d, {}


def order(s):
    return [d["sizes"] for d in s.designs.values()]


def stream(seed, n):
    """Random search's first n designs, rounded as the Session does."""
    rng = np.random.default_rng(seed)
    return [tidy(random12.draw(rng)[0]) for _ in range(n)]


def results(conds=HARD, sizes=None, **change):
    return [{"status": "ok", **GOOD, **change} for _ in conds]


def filled(*changes, sheet="medium"):
    """A Data with one design per change (a dict of values, or BROKEN)."""
    data = Data(sheet, screened=sheet != "easy")
    for i, (change, d) in enumerate(zip(changes, stream(3, len(changes))), 1):
        data.add(i, d, results(**change))
    return data


class TestCaps(unittest.TestCase):                                                          # 8.1
    def test_simulation_cap(self):
        s, sim = session(BAD_GAIN)
        why, _ = search(s, np.random.default_rng(51), Quick())
        self.assertEqual((why, s.sims, s.full_checks, len(s.designs)), ("simulation cap", 830, 0, 166))
        self.assertEqual(set(sim.ran), set(HARD))

    def test_easy_cap(self):
        s, _ = session(sheet="easy")
        why, _ = search(s, np.random.default_rng(51), Quick())
        self.assertEqual((why, s.sims, s.full_checks), ("simulation cap", 54, 0))

    def test_full_check_cap(self):
        s, _ = session(by_order(lambda n, c: {"power_uW": 250.0 - n}))
        why, _ = search(s, np.random.default_rng(51), Quick())
        self.assertEqual((why, s.full_checks), ("no full checks left", 10))

    def timed(self, sim_s, propose_s, change):
        now, started = [0.0], []
        fake = FakeSim(change)

        def sim(sizes, conds, analyses=None):
            started.append(3600.0 - now[0])
            now[0] += sim_s
            return fake(sizes, conds, analyses)

        class Slow(Quick):
            def propose(self, *a):
                now[0] += propose_s
                return super().propose(*a)
        s = Session("medium", FakeSuggester(), lambda: 3600.0 - now[0], simulate=sim, uses_surrogate=False, keep_going=True)
        why, _ = search(s, np.random.default_rng(51), Slow(), clock=lambda: now[0], deadline=3600.0)
        return why, s, started

    def test_time_cap_keeps_the_last_3_minutes(self):
        # slow simulations; slow fitting (time runs out between fit and simulation); full checks when time runs out
        for sim_s, propose_s, change in ((50, 0, BAD_GAIN), (1, 170, BAD_GAIN), (107, 0, by_order(lambda n, c: {"power_uW": 250.0 + n / 9}))):
            why, s, started = self.timed(sim_s, propose_s, change)
            self.assertEqual(why, "time cap")
            self.assertLess(s.sims, 830)
            self.assertGreaterEqual(min(started), cfg.CLOSING_S)


class TestCrash(unittest.TestCase):                                                         # 8.2
    def crash(self, n, exc, change=lambda d, c: {}):
        fake, calls = FakeSim(change), itertools.count(1)

        def sim(*a, **k):
            if next(calls) == n:
                raise exc
            return fake(*a, **k)
        return Session("medium", FakeSuggester(), lambda: 3600.0, simulate=sim, uses_surrogate=False, keep_going=True)

    def test_a_pass_is_kept(self):
        for exc, why in ((RuntimeError("x"), "error: RuntimeError"), (KeyboardInterrupt(), "stopped by the user")):
            s, log = self.crash(12, exc), []                  # 8 designs, a full check (PASS), then a crash
            got, _ = search(s, np.random.default_rng(51), Quick(), log=log.append)
            self.assertEqual((got, log[-1]), (why, {"event": "crash", "detail": why}))
            self.assertEqual(finish(s, got)["verdict"], "PASS")

    def test_a_crash_in_the_models_keeps_it_too(self):
        s, q = session()[0], Quick()
        q.propose = mock.Mock(side_effect=ValueError("x"))
        self.assertEqual(search(s, np.random.default_rng(51), q)[0], "error: ValueError")
        self.assertEqual(finish(s, "error: ValueError")["verdict"], "PASS")

    def test_without_a_pass_the_error_is_raised(self):
        for exc in (RuntimeError("x"), KeyboardInterrupt()):
            with self.assertRaises(type(exc)):
                search(self.crash(12, exc, BAD_GAIN), np.random.default_rng(51), Quick())

    def test_20_tool_errors_in_a_row_stop_the_run(self):
        s, _ = session(BAD_GAIN)
        q, bad = Quick(), {**stream(1, 1)[0], "Cc": 99.0}
        q.propose = lambda *a: (bad, {})
        self.assertEqual(search(s, np.random.default_rng(51), q)[0], "error: 20 tool errors in a row")
        self.assertEqual(s.sims, 24 * 5)


class TestSeedsAndStart(unittest.TestCase):                                                 # 8.3, 8.4
    def run_real(self, seed, sheet="medium", sims=150):
        s, _ = session(smooth, sheet, usable(sims) if sheet != "easy" else {"sims": sims + 6, "rounds": 10, "full_checks": 8})
        with mock.patch.object(bc, "N_CANDIDATES", 40):
            search(s, np.random.default_rng(seed), Proposer(seed, "A"))
        return order(s)

    def test_same_seed_same_run(self):
        one = self.run_real(51)
        self.assertEqual(len(one), 30)
        torch.rand(7), np.random.rand(3)                       # what ran before must not matter
        self.assertEqual(one, self.run_real(51))
        self.assertNotEqual(one[:24], self.run_real(52, sims=125)[:24])

    def test_the_seed_reaches_sobol_and_the_sampling(self):
        data = filled(*({"power_uW": 100.0 + 7 * i} for i in range(6)))
        picks = lambda seed: Proposer(seed, "A").candidates(data.centre().u, 0.8, [])[:5]
        with mock.patch.object(bc, "N_CANDIDATES", 5):
            self.assertEqual(picks(51), picks(51))
            self.assertNotEqual(picks(51), picks(52))
        Proposer(51, "A")
        a = torch.rand(4)
        Proposer(51, "A")
        self.assertTrue(torch.equal(a, torch.rand(4)))

    def test_starting_designs_are_random_searchs_first(self):
        for sheet, n in (("medium", 24), ("easy", 12)):
            s, _ = session(BAD_GAIN, sheet)
            random12.search(s, np.random.default_rng(53))
            theirs = order(s)
            s, _ = session(BAD_GAIN, sheet)
            search(s, np.random.default_rng(53), Quick())
            self.assertEqual(order(s)[:n], theirs[:n])
            self.assertNotEqual(order(s)[n], theirs[n])        # and no more than that


class TestData(unittest.TestCase):
    def test_constraint_values(self):
        data = filled({"pm_deg": 61.0, "power_uW": 330.0, "gbw_MHz": 30.0})
        c = dict(zip(data.keys, data.constraints(data.rows[0])))
        self.assertAlmostEqual(c["pm_deg"], 1.5 / 60)          # 62.5 in the top part, the sheet's 60 below
        self.assertAlmostEqual(c["power_uW"], 0.1)
        self.assertAlmostEqual(c["gbw_MHz"], -0.5)
        self.assertEqual(set(data.keys), set(GOOD))            # every limit, power included
        easy = filled({"pm_deg": 61.0}, sheet="easy")
        self.assertAlmostEqual(dict(zip(easy.keys, easy.constraints(easy.rows[0])))["pm_deg"], -1 / 60)

    def test_worst_over_the_conditions(self):
        data = Data("medium", True)
        rs = results()
        rs[1].update(gain_dB=66.0, power_uW=250.0)
        rs[3].update(gain_dB=90.0, power_uW=10.0)
        self.assertEqual({k: data.worst(rs)[k] for k in ("gain_dB", "power_uW")}, {"gain_dB": 66.0, "power_uW": 250.0})
        rs[4]["status"] = "fail"
        self.assertIsNone(data.worst(rs))

    def test_targets_are_minus_log_power_and_bilog(self):
        _, Y = (data := filled({"power_uW": 100.0}, {"power_uW": 600.0})).targets()
        np.testing.assert_allclose(Y[:, 0], [-math.log(100), -math.log(600)])
        np.testing.assert_allclose(Y[:, 1 + data.keys.index("power_uW")], [-math.log(1 + 2 / 3), math.log(2)])
        np.testing.assert_allclose(bilog(np.array([-3.0, 0.0, 3.0])), [-math.log(4), 0, math.log(4)])

    def test_total_miss_is_summed_before_bilog(self):                                       # 12.2
        one, two = {"power_uW": 300 * 2.5}, {"gain_dB": 65 * 0.3, "gbw_MHz": 20 * 0.3}      # misses 1.5 | 0.7 + 0.7
        data = filled(one, two)
        self.assertAlmostEqual(data.miss(data.rows[0]), 1.5)
        self.assertAlmostEqual(data.miss(data.rows[1]), 1.4)
        self.assertLess(math.log(2.5), 2 * math.log(1.7))      # after bilog the order would be the other way round
        self.assertEqual(data.centre().id, 2)

    def test_success(self):
        data = filled({"gain_dB": 50.0}, {"gain_dB": 55.0}, {}, {"power_uW": 199.9}, {"power_uW": 199.8}, {"power_uW": 9.0, "gain_dB": 50.0}, BROKEN)
        far, near, ok, tiny, less, cheap_fail, broken = data.rows
        got = lambda row, centre: data.success(row, centre)
        self.assertTrue(got(near, far) and got(ok, far) and got(less, ok))      # smaller miss; first to meet; 0.1% less
        self.assertFalse(got(far, near) or got(far, far) or got(tiny, ok) or got(ok, ok))
        self.assertFalse(got(cheap_fail, ok) or got(broken, far) or got(broken, ok))


class TestLowerPower(unittest.TestCase):                                                    # 8.5
    def test_centre_is_the_cheapest_that_passes(self):
        data = filled({"power_uW": 220.0}, {"power_uW": 120.0}, {"power_uW": 180.0}, {"power_uW": 50.0, "gain_dB": 60.0})
        self.assertEqual(data.centre().id, 2)

    def test_the_sampler_prefers_lower_power(self):
        data = Data("medium", True)
        for i, d in enumerate(stream(5, 40), 1):               # every design passes; only the power differs
            data.add(i, d, results(power_uW=60 * math.exp(1.5 * dv.coords([d])[0][8])))
        rows = sorted(data.rows, key=lambda r: r.worst["power_uW"])
        torch.manual_seed(0)
        m = Models()
        m.fit(*data.targets())
        U = np.array([rows[-3].u, rows[2].u])                  # high power first, then low
        self.assertEqual([m.choose(U) for _ in range(10)], [1] * 10)

    def test_the_sampler_avoids_a_cheaper_design_that_fails(self):
        data = Data("medium", True)
        for i, d in enumerate(stream(5, 40), 1):               # low power comes with too little gain
            x = dv.coords([d])[0][8]
            data.add(i, d, results(power_uW=60 * math.exp(1.5 * x), gain_dB=50 + 40 * x))
        rows = sorted(data.rows, key=lambda r: r.worst["power_uW"])
        torch.manual_seed(0)
        m = Models()
        m.fit(*data.targets())
        U = np.array([rows[0].u, rows[-1].u])
        self.assertEqual([m.choose(U) for _ in range(10)], [1] * 10)


class TestCandidates(unittest.TestCase):                                                    # 8.6
    def test_rounded_new_buildable_and_inside(self):
        c = dv.coords(stream(3, 1))[0]
        with mock.patch.object(bc, "N_CANDIDATES", 60):
            got = Proposer(1, "A").candidates(c, 0.2, [])
            keys = [tuple(d.values()) for d in got]
            self.assertEqual((len(got), len(set(keys))), (60, 60))
            for d in got:
                self.assertEqual(d, tidy(d))
                self.assertIsNone(dv.reject_reason(d))
            U = dv.coords(got)
            self.assertLess(np.abs(U - c).max(), 0.101)
            self.assertTrue((np.abs(U - c).max(0) > 0.05).all())                 # every knob moves
            again = Proposer(1, "A").candidates(c, 0.2, keys[:40])               # the same Sobol points
            self.assertFalse({tuple(d.values()) for d in again} & set(keys[:40]))
            self.assertEqual(len(again), 60)                                     # filled up by further draws

    def test_a_tried_design_is_never_simulated_again(self):
        """The candidates are the same 12 rounded designs at every step: each may be chosen once, then random ones."""
        s, sim = session(BAD_GAIN, budget=usable(5 * (24 + 16)))
        few = [dict(d) for d in stream(9, 12)]
        # Sobol "draws" that all round to these designs, a little off each time
        noise = np.random.default_rng(0)
        fake = mock.Mock()
        fake.draw = lambda n, dtype: torch.tensor(dv.coords(few) + 1e-7 * noise.random((12, 12)) * ([1.0] * 11 + [0.0]))   # Rz = 0 stays 0
        p = Proposer(1, "A")
        p.sobol = fake
        real, steps = Proposer.propose.__get__(p), itertools.count(1)

        def propose(*a):                                       # repeats are free: without this a broken rule would hang
            self.assertLessEqual(next(steps), 16, "a tried design was proposed again")
            return real(*a)
        p.propose = propose
        # a region of size 2 is the whole box around any centre; it must not shrink here
        with mock.patch.object(bc, "SIZE_START", 2.0), mock.patch.object(bc, "SIZE_MAX", 2.0), mock.patch.object(bc, "FAILURES", 99):
            why, _ = search(s, np.random.default_rng(51), p)
        self.assertEqual(why, "simulation cap")
        self.assertEqual(len(s.designs), 40)                                     # 40 screens = 40 different designs
        self.assertEqual(len(sim.ran), 200)
        chosen = order(s)[24:]
        self.assertCountEqual([tuple(d.values()) for d in chosen[:12]], [tuple(tidy(d).values()) for d in few])
        self.assertEqual(chosen[12:], stream(51, 28)[24:])                       # none remain: random untried designs


class TestBroken(unittest.TestCase):                                                        # 8.7, 8.8
    def test_values_follow_the_worst_valid_design(self):
        data = filled({"power_uW": 150.0}, BROKEN)
        _, Y = data.targets()
        np.testing.assert_allclose(Y[1, 1:], math.log(2))      # at least 1.0, before bilog
        self.assertAlmostEqual(Y[1, 0], -math.log(150))
        data.add(3, stream(3, 3)[2], results(power_uW=900.0))  # power 200% over the limit
        _, Y = data.targets()
        self.assertAlmostEqual(Y[1, 0], -math.log(900))
        c = dict(zip(data.keys, Y[1, 1:]))
        self.assertAlmostEqual(c["power_uW"], math.log(3))
        self.assertAlmostEqual(c["gain_dB"], math.log(2))

    def test_a_broken_design_is_never_the_centre(self):
        data = filled(BROKEN, {"gain_dB": 1.0, "power_uW": 900.0})
        self.assertEqual(data.centre().id, 2)
        self.assertIsNone(filled(BROKEN, BROKEN).centre())

    def test_no_valid_design_no_fitting_then_one_is_enough(self):
        s, _ = session(by_order(lambda n, c: {} if n == 30 else BROKEN), budget=usable(5 * 33))
        fits, real = [], bm.Models.fit
        with mock.patch.object(bc, "N_CANDIDATES", 40), \
                mock.patch.object(bm.Models, "fit", lambda m, X, Y: fits.append(len(X)) or real(m, X, Y)):
            _, done = search(s, np.random.default_rng(51), Proposer(51, "A"))
        self.assertEqual(order(s)[:30], stream(51, 30))        # the same random stream until one is valid
        self.assertEqual(fits, [30, 31, 32])                   # nothing fitted before; then with one valid design
        self.assertEqual((len(s.designs), done.region.failures), (33, 3))    # the random designs were not failures

    def test_a_full_check_breaks_the_only_valid_design(self):
        """Jose, 2026-12-22: back to "no valid design yet", before any fit (24) and with fitted models (25)."""
        for only in (24, 25):
            def change(n, c):
                if n == only:
                    return BROKEN if c == OTHERS[0] else {}
                return {"gain_dB": 60.0} if n >= 36 else BROKEN
            s, _ = session(by_order(change), budget=usable(5 * 38 + 40))
            asked, real, log = [], Proposer.propose, []
            with mock.patch.object(bc, "N_CANDIDATES", 40), \
                    mock.patch.object(Proposer, "propose", lambda p, *a: asked.append(len(s.designs) + 1) or real(p, *a)):
                why, done = search(s, np.random.default_rng(51), Proposer(51, "A"), log=log.append)
            self.assertEqual((why, s.full_checks, s.passes), ("simulation cap", 1, []))
            checked = 24 if only == 24 else 32                 # the end of its group of 8
            self.assertEqual(asked, list(range(only + 1, checked + 1)) + [37, 38])
            random = [d for n, d in enumerate(order(s), 1) if n not in asked]
            self.assertEqual(random, stream(51, len(random)))  # one stream, continued
            self.assertEqual(done.data.limit, done.data.screen)
            self.assertEqual(done.data.centre().worst["gain_dB"], 60.0)
            self.assertIn([only], [e["broken"] for e in log if e["event"] == "limits"])


class TestLimitMoves(unittest.TestCase):                                                    # 8.9
    def test_pm_moves_from_the_sheets_limit_and_never_below_the_screen(self):
        for gap, limit in ((1.5, 62.5), (4.0, 64.0)):
            data = filled({"pm_deg": 59.9 + gap})
            failed = data.full_check(1, results(EVERY, pm_deg=59.9))
            self.assertEqual(failed, {"pm_deg"})
            data.move(failed)
            self.assertAlmostEqual(data.limit["pm_deg"], limit)
            self.assertEqual({k: v for k, v in data.limit.items() if k != "pm_deg"}, {k: v for k, v in data.screen.items() if k != "pm_deg"})

    def test_the_largest_gap_of_the_run_counts_and_only_failed_specs_move(self):
        data = filled({"power_uW": 280.0, "gain_dB": 75.0}, {"power_uW": 295.0})
        self.assertEqual(data.full_check(1, results(EVERY, power_uW=299.0, gain_dB=70.0)), set())   # passes: gaps 19 and 5
        self.assertEqual(data.move(set()), {})
        self.assertEqual(data.move(data.full_check(2, results(EVERY, power_uW=301.0))), {"power_uW": 281.0})   # 19, not 6
        self.assertEqual(data.limit["gain_dB"], 65.0)
        c = dict(zip(data.keys, data.constraints(data.rows[1])))
        self.assertAlmostEqual(c["power_uW"], 14 / 300)        # the moved limit only in the top part

    def test_every_earlier_design_is_recomputed_and_the_centre_picked_again(self):
        data = filled({"pm_deg": 63.0, "power_uW": 100.0}, {"pm_deg": 63.5, "power_uW": 110.0}, {"power_uW": 150.0}, {"pm_deg": 50.0})
        j, before = 1 + data.keys.index("pm_deg"), data.targets()[1]
        self.assertEqual(data.centre().id, 1)
        data.move(data.full_check(1, results(EVERY, pm_deg=59.0)))
        after = data.targets()[1]
        np.testing.assert_allclose(after[:, j], bilog((64.0 - np.array([63.0, 63.5, 70.0, 50.0])) / 60))
        self.assertTrue((after[:, j] != before[:, j]).all())
        self.assertEqual(data.centre().id, 3)

    def test_a_broken_full_check_moves_nothing(self):                                       # 12.3
        data = filled({"power_uW": 100.0}, {"power_uW": 150.0})
        bad = results(EVERY)
        bad[7].update(status="bad_op", gain_dB=-40.0)         # every number is there, but meaningless
        bad[9].update(pm_deg=40.0)                             # a real failure at an "ok" condition
        failed = data.full_check(1, bad)
        self.assertEqual((failed, data.move(failed)), (set(), {}))
        self.assertEqual((data.limit, set(data.gap.values())), (data.screen, {0.0}))
        self.assertTrue(data.rows[0].broken)
        self.assertEqual(data.centre().id, 2)

    def test_in_the_search(self):
        """Design 3 of the first group fails its full check on PM by a gap of 4 (63 -> 59)."""
        def change(n, c):
            if n == 3:
                return {"power_uW": 100.0, "pm_deg": 63.0 if c in HARD else 59.0}
            return {"power_uW": 200.0 - n, "pm_deg": 63.8} if n in (4, 9) else {"gain_dB": 50.0 + n}
        s, _ = session(by_order(change))
        run, log = Search(s, np.random.default_rng(51), Quick(), log=lambda e: log.append(e)), []
        designs = stream(51, 16)
        for d in designs[:7]:
            run.step(d)
        self.assertEqual((s.full_checks, run.data.centre().id), (0, 3))
        run.region.size, run.region.successes, run.region.failures, run.proposer.stale = 0.4, 2, 0, False
        run.step(designs[7])                                   # the group ends: 3 fails, 4 passes
        self.assertEqual((s.full_checks, [p["design_id"] for p in s.passes]), (2, [4]))
        self.assertAlmostEqual(run.data.limit["pm_deg"], 64.0)
        self.assertEqual((run.region.size, run.region.successes, run.region.failures), (0.4, 2, 0))
        self.assertTrue(run.proposer.stale)                    # refit before the next choice, at every level
        # 63.8 no longer meets BO's limit, but the screen still uses the frozen one
        self.assertFalse(run.data.meets(run.data.rows[3]))
        run.step(designs[8])
        self.assertTrue(s.screen_ok(9))
        self.assertIn(9, run.waiting())

    def test_limits_move_after_all_checks_of_the_group(self):
        s, _ = session(by_order(lambda n, c: {"power_uW": 100.0 + n, "pm_deg": 63.0 if c in HARD else 60.5 - n}))
        run = Search(s, np.random.default_rng(51), Quick())
        seen, real = [], s.simulate
        s.simulate = lambda a: seen.append((len(a["conditions"]), run.data.limit["pm_deg"])) or real(a)
        for d in stream(51, 8):
            run.step(d)
        self.assertEqual([x for x in seen if x[0]], [(45, 62.5)] * 8)
        self.assertAlmostEqual(run.data.limit["pm_deg"], 60 + 63 - 52.5)         # the largest gap, not the last or first


class TestRegion(unittest.TestCase):                                                        # 8.10
    def test_grow_shrink_and_limits(self):
        r = Region()
        self.assertEqual(r.size, 0.8)
        for ok in (True, True, False, True, True):
            r.update(ok)
        self.assertEqual(r.size, 0.8)                          # 3 in a row are needed
        r.update(True)
        self.assertEqual((r.size, r.successes), (1.6, 0))
        for _ in range(3):
            r.update(True)
        self.assertEqual(r.size, 1.6)                          # the maximum
        for _ in range(11):
            r.update(False)
        r.update(True)
        for _ in range(11):
            r.update(False)
        self.assertEqual(r.size, 1.6)
        r.update(False)
        self.assertEqual((r.size, r.failures), (0.8, 0))
        below = [r.update(False) for _ in range(84)]
        self.assertEqual(below.index(True), 83)                # 0.8 / 2^7 < 0.5^7 <= 0.8 / 2^6

    def test_restart_uses_only_designs_since(self):
        s, _ = session(by_order(lambda n, c: {"gain_dB": 60.0 - n / 10}))        # never better than the first
        q, log, targets = Quick(), [], []
        q.propose = lambda data, size, tried, real=q.propose: targets.append(len(data.targets()[0])) or real(data, size, tried)
        why, run = search(s, np.random.default_rng(51), q, log=log.append)
        n = 24 + 84
        self.assertEqual([e["sims"] for e in log if e["event"] == "restart"], [5 * n])
        self.assertEqual([size for _, size in q.calls[:84]], [0.8 / 2 ** (i // 12) for i in range(84)])
        self.assertEqual(q.calls[84], (n + 1, 0.8))            # the best since the restart, not design 1
        self.assertEqual({c for c, _ in q.calls[:84]}, {1})
        self.assertEqual(targets, list(range(24, 24 + 84)) + list(range(24, 166 - n)))
        self.assertEqual(order(s)[n:n + 24], stream(51, 48)[24:])                # the same random stream, continued
        self.assertEqual((run.restarts, len(s.designs)), (1, 166))

    def test_a_restart_resets_the_models_but_not_the_limits(self):
        s, _ = session(BAD_GAIN)
        run = Search(s, np.random.default_rng(51), Proposer(51, "C"))
        run.data.limit["pm_deg"] = 64.0
        run.proposer.models.good, run.proposer.stale, run.region.size = ["fitted"], False, 0.01
        run.restart()
        self.assertEqual((run.proposer.models.good, run.proposer.stale, run.region.size, run.to_start), ([], True, 0.8, 24))
        self.assertEqual(run.data.limit["pm_deg"], 64.0)

    def test_one_design_restarts_the_region_and_ends_a_group(self):
        """Design 28 is a success and a PASS (100 uW). The next 84 are failures, so 112 = 14 x 8 triggers the restart
        and ends its group. 110 and 112 pass the screen and are less than 0.1% cheaper than 28: failures for the region,
        but worth a full check. 112 fails that check on PM by a gap of 4, passes it, or breaks in it."""
        for case, last in (("fails", {"pm_deg": 59.0}), ("passes", {}), ("breaks", BROKEN)):
            with self.subTest(case):
                def change(n, c):
                    if n == 112:
                        return {"power_uW": 99.93, "pm_deg": 63.0, **(last if c == OTHERS[0] else {})}
                    return {"power_uW": {28: 100.0, 110: 99.96}[n]} if n in (28, 110) else {"gain_dB": 50.0 + (n > 112) * n / 100}
                s, _ = session(by_order(change))
                q, log, asked, fits, after = Quick(), [], [], [], []
                q.every = 8                                    # level C: only the restart or a limit move makes a refit due
                quick, simulate, checks = q.propose, s.simulate, Search.full_checks

                def propose(data, size, tried):                # the real models at the first step and after the restart
                    if len(s.designs) == 24:
                        q.learn(data)
                    if len(s.designs) <= 112:
                        return quick(data, size, tried)
                    d, note = Proposer.propose(q, data, size, tried)
                    fits.append((len(s.designs), note["fitted"], len(q.models.Y), data.centre().id))
                    return d, note

                def full_checks(run):
                    checks(run)
                    if len(s.designs) == 112:
                        after.append((run.region.size, run.region.successes, run.region.failures, run.to_start, list(run.group),
                                      run.data.active(), run.proposer.stale))
                q.propose = propose
                s.simulate = lambda a: (asked.append((len(s.designs), s.ids[tuple(a[k] for k in KNOBS)])) if a["conditions"] else None) or simulate(a)
                with mock.patch.object(bc, "N_CANDIDATES", 40), mock.patch.object(Search, "full_checks", full_checks):
                    why, run = search(s, np.random.default_rng(51), q, log=log.append)
                self.assertEqual((why, run.restarts), ("simulation cap", 1))
                self.assertEqual([e["sims"] for e in log if e["event"] == "restart"], [5 * 112 + 40])     # before the checks
                self.assertEqual(asked, [(32, 28), (112, 112), (112, 110)])      # the old group is still checked, cheapest first
                self.assertEqual([p["design_id"] for p in s.passes], [28, 112] if case == "passes" else [28, 110])
                self.assertEqual(after, [(0.8, 0, 0, 24, [], [], True)])         # the checks leave the new region alone
                self.assertAlmostEqual(run.data.limit["pm_deg"], 64.0 if case == "fails" else 62.5)
                self.assertEqual([e["broken"] for e in log if e["event"] == "limits"], {"fails": [[]], "passes": [], "breaks": [[112]]}[case])
                start = order(s)[112:136]                      # 24 new starting designs, from the same stream
                self.assertEqual(start, stream(51, 48)[24:])
                self.assertEqual(fits[0], (136, True, 24, 136))                  # refit on them alone; none of the old designs
                self.assertTrue(all(centre > 112 for *_, centre in fits))
                self.assertGreater(len(fits), 3)


class TestFullChecks(unittest.TestCase):                                                    # 8.11, 8.12
    def checks(self, s):
        """[(designs known, simulations used, design)] at every request for a full check."""
        out, real = [], s.simulate

        def simulate(a):
            if a["conditions"]:
                out.append((len(s.designs), s.sims, s.ids[tuple(a[k] for k in KNOBS)]))
            return real(a)
        s.simulate = simulate
        return out

    def test_groups_of_8_cheapest_first(self):
        power = {2: 180.0, 5: 150.0, 7: 170.0, 12: 140.0}
        s, _ = session(by_order(lambda n, c: {"power_uW": power[n], "gain_dB": 70.0 if c in HARD else 64.0} if n in power else {"gain_dB": 50.0}),
                       budget=usable(5 * 26 + 160))
        asked = self.checks(s)
        search(s, np.random.default_rng(51), Quick())
        self.assertEqual([(n, i) for n, _, i in asked], [(8, 5), (8, 7), (8, 2), (16, 12)])

    def test_a_group_closes_early_to_keep_room_for_a_waiting_check(self):
        s, _ = session(by_order(lambda n, c: {} if n == 9 else {"gain_dB": 50.0}), budget=usable(94))
        asked = self.checks(s)
        search(s, np.random.default_rng(51), Quick())
        self.assertEqual(asked, [(10, 50, 9)])                 # 44 left: one more design would leave 39
        self.assertEqual([p["design_id"] for p in s.passes], [9])
        s, _ = session(BAD_GAIN, budget=usable(94))            # nothing waiting: no reason to close
        run = Search(s, np.random.default_rng(51), Quick())
        for d in stream(51, 14):
            run.step(d)
        self.assertEqual(len(run.group), 6)

    def test_after_a_pre_check_refusal(self):
        def change(n, c):
            power = {1: 200.0, 9: 190.0, 10: 195.0}.get(n)
            if power is None:
                return {"gain_dB": 50.0}
            return {"power_uW": 250.0 if n == 9 and c == 38 else power}
        s, _ = session(by_order(change), budget=usable(400))
        asked = self.checks(s)
        run = Search(s, np.random.default_rng(51), Quick())
        for d in stream(51, 15):
            run.step(d)
        run.region.failures = 5
        run.step(stream(51, 16)[15])
        self.assertEqual([i for *_, i in asked], [1, 9, 10])   # 9 is refused, 10 is next
        self.assertEqual(asked[2][1] - asked[1][1], 2)         # the 2 pre-check simulations count
        self.assertEqual((s.full_checks, s.refused["pre_check_power_too_high"]), (2, 1))
        self.assertEqual((run.data.centre().id, run.data.rows[8].worst["power_uW"]), (9, 190.0))   # keeps its values
        self.assertEqual((run.data.limit, run.region.failures), (run.data.screen, 5))
        for d in stream(51, 32)[16:]:
            run.step(d)
        self.assertEqual([i for *_, i in asked].count(9), 1)   # never sent again


class TestRefit(unittest.TestCase):
    def run_level(self, level, sims=5 * 41, change=smooth):
        s, _ = session(change, budget=usable(sims))
        sizes, fits, real, extend = [], [], bm.Models.fit, bm.Models.extend
        with mock.patch.object(bc, "N_CANDIDATES", 30), \
                mock.patch.object(bm.Models, "fit", lambda m, X, Y: fits.append(len(X)) or real(m, X, Y)), \
                mock.patch.object(bm.Models, "extend", lambda m, X, Y: extend(m, X, Y) or sizes.append(len(m.gps[0].train_targets))):
            search(s, np.random.default_rng(51), Proposer(51, level))
        return fits, sizes

    def test_levels(self):
        bad = lambda d, c: {**smooth(d, c), "swing_V": 1.0}    # nothing passes the screen: no limit moves
        self.assertEqual(self.run_level("A", 5 * 28, bad)[0], [24, 25, 26, 27])
        self.assertEqual(self.run_level("B", 5 * 34, bad), ([24, 28, 32], [25, 26, 27, 29, 30, 31, 33]))
        self.assertEqual(self.run_level("C", 5 * 34, bad), ([24, 32], [25, 26, 27, 28, 29, 30, 31, 33]))

    def test_a_limit_move_forces_a_refit(self):
        def change(n, c):                                      # the first fit is at 27, so level C is due again at 35
            if n < 27:
                return BROKEN
            return {"pm_deg": 70.0 if c in HARD else 50.0} if n == 27 else {"gain_dB": 50.0 + n % 5, "power_uW": 200.0 + n}
        fits, _ = self.run_level("C", 5 * 34 + 40, by_order(change))
        self.assertEqual(fits, [27, 32])                       # 27 fails its full check when the group ends, at 32

    def test_a_full_check_that_breaks_a_design_forces_a_refit(self):
        """However it breaks: a bad status, or status "ok" with a value that is missing or not finite. Level B: the first
        fit is at 27, so it is due at 31 and 35; the group ends at 32."""
        for name, bad in (("status", BROKEN), ("nan", {"gain_dB": math.nan}), ("inf", {"gain_dB": math.inf})):
            with self.subTest(name):
                def change(n, c):
                    if n < 27:
                        return BROKEN
                    return (bad if c == OTHERS[0] else {}) if n == 27 else {"gain_dB": 50.0 + n % 5, "power_uW": 200.0 + n}
                fits, _ = self.run_level("B", 5 * 37 + 40, by_order(change))
                self.assertEqual(fits, [27, 31, 32, 36])

    def test_extend_keeps_settings_and_standardization(self):
        data = filled(*({"power_uW": 100.0 + 9 * i, "gain_dB": 60.0 + i} for i in range(12)))
        X, Y = data.targets()
        m = Models()
        m.fit(X[:10], Y[:10])
        before = {k: v.clone() for k, v in m.gps[0].state_dict().items()}
        changed = Y.copy()
        changed[:10] += 5.0                                    # values of designs already in the models are not redone
        m.extend(X, changed)
        for k, v in m.gps[0].state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)
        self.assertEqual(len(m.gps[0].train_targets), 12)
        with torch.no_grad():
            at = m.gps[0].posterior(torch.tensor(X[[2, 11]])).mean[:, 0].numpy()
        np.testing.assert_allclose(at, [Y[2, 0], changed[11, 0]], atol=0.05)

    def test_a_failed_fit_keeps_the_last_good_settings(self):                               # 12.1
        data = filled(*({"power_uW": 100.0 + 9 * i, "gain_dB": 60.0 + i} for i in range(12)))
        X, Y = data.targets()
        m = Models()
        real, scale = bm.fit_gpytorch_mll, lambda gp: gp.covar_module.base_kernel.lengthscale.detach().numpy().copy()
        fail = mock.Mock(side_effect=ModelFittingError("x"))
        with mock.patch.object(bm, "fit_gpytorch_mll", fail):
            self.assertEqual(m.fit(X[:10], Y[:10]), list(range(9)))
        start = scale(m.gps[0])                                # never fitted: BoTorch's starting values
        np.testing.assert_allclose(start, scale(bm._new(torch.tensor(X), torch.tensor(Y[:, :1]))))
        self.assertEqual(m.fit(X[:10], Y[:10]), [])
        good = scale(m.gps[0])
        self.assertFalse(np.allclose(good, start))
        first = iter([True])
        one = lambda mll: fail() if next(first, False) else real(mll)
        with mock.patch.object(bm, "fit_gpytorch_mll", one):
            self.assertEqual(m.fit(X, Y), [0])                 # only power's model fails
        np.testing.assert_allclose(scale(m.gps[0]), good)
        self.assertEqual((len(m.gps[0].train_targets), m.failed_fits), (12, 10))
        self.assertIn(m.choose(X), range(12))


class TestStoredData(unittest.TestCase):                                                    # 8.13
    CHILD = r'''
import json, os, sys
phase, seen = ["import"], []
def hook(event, args):
    if event in ("open", "os.listdir", "os.scandir", "subprocess.Popen", "os.posix_spawn"):
        what = args[0]
        if isinstance(what, bytes):
            what = os.fsdecode(what)
        seen.append((phase[0], event, os.path.realpath(what) if isinstance(what, (str, os.PathLike)) else str(what)))
sys.addaudithook(hook)
from unittest import mock
from bench import phase5
from bench.record import report_columns
from bo import config as bc, run
from tests import test_bo
out = sys.argv[1]
phase5.OUT, bc.OUT_REHEARSAL, bc.N_CANDIDATES = os.path.join(out, "phase5"), os.path.join(out, "bo"), 40
session = test_bo.session(test_bo.smooth, budget=test_bo.usable(5 * 30 + 40))[0]
asked = []
class Watched:                                                 # the surrogate's stand-in: every use is written down
    def __init__(self, inner):
        self.inner = inner
    def __getattr__(self, name):
        asked.append((phase[0], name))
        return getattr(self.inner, name)
session.suggester = Watched(session.suggester)
run.Session = lambda *a, **k: session
real_stamp, real_finish = run.stamp, run.finish
def stamp():
    phase[0] = "stamp"
    got = real_stamp()
    phase[0] = "search"
    return got
def finish(*a, **k):
    phase[0] = "after"
    return real_finish(*a, **k)
run.stamp, run.finish = stamp, finish
run.report_columns = lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)
run.main(["--sheet", "medium", "--seed", "71", "--rehearsal", "--refit", "A"])
phase[0] = "done"
session.suggester.optimistic(5, [], None)                      # shows that the watcher works
with open(os.path.join(out, "seen.json"), "w") as f:
    json.dump({"seen": seen, "asked": asked, "sims": session.sims}, f)
'''

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, "-c", cls.CHILD, d], cwd=ROOT, capture_output=True, text=True)
            if p.returncode:
                raise AssertionError(p.stderr[-3000:])
            with open(os.path.join(d, "seen.json")) as f:
                cls.got = json.load(f)
            cls.out = os.path.realpath(d)

    @staticmethod
    def forbidden(path):
        return any((path + os.sep).startswith(os.path.join(ROOT, x) + os.sep) for x in ("surrogate/data", "surrogate/data_v2", "results"))

    def test_no_stored_data_is_opened_before_the_search_ends(self):
        for phase in ("import", "search"):                     # reading at import would only hide it
            self.assertEqual([p for ph, _, p in self.got["seen"] if ph == phase and self.forbidden(p)], [], phase)
        self.assertEqual([p for ph, e, p in self.got["seen"] if ph == "search" and e in ("subprocess.Popen", "os.posix_spawn")], [])
        self.assertGreater(self.got["sims"], 24 * 5)           # the models did choose designs

    def test_the_surrogate_is_not_asked_before_the_search_ends(self):
        self.assertEqual([a for a in self.got["asked"] if a[0] not in ("after", "done")], [])
        self.assertIn(["done", "optimistic"], self.got["asked"])                 # the watcher does see a call

    def test_the_recorder_works(self):
        stamp = [p for ph, _, p in self.got["seen"] if ph == "stamp"]
        self.assertTrue(any(p.endswith("surrogate/data_v2/model_v2.joblib") and self.forbidden(p) for p in stamp))
        self.assertTrue(any(ph == "search" and p.startswith(self.out) and p.endswith("log.jsonl") for ph, _, p in self.got["seen"]))
        self.assertTrue(self.forbidden(os.path.join(ROOT, "surrogate/data/train.csv")) and self.forbidden(os.path.join(ROOT, "results")))

    def test_the_run_code_does_not_import_the_timing_replay(self):
        code = "import sys, bo.run; print([m for m in sys.modules if 'timing_replay' in m])"
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(p.stdout.strip(), "[]", p.stderr[-2000:])
        for name in sorted(os.listdir(os.path.join(ROOT, "bo"))):
            if name.endswith(".py") and name != "timing_replay.py":
                with open(os.path.join(ROOT, "bo", name)) as f:
                    self.assertNotIn("timing_replay", f.read(), name)


class TestMain(unittest.TestCase):                                                          # 8.14, 8.15
    def main_of(self, module, argv, d, extra=()):
        s, _ = session(smooth)
        first, held, real = [], [], s._simulate

        def sim(*a, **k):
            held.append(os.path.exists(os.path.join(d, ".running")))
            return real(*a, **k)
        s._simulate = sim
        stamp = module.stamp if module is bo_run else None
        with contextlib.ExitStack() as st:
            for m in (mock.patch.object(phase5, "OUT", d), mock.patch.object(random12, "OUT", os.path.join(d, "random12")),
                      mock.patch.object(bc, "OUT", os.path.join(d, "bo")), mock.patch.object(bc, "OUT_REHEARSAL", os.path.join(d, "reh")),
                      mock.patch.object(module, "Session", lambda *a, **k: s), mock.patch("builtins.print"),
                      mock.patch.object(module, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)), *extra):
                st.enter_context(m)
            if stamp:
                st.enter_context(mock.patch.object(module, "stamp", lambda: first.append(s.sims) or stamp()))
            module.main(argv)
        self.assertTrue(held and all(held))                    # the benchmark's lock is held while it simulates
        self.assertFalse(os.path.exists(os.path.join(d, ".running")))
        (path,) = [os.path.join(p, "summary.json") for p, _, f in os.walk(d) if "summary.json" in f]
        with open(path) as f, open(path.replace("summary.json", "log.jsonl")) as g:
            return path, json.load(f), [json.loads(x) for x in g], first

    def test_summary_stamp_and_lock(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            quick = mock.patch.object(bo_run, "Proposer", lambda seed, refit: Quick(seed))
            path, got, log, first = self.main_of(bo_run, ["--sheet", "medium", "--seed", "71", "--rehearsal", "--refit", "B"], a, [quick])
            _, theirs, _, _ = self.main_of(random12, ["--sheet", "medium", "--seed", "71"], b)
            self.assertTrue(path.startswith(os.path.join(a, "reh", "medium_seed71_")))
        self.assertEqual(set(got) - {"blocking", "meaning"} - {"bo"}, set(theirs) - {"blocking", "meaning"})
        self.assertEqual({k: type(v) for k, v in got["full_check_use"].items()}, {k: type(v) for k, v in theirs["full_check_use"].items()})
        self.assertEqual((got["method"], log[0]["method"], got["usd"], got["rounds"]), (bc.METHOD, "SCBO (BoTorch), added after the freeze", 0.0, 0))
        self.assertTrue(all("usd" in p and "minutes" in p for p in got["passes"]))
        self.assertEqual(got["bo"]["refit"], "B")
        self.assertEqual(first, [0])                           # stamped before the first simulation
        st = got["stamp"]
        self.assertEqual({k: v for k, v in st.items() if k in theirs["stamp"]}, theirs["stamp"])
        self.assertEqual((len(st["bo_sha256"]), st["bo_versions"]),
                         (64, {"botorch": "0.18.1", "gpytorch": "1.15.2", "linear_operator": "0.6.1", "torch": "2.15.0+cpu", "scipy": "1.18.1"}))
        self.assertIn("untracked_bo", st)

    def test_the_bo_hash_sees_changes_and_new_files_but_not_frozen_json(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "bo"))

            def write(name, text):
                with open(os.path.join(d, "bo", name), "w") as f:
                    f.write(text)
            git = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=d, check=True, capture_output=True)
            write("a.py", "1")
            git("init"), git("add", "bo/a.py")
            with mock.patch.object(phase5, "ROOT", d), mock.patch.object(bc, "FROZEN_FILE", os.path.join(d, "bo/frozen.json")):
                one = bo_run.bo_fingerprint()
                write("frozen.json", "[]")
                self.assertEqual(bo_run.bo_fingerprint(), one)
                write("b.py", "2")
                two = bo_run.bo_fingerprint()
                self.assertEqual((two[0] != one[0], two[1]), (True, ["bo/b.py"]))
                git("add", "bo/b.py")
                self.assertEqual(bo_run.bo_fingerprint(), (two[0], []))         # committing changes nothing
                write("a.py", "3")
                self.assertNotEqual(bo_run.bo_fingerprint()[0], two[0])

    def test_final_runs_need_the_freeze_and_rehearsals_seed_71(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(bc, "FROZEN_FILE", os.path.join(d, "frozen.json")), \
                contextlib.redirect_stderr(io.StringIO()):
            for argv in ("--seed 51", "--seed 51 --refit A", "--seed 71", "--seed 51 --rehearsal --refit A", "--seed 71 --rehearsal"):
                with self.assertRaises(SystemExit, msg=argv):
                    bo_run.parse(["--sheet", "easy", *argv.split()])
            with open(bc.FROZEN_FILE, "w") as f:
                json.dump([{"refit": "B"}], f)
            self.assertEqual(bo_run.parse(["--sheet", "easy", "--seed", "51"]).refit, "B")
            with self.assertRaises(SystemExit):
                bo_run.parse(["--sheet", "easy", "--seed", "71"])


class TestTimingReplay(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(timing_replay.LOG), f"the stored seed-71 random-search log is absent: {timing_replay.LOG}")
    def test_rows_reads_the_real_log(self):
        """The messages name designs and fields, never a stored value."""
        rows, keys = timing_replay.rows(), Data(timing_replay.SHEET, screened=True).keys
        self.assertEqual(len(rows), 166)                       # PLAN_BO.md section 9
        self.assertEqual([r.id for r in rows], list(range(1, 167)))
        self.assertTrue(len({r.key for r in rows}) == 166, "a design appears twice")
        for r in rows:
            self.assertTrue(len(r.key) == 12 and r.u.shape == (12,), f"design {r.id}: not 12 knobs")
            self.assertTrue(bool(np.isfinite(r.u).all()), f"design {r.id}: a coordinate is not a number")
            if not r.broken:
                self.assertEqual(sorted(r.worst), sorted(keys), f"design {r.id}")
                for k in keys:
                    self.assertTrue(isinstance(r.worst[k], (int, float)) and math.isfinite(r.worst[k]), f"design {r.id}: no {k}")
                self.assertTrue(r.worst["power_uW"] > 0, f"design {r.id}: power is not above 0")
        self.assertTrue(any(not r.broken for r in rows[:bc.N_START]), "no valid starting design: the first fit is impossible")

    def test_every_step_is_timed_and_only_minutes_are_printed(self):
        asked = []

        class Fake:
            def __init__(self, seed, level):
                self.level = level

            def propose(self, data, size, tried):
                asked.append((self.level, len(data.targets()[0]), len(tried), size))
        used, clock = {"A": 45.0, "B": 31.0, "C": 12.0}, itertools.count()
        designs = [mock.Mock(broken=False, worst=dict(GOOD), u=np.zeros(12), key=(i,)) for i in range(27)]
        with mock.patch.object(timing_replay, "Proposer", Fake):
            self.assertEqual(timing_replay.minutes("A", designs, clock=lambda: 60.0 * next(clock)), 3.0)
        self.assertEqual(asked, [("A", n, n, 0.8) for n in (24, 25, 26)])
        for times, level in ((used, "C"), ({**used, "B": 30.0}, "B"), ({"A": 40.0, "B": 40.0, "C": 40.0}, "C")):
            text = io.StringIO()
            with mock.patch.object(timing_replay, "rows", lambda: designs), contextlib.redirect_stdout(text), \
                    mock.patch.object(timing_replay, "minutes", lambda lv, d: times[lv]):
                self.assertEqual(timing_replay.main(), level)
            for line in text.getvalue().splitlines():
                self.assertRegex(line, r"^(refit level [ABC]: [0-9.]+ min|use level [ABC])$")


class TestFrozenCode(unittest.TestCase):                                                    # 8.16
    def test_the_frozen_code_is_unchanged(self):
        self.assertEqual(phase5.fingerprint(), (FROZEN_CODE, []))


if __name__ == "__main__":
    unittest.main()
