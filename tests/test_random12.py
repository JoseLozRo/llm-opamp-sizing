"""Tests for bench/random12.py: random search on the 12 knobs, through the agent's Session (no ngspice, no GP)."""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from agent import config as cfg
from agent.suggest import BOX, KNOBS
from bench import random12 as rs
from bench.record import report_columns
from surrogate import dataset_v2 as dv
from tests.test_agent import BAD_GAIN, EVERY, HARD, FakeSim, FakeSuggester, session
from agent.tools import Session


def plain(change=lambda d, c: {}, sheet="medium", optimistic=1.0):
    s, sim = session(change, sheet=sheet, optimistic=optimistic)
    s.uses_surrogate, s.keep_going = False, True
    return s, sim


by_itail = lambda d, c: {"power_uW": 5.0 * d["Itail"]}           # every design passes; power follows Itail


def falling(at38=None):
    """Every design passes; each new design has 1 uW less power than the one before (at38: power there)."""
    seen = {}
    def change(d, c):
        n = seen.setdefault(tuple(sorted(d.items())), len(seen))
        return {"power_uW": at38 if c == 38 and at38 is not None else 200.0 - n}
    return change


class TestDraw(unittest.TestCase):
    def test_same_seed_same_designs_and_all_buildable_inside_the_box(self):
        a = [rs.draw(np.random.default_rng(51))[0] for _ in range(1)]
        r1, r2, r3 = (np.random.default_rng(x) for x in (51, 51, 52))
        one = [rs.draw(r1)[0] for _ in range(30)]
        self.assertEqual(one, [rs.draw(r2)[0] for _ in range(30)])
        self.assertNotEqual(one, [rs.draw(r3)[0] for _ in range(30)])
        self.assertEqual(a[0], one[0])
        for d in one:
            self.assertEqual(set(d), set(KNOBS))
            self.assertIsNone(dv.reject_reason(d))
            for k, (lo, hi) in BOX.items():
                self.assertTrue(lo - 1e-9 <= d[k] <= hi + 1e-9, k)
        self.assertGreater(sum(d["Rz"] == 0 for d in one), 3)    # Rz off for about a third

    def test_no_headroom_filter(self):
        rng = np.random.default_rng(51)
        h = [dv.headroom_est(rs.draw(rng)[0]) for _ in range(200)]
        self.assertGreater(sum(x < 0 for x in h), 20)            # the filter would have dropped these

    def test_unbuildable_designs_are_drawn_again_and_never_simulated(self):
        good = {k: (lo * hi) ** 0.5 for k, (lo, hi) in BOX.items() if k != "Rz"}
        bad = {**good, "Itail": 50.0, "gmid_6": 6.0, "ratio": 8.0, "L_6": 1.0}
        self.assertIsNotNone(dv.reject_reason({**bad, "Rz": 0.0}))
        seq = iter([{**bad, "Rz": 0.0}, {**bad, "Rz": 1.0}, {**good, "Rz": 2.0}])
        with mock.patch.object(dv, "from_unit", lambda u: next(seq)):
            d, redrawn = rs.draw(np.random.default_rng(1))
        self.assertEqual((redrawn, d["Rz"]), (2, 2.0))


class TestSearch(unittest.TestCase):
    def test_the_screen_comes_first_and_failing_designs_cost_5(self):
        s, sim = plain(BAD_GAIN)
        why, _ = rs.search(s, np.random.default_rng(51))
        self.assertEqual((why, s.sims, s.full_checks, len(s.designs)), ("simulation cap", 830, 0, 166))
        self.assertEqual(set(sim.ran), set(HARD))
        self.assertEqual(s.rounds, 0)

    def test_full_checks_stop_at_10_and_the_refusals_work(self):
        s, sim = plain(falling())
        why, _ = rs.search(s, np.random.default_rng(51))
        self.assertEqual((why, s.full_checks, len(s.passes)), ("no full checks left", 10, 10))
        self.assertLessEqual(s.sims, 830)
        power = [p["power_uW"] for p in s.passes]
        self.assertEqual(power, sorted(power, reverse=True))      # each PASS beat the one before
        s2, _ = plain(by_itail)
        rs.search(s2, np.random.default_rng(51))
        self.assertGreater(s2.refused["cannot_beat_the_best_pass"], 0)
        self.assertTrue(all(p["usd"] == 0.0 and p["minutes"] >= 0 for p in s.passes))

    def test_the_pre_check_runs_for_random_search_too(self):
        PRE = [35, 38]
        s, sim = plain(falling(at38=250.0))
        rs.search(s, np.random.default_rng(51))
        self.assertEqual(len(s.passes), 1)                        # later designs fail the pre-check, not a full check
        self.assertGreater(s.refused["pre_check_power_too_high"], 0)
        self.assertEqual(s.full_checks, 1)
        self.assertTrue(set(PRE) <= set(sim.ran))

    def test_time_cap(self):
        s, _ = plain(BAD_GAIN)
        t = iter(range(0, 10 ** 6, 100))
        why, _ = rs.search(s, np.random.default_rng(51), clock=lambda: next(t), deadline=3600.0)
        self.assertEqual(why, "time cap")
        self.assertLess(s.sims, 830)

    def test_cannot_meet_needs_20_designs_and_the_final_test(self):
        s, _ = plain(BAD_GAIN, optimistic=-0.5)
        why, _ = rs.search(s, np.random.default_rng(51))
        self.assertEqual(s.evidence(), {"different_designs": f"{len(s.different)} of 20", "enough": True})
        out = rs.finish(s, why)
        self.assertEqual((out["verdict"], out["final_test"]["result"]), ("CANNOT MEET", "all failed"))
        s, _ = plain(BAD_GAIN, optimistic=0.3)
        self.assertEqual(rs.finish(s, rs.search(s, np.random.default_rng(51))[0])["verdict"], "NOT FOUND")

    def test_easy_sheet(self):
        s, sim = plain(by_itail, sheet="easy")
        why, _ = rs.search(s, np.random.default_rng(51))
        self.assertEqual((why, s.sims, len(s.designs)), ("simulation cap", 54, 54))
        self.assertEqual(s.full_checks, 0)


class TestLazySuggester(unittest.TestCase):
    def test_loaded_only_when_used(self):
        made = []
        lazy = rs.LazySuggester("medium", 51, make=lambda *a, **k: made.append((a, k)) or FakeSuggester())
        s = Session("medium", lazy, lambda: 3600.0, simulate=FakeSim(BAD_GAIN), uses_surrogate=False, keep_going=True)
        rs.search(s, np.random.default_rng(51))
        self.assertEqual(made, [])
        s.final_test()
        self.assertEqual(made, [(("medium",), {"seed": 51})])


class TestMain(unittest.TestCase):
    def test_summary_has_the_agents_structure(self):
        s, _ = plain(by_itail)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rs, "OUT", os.path.join(d, "random12")), \
                mock.patch.object(rs, "Session", lambda *a, **k: s), mock.patch("builtins.print"), \
                mock.patch.object(rs, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)):
            rs.main(["--sheet", "medium", "--seed", "51"])
            (folder,) = os.listdir(os.path.join(d, "random12"))
            self.assertFalse(os.path.exists(os.path.join(d, ".running")))     # the lock is released
            with open(os.path.join(d, "random12", folder, "summary.json")) as f:
                got = json.load(f)
            with open(os.path.join(d, "random12", folder, "log.jsonl")) as f:
                first = json.loads(f.readline())
        self.assertTrue(folder.startswith("medium_seed51_"))
        self.assertEqual((first["method"], got["method"], got["verdict"], got["usd"], got["rounds"]),
                         (rs.METHOD, rs.METHOD, "PASS", 0.0, 0))
        for k in ("passes", "first_pass", "best_power_after_sims", "full_check_use", "report_columns", "specs", "knobs",
                  "stopped_by", "sims", "wall_s", "replies", "calls", "stamp"):
            self.assertIn(k, got)
        self.assertEqual(got["report_columns"]["designs"][0]["settling_ns"]["worst"], 30.0)



class TestPreFreeze(unittest.TestCase):
    """Added before the freeze (PLAN_PHASE4.md 7.12)."""

    def crash_after(self, n, exc):
        """A simulator that passes every design and raises exc on call number n."""
        sim, calls = FakeSim(by_itail), []
        def run(sizes, conds, analyses=None):
            calls.append(1)
            if len(calls) == n:
                raise exc
            return sim(sizes, conds, analyses)
        s = Session("medium", FakeSuggester(), lambda: 3600.0, simulate=run, uses_surrogate=False, keep_going=True)
        return s

    def test_a_pass_found_before_a_crash_or_ctrl_c_is_kept(self):
        for exc, why in ((RuntimeError("x"), "error: RuntimeError"), (KeyboardInterrupt(), "stopped by the user")):
            s = self.crash_after(4, exc)                   # design 1: screen and full check pass, then a crash
            log = []
            got, _ = rs.search(s, np.random.default_rng(51), log=log.append)
            self.assertEqual(got, why)
            self.assertEqual(rs.finish(s, got)["verdict"], "PASS")
            self.assertEqual(log[-1], {"event": "crash", "detail": why})

    def test_without_a_pass_a_crash_still_raises(self):
        s = self.crash_after(1, RuntimeError("x"))
        with self.assertRaises(RuntimeError):
            rs.search(s, np.random.default_rng(51))

    def test_the_stamp_is_taken_before_the_first_simulation(self):
        s, _ = plain(by_itail)
        seen = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rs, "OUT", os.path.join(d, "random12")), \
                mock.patch.object(rs, "Session", lambda *a, **k: s), mock.patch("builtins.print"), \
                mock.patch.object(rs.phase5, "stamp", lambda: seen.append(s.sims) or {"code_sha256": "x"}), \
                mock.patch.object(rs, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)):
            rs.main(["--sheet", "medium", "--seed", "51"])
        self.assertEqual(seen, [0])

    def test_a_pass_first_seen_in_the_closing_report(self):
        """The screen passes, the full check is never run; the closing report runs the other 40 and finds a PASS."""
        from bench import phase5 as p5
        s, _ = plain(by_itail)
        s.full_check_limit = lambda: 0
        out = s.simulate({**rs.draw(np.random.default_rng(51))[0], "conditions": list(s.every)})
        self.assertEqual((out["passes_screen"], s.passes), (True, []))
        got = rs.finish(s, "no full checks left")
        self.assertEqual(got["verdict"], "PASS")
        self.assertEqual(got["first_pass"]["sims"], 45)
        self.assertNotIn("usd", got["first_pass"])                       # found after the search loop
        with tempfile.TemporaryDirectory() as d:
            folder = os.path.join(d, "random12", "medium_seed51_x")
            os.makedirs(folder)
            rs.write_summary(folder, {**got, "usd": 0.0, "wall_s": 60.0, "stamp": {"code_sha256": "x", "clean_tree": True},
                                      "report_columns": report_columns(s, got["best_design"], settle=lambda k, c: [30.0] * 45)})
            with open(os.path.join(folder, "log.jsonl"), "w") as f:
                f.write(json.dumps({"event": "tool", "sims": 5}) + "\n")
            with mock.patch.object(p5, "OUT", d), mock.patch.object(p5, "frozen", lambda: []):
                rows = p5.table(dest=d)
        (row,) = rows
        self.assertEqual((row["verdict"], row["sims_used"], row["sims_to_first_pass"]), ("PASS", 5, 45))
        self.assertEqual(row["best_1"], f"{got['first_pass']['power_uW']:.1f} (final)")
        self.assertEqual(row["power_uW"], got["specs"]["power_uW"]["worst"])


if __name__ == "__main__":
    unittest.main()
