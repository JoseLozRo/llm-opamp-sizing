"""Tests for bench/handgmid.py: the frozen textbook gm/ID recipe (PLAN_PHASE4.md 7.6). No ngspice, no GP."""
import math
import unittest
from unittest import mock

from agent.suggest import BOX, tidy
from bench import handgmid as h
from sim import gmid
from spec.check_spec import load_spec
from tests.test_agent import FakeSim, FakeSuggester
from agent.tools import Session


def plain(change=lambda d, c: {}, sheet="medium"):
    return Session(sheet, FakeSuggester(), lambda: 3600.0, simulate=FakeSim(change), uses_surrogate=False,
                   keep_going=True)


def base(**k):
    d = {**h.FIXED, "Itail": 10.0, "ratio": 4.0, "Cc": 1.0}
    d.update(k)
    d["Rz"] = h.rz_for(d)
    return d


class TestFirstDesign(unittest.TestCase):
    def test_medium_matches_the_frozen_hand_numbers(self):
        d, n = h.first_design("medium")
        self.assertAlmostEqual(d["Itail"], 8.17, places=2)
        self.assertAlmostEqual(d["ratio"], 6.43, places=2)
        self.assertAlmostEqual(d["Rz"], 1.36, places=2)
        self.assertAlmostEqual(d["Cc"], 0.44)
        for k, v in h.FIXED.items():
            self.assertEqual(d[k], v, k)
        self.assertAlmostEqual(n["gm1_uS"], 2 * math.pi * 20 * 0.44 * 1.33, places=6)
        self.assertAlmostEqual(n["power_hand_uW"], 130, delta=1)
        self.assertIsNone(gmid.device_sizes_v2(d) and None)          # buildable as it is: nothing clipped

    def test_output_stage_slew_on_the_sheets(self):
        # 7.6 step 6: medium 52.5 uA against 29.3 needed; impossible_conflict 135.8 against 117.1
        for sheet, have, need in (("medium", 52.5, 29.3), ("impossible_conflict", 135.8, 117.1)):
            _, n = h.first_design(sheet)
            self.assertAlmostEqual(n["M7_current_uA"], have, delta=0.1)
            self.assertAlmostEqual(n["M7_needed_for_slew_uA"], need, delta=0.1)
        for sheet in ("easy", "impossible_gbw"):                     # no slew limit
            self.assertIsNone(h.limit(sheet, "slew_V_per_us"))

    def test_output_stage_slew_raises_ratio_then_itail(self):
        self.assertEqual(h.output_slew(10.0, 5.0, 40.0), (10.0, 5.0))           # holds: nothing changes
        i, r = h.output_slew(10.0, 5.0, 60.0)
        self.assertEqual((i, r), (10.0, 6.0))                                   # ratio raised
        i, r = h.output_slew(10.0, 5.0, 120.0)
        self.assertEqual(r, 8.0)                                                # ratio capped at 8 ...
        self.assertAlmostEqual(i * r, 120.0)                                    # ... then Itail
        lim = {"gbw_MHz": 20.0, "slew_V_per_us": 50.0}.get           # Itail set by slew: 26.4 uA
        with mock.patch.dict(h.FIXED, gmid_6=18.0), mock.patch.object(h, "fit", lambda d: d), \
                mock.patch.object(h, "limit", lambda sheet, key: lim(key)):   # ratio 5: 132 uA < 146.4 needed
            d, n = h.first_design("medium")
        self.assertAlmostEqual(d["Itail"], 1.2 * 50 * 0.44)
        self.assertAlmostEqual(d["ratio"] * d["Itail"], 1.2 * 50 * 2.44)
        self.assertAlmostEqual(d["ratio"], 2.44 / 0.44)
        for sheet in ("medium", "impossible_conflict"):                         # 6.43 x 0.528 > 2.93: never binds
            self.assertGreater(h.first_design(sheet)[1]["M7_current_uA"], h.first_design(sheet)[1]["M7_needed_for_slew_uA"])

    def test_easy_factors_and_the_gbw_sheet_is_clipped(self):
        self.assertEqual(h.factors("easy"), (1.1, 1.1))
        self.assertEqual(h.factors("medium"), (1.33, 1.2))
        self.assertEqual(len(load_spec("easy")["conditions"]), 1)
        _, n = h.first_design("easy")
        self.assertAlmostEqual(n["gm1_uS"], 2 * math.pi * h.limit("easy", "gbw_MHz") * 0.44 * 1.1, places=6)
        d, n = h.first_design("impossible_gbw")
        self.assertGreater(n["Itail_hand_uA"], 50)
        self.assertEqual(d["Itail"], 50.0)                                      # clipped to the box
        self.assertIsNone(h.too_wide(d))
        self.assertEqual(d["gmid_6"], d["gmid_mir"])
        self.assertAlmostEqual(d["Rz"], h.rz_for(d))

    def test_every_sheet_gives_a_buildable_design_inside_the_box(self):
        for sheet in ("easy", "medium", "impossible_gbw", "impossible_conflict"):
            d, _ = h.first_design(sheet)
            gmid.device_sizes_v2(d)
            for k, (lo, hi) in BOX.items():
                self.assertTrue(lo <= d[k] <= hi, (sheet, k))


class TestClipping(unittest.TestCase):
    def scripted(self, names, d):
        seq = iter(names + [None])
        with mock.patch.object(h, "too_wide", lambda d: next(seq)):
            return h.fit(d)

    def test_m6_lowers_gmid_6_and_gmid_mir_together_down_to_6(self):
        d = self.scripted(["m6", "m6"], base())
        self.assertEqual((d["gmid_6"], d["gmid_mir"], d["ratio"]), (12.0, 12.0, 4.0))
        d = self.scripted(["m6"] * 9, base())                 # 8 steps reach 6; the 9th goes to ratio
        self.assertEqual((d["gmid_6"], d["gmid_mir"]), (6.0, 6.0))
        self.assertAlmostEqual(d["ratio"], 3.6)

    def test_m7_lowers_gmid_tail_down_to_8_then_ratio_then_itail(self):
        d = self.scripted(["m7"] * 7, base())
        self.assertEqual((d["gmid_tail"], d["ratio"]), (8.0, 4.0))
        d = self.scripted(["m7"] * 8, base())
        self.assertAlmostEqual(d["ratio"], 3.6)
        d = self.scripted(["m7"] * 8 + ["m5"] * 3, base(ratio=1.6))
        self.assertEqual(d["ratio"], 1.5)                     # ratio stops at its range ...
        self.assertAlmostEqual(d["Itail"], 10.0 * 0.9 ** 3)   # ... then Itail in 10% steps

    def test_a_width_just_over_100_um_is_too_wide(self):
        # bug found in the first rehearsal (seed 61): "m7 needs W = 100 um" (100.2 rounded) was not seen as too wide
        with mock.patch.object(gmid, "device_sizes_v2",
                               mock.Mock(side_effect=gmid.SizeError("m7 needs W = 100 um, outside the models' 0.42-100 um"))):
            self.assertEqual(h.too_wide(base()), "m7")
        with mock.patch.object(gmid, "device_sizes_v2",
                               mock.Mock(side_effect=gmid.SizeError("m1 needs W = 0.42 um, outside the models' 0.42-100 um"))):
            with self.assertRaises(gmid.SizeError):
                h.too_wide(base())                            # too narrow: no rule

    def test_clip_to_the_box_and_rz_follows(self):
        d = h.clip(base(Itail=80.0, ratio=9.0, Cc=0.1))
        self.assertEqual((d["Itail"], d["ratio"], d["Cc"]), (50.0, 8.0, 0.3))
        self.assertAlmostEqual(d["Rz"], 1000 / (14 * 8 * 50))

    def test_real_widths(self):
        with self.assertRaises(gmid.SizeError):
            gmid.device_sizes_v2(base(Itail=50.0, ratio=8.0))
        d = h.fit(base(Itail=50.0, ratio=8.0))
        self.assertIsNone(h.too_wide(d))
        self.assertLess(d["gmid_6"], 14.0)
        self.assertEqual(d["gmid_6"], d["gmid_mir"])


class TestTable(unittest.TestCase):
    def test_each_row(self):
        d = base()
        rows = {"broken": {"gmid_in": 20.0, "gmid_tail": 17.0},
                "gain_dB": {"L_in": 0.625, "L_mir": 0.625, "L_6": 0.625},
                "gbw_MHz": {"Itail": 11.5}, "slew_V_per_us": {"Itail": 11.5},
                "pm_deg": {"ratio": 4.8},
                "swing_V": {"gmid_tail": 16.5, "gmid_6": 15.5, "gmid_mir": 15.5},
                "cmrr_dB": {"L_tail": 1.25, "L_mir": 0.625},
                "psrr_dB": {"L_mir": 0.625, "L_6": 0.625, "L_tail": 1.25},
                "power_uW": {"Itail": 9.0}}
        for problem, want in rows.items():
            new = h.change(d, problem)
            moved = {k for k in d if k != "Rz" and not math.isclose(new[k], d[k])}
            self.assertEqual(moved, set(want), problem)
            for k, v in want.items():
                self.assertAlmostEqual(new[k], v, msg=problem)
            self.assertAlmostEqual(new["Rz"], h.rz_for(new), msg=problem)  # Rz recalculated after every change

    def test_pm_at_ratio_8_raises_cc_and_itail(self):
        new = h.change(base(ratio=8.0), "pm_deg")
        self.assertEqual(new["ratio"], 8.0)
        self.assertAlmostEqual(new["Cc"], 1.2)
        self.assertAlmostEqual(new["Itail"], 12.0)

    def test_the_largest_percentage_miss_is_fixed_first_and_broken_before_it(self):
        s = plain(lambda d, c: {"gain_dB": 60.0, "cmrr_dB": 30.0})         # gain -7.7%, CMRR -50%
        out = s.simulate({**tidy(base()), "conditions": []})
        d, problem = h.next_design(s, out["design_id"], set())
        self.assertEqual(problem, "cmrr_dB")
        s = plain(lambda d, c: {"cmrr_dB": 30.0, "warnings": "not saturated: m5"})
        out = s.simulate({**tidy(base()), "conditions": []})
        self.assertEqual(h.next_design(s, out["design_id"], set())[1], "broken")
        s = plain(lambda d, c: {"cmrr_dB": 30.0, "warnings": "not saturated: m3"})   # only M5 counts
        out = s.simulate({**tidy(base()), "conditions": []})
        self.assertEqual(h.next_design(s, out["design_id"], set())[1], "cmrr_dB")

    def test_impossible_or_repeated_changes_go_to_the_next_spec(self):
        s = plain(lambda d, c: {"gain_dB": 60.0, "cmrr_dB": 30.0})
        start = tidy(base(L_tail=3.0, L_mir=2.0))                 # CMRR's change can't move anything
        out = s.simulate({**start, "conditions": []})
        self.assertEqual(h.next_design(s, out["design_id"], set())[1], "gain_dB")
        cm = tuple(tidy(h.change(tidy(base()), "cmrr_dB")).values())
        out = s.simulate({**tidy(base()), "conditions": []})
        self.assertEqual(h.next_design(s, out["design_id"], {cm})[1], "gain_dB")   # repeat of a tried design
        s = plain(lambda d, c: {"cmrr_dB": 30.0})
        out = s.simulate({**start, "conditions": []})
        self.assertEqual(h.next_design(s, out["design_id"], set()), (None, None))  # nothing left

    def test_one_change_per_failed_simulation(self):
        def change(d, c):                                       # gain misses by 7.7%, GBW by 5%
            return {**({} if d["L_in"] >= 0.6 else {"gain_dB": 60.0}), **({} if d["Itail"] >= 9.0 else {"gbw_MHz": 19.0})}
        s = plain(change)
        log = []
        why = h.recipe(s, log=log.append)
        changes = [e["problem"] for e in log if e["event"] == "change"]
        first = [e["input"] for e in log if e["event"] == "tool"][:3]
        self.assertEqual(changes, ["gain_dB", "gbw_MHz"])       # the largest miss first, one change each
        self.assertEqual(s.passes[0]["design_id"], 3)
        moved = [{k for k in a if k != "Rz" and not math.isclose(a[k], b[k], rel_tol=1e-3)} for a, b in zip(first, first[1:])]
        self.assertEqual(moved, [{"L_in", "L_mir", "L_6"}, {"Itail"}])
        self.assertEqual(why, "the recipe ended")

    def test_step_9_makes_a_change_buildable(self):
        # clarification B: L x 1.25 twice makes M6 too wide; step 9 lowers gmid_6 and gmid_mir, the change stays
        one = tidy(h.change(h.first_design("medium")[0], "gain_dB"))
        self.assertEqual(h.too_wide(tidy(h.change(one, "gain_dB"))), "m6")
        s = plain(lambda d, c: {"gain_dB": 60.0, "cmrr_dB": 59.0})
        s.simulate({**one, "conditions": []})
        new, problem = h.next_design(s, 1, set())
        self.assertEqual(problem, "gain_dB")
        self.assertIsNone(h.too_wide(new))
        self.assertAlmostEqual(new["L_in"], one["L_in"] * 1.25)
        self.assertLess(new["gmid_6"], one["gmid_6"])
        self.assertEqual(new["gmid_6"], new["gmid_mir"])
        self.assertAlmostEqual(new["Rz"], h.rz_for(new))

    def test_a_change_that_step_9_turns_into_a_repeat_goes_to_the_next_spec(self):
        s = plain(lambda d, c: {"gain_dB": 60.0, "cmrr_dB": 59.0})
        s.simulate({**tidy(base()), "conditions": []})
        with mock.patch.object(h, "fit", lambda d: tidy(base())):         # step 9 undoes the change
            self.assertEqual(h.next_design(s, 1, set()), (None, None))

    def test_runs_out_of_changes_on_an_impossible_sheet(self):
        s = plain(lambda d, c: {"power_uW": 1000.0})            # power misses whatever Itail is
        why = h.recipe(s)
        self.assertIn(why, ("the recipe ran out of changes", "simulation cap"))
        self.assertEqual(s.passes, [])
        self.assertLessEqual(len(s.designs), 200)


class TestStepDown(unittest.TestCase):
    def test_8_then_4_then_2_percent(self):
        power = lambda d: 1.8 * d["Itail"] * (2 + d["ratio"])
        ok = lambda d: d["Itail"] >= 7.0 and d["ratio"] >= 4.8
        s = plain(lambda d, c: {"power_uW": power(d)} if ok(d) else {"gbw_MHz": 10.0, "power_uW": power(d)})
        log = []
        why = h.recipe(s, log=log.append)
        screens = [(e["input"]["Itail"], e["input"]["ratio"], e["result"]["passes_screen"]) for e in log if e["event"] == "tool"]
        It, r = 8.171, 6.429
        want = [(It, r, True)]                                   # the first design: a PASS
        it1 = It * 0.92
        want += [(it1, r, True), (it1 * 0.92, r, False)]         # 8%: Itail until one fails
        want += [(it1, r * 0.92, True), (it1, r * 0.92 ** 2, True), (it1, r * 0.92 ** 3, True), (it1, r * 0.92 ** 4, False)]
        r1 = r * 0.92 ** 3
        want += [(it1, r1, True)]                                # full check of the cheapest
        it2, r2 = it1 * 0.96, r1 * 0.96                          # 4%: from the new best PASS
        want += [(it2, r1, True), (it2 * 0.96, r1, False), (it2, r2, True), (it2, r2 * 0.96, False), (it2, r2, True)]
        it3 = it2 * 0.98                                         # 2%
        want += [(it3, r2, True), (it3 * 0.98, r2, False), (it3, r2 * 0.98, False), (it3, r2, True)]
        self.assertEqual(len(screens), len(want))
        for got, w in zip(screens, want):
            self.assertAlmostEqual(got[0], w[0], delta=0.01)
            self.assertAlmostEqual(got[1], w[1], delta=0.01)
            self.assertEqual(got[2], w[2])
        self.assertEqual((why, s.full_checks, len(s.passes)), ("the recipe ended", 4, 4))
        self.assertAlmostEqual(s.best_pass()["power_uW"], power({"Itail": it3, "ratio": r2}), delta=0.5)

    def test_a_failed_full_check_goes_to_the_next_cheapest(self):
        power = lambda d: 1.8 * d["Itail"] * (2 + d["ratio"])
        ok = lambda d: d["Itail"] >= 7.0
        hot = lambda d, c: c not in s.hard and d["ratio"] < 1.7   # fails outside the screen only
        s = None
        def change(d, c):
            out = {"power_uW": power(d)}
            if not ok(d):
                out["gbw_MHz"] = 10.0
            if hot(d, c):
                out["gain_dB"] = 50.0
            return out
        s = plain(change)
        log = []
        h.recipe(s, log=log.append)
        full = [(power(e["input"]), e["input"]["ratio"], e["result"]["verdict"]) for e in log
                if e["event"] == "tool" and e["result"]["ran"] > 30][1:]          # after the first design
        eight = full[:[v for _, _, v in full].index("PASS") + 1]                 # the 8% step
        self.assertGreaterEqual(len(eight), 2)
        self.assertEqual([v for _, r, v in eight], ["FAIL"] * 3 + ["PASS"])     # the 3 cheapest failed their full checks ...
        self.assertGreaterEqual(eight[-1][1], 1.7)                              # ... then the next cheapest passed
        self.assertEqual([p for p, _, _ in eight], sorted(p for p, _, _ in eight))

    def test_stops_when_no_full_checks_are_left(self):
        s = plain(lambda d, c: {"power_uW": 1.8 * d["Itail"] * (2 + d["ratio"])})
        s.full_check_limit = lambda: 1
        self.assertEqual(h.recipe(s), "no full checks left")
        self.assertEqual(s.full_checks, 1)

    def test_easy_sheet(self):
        s = plain(lambda d, c: {"power_uW": 1.8 * d["Itail"] * (2 + d["ratio"])}, sheet="easy")
        why = h.recipe(s)
        self.assertEqual(s.full_checks, 0)
        self.assertGreater(len(s.passes), 1)
        self.assertIn(why, ("the recipe ended", "simulation cap"))
        self.assertLessEqual(s.sims, 54)



class TestMain(unittest.TestCase):
    def test_summary_has_the_same_structure_as_the_other_methods(self):
        import json, os, tempfile
        from bench.record import report_columns
        s = plain(lambda d, c: {"power_uW": 1.8 * d["Itail"] * (2 + d["ratio"])})
        with tempfile.TemporaryDirectory() as d, mock.patch.object(h, "OUT", os.path.join(d, "handgmid")), \
                mock.patch.object(h, "Session", lambda *a, **k: s), mock.patch("builtins.print"), \
                mock.patch.object(h, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)):
            h.main(["--sheet", "medium", "--seed", "61"])
            (folder,) = os.listdir(os.path.join(d, "handgmid"))
            self.assertFalse(os.path.exists(os.path.join(d, ".running")))     # the lock is released
            with open(os.path.join(d, "handgmid", folder, "summary.json")) as f:
                got = json.load(f)
            with open(os.path.join(d, "handgmid", folder, "log.jsonl")) as f:
                events = [json.loads(x)["event"] for x in f]
        self.assertEqual((got["method"], got["verdict"], got["usd"], got["rounds"], got["seed"]), (h.METHOD, "PASS", 0.0, 0, 61))
        self.assertTrue(h.METHOD.startswith("textbook gm/ID recipe, written by Claude Code"))
        for k in ("passes", "first_pass", "best_power_after_sims", "full_check_use", "report_columns", "specs", "knobs",
                  "stopped_by", "sims", "wall_s", "replies", "calls", "stamp"):
            self.assertIn(k, got)
        self.assertEqual(events[:2], ["start", "first_design"])
        self.assertTrue(folder.startswith("medium_seed61_"))



class TestPreFreeze(unittest.TestCase):
    """Added before the freeze (PLAN_PHASE4.md 7.12)."""

    def test_a_pass_found_before_a_crash_or_ctrl_c_is_kept(self):
        for exc, why in ((RuntimeError("x"), "error: RuntimeError"), (KeyboardInterrupt(), "stopped by the user")):
            sim, calls = FakeSim(lambda d, c: {"power_uW": 1.8 * d["Itail"] * (2 + d["ratio"])}), []
            def run(sizes, conds, analyses=None):
                calls.append(1)
                if len(calls) == 3:                         # after the first design's PASS
                    raise exc
                return sim(sizes, conds, analyses)
            s = Session("medium", FakeSuggester(), lambda: 3600.0, simulate=run, uses_surrogate=False, keep_going=True)
            log = []
            self.assertEqual(h.recipe(s, log=log.append), why)
            self.assertEqual(len(s.passes), 1)
            self.assertEqual(log[-1], {"event": "crash", "detail": why})

    def test_without_a_pass_a_crash_still_raises(self):
        def run(sizes, conds, analyses=None):
            raise RuntimeError("x")
        s = Session("medium", FakeSuggester(), lambda: 3600.0, simulate=run, uses_surrogate=False, keep_going=True)
        with self.assertRaises(RuntimeError):
            h.recipe(s)

    def test_the_stamp_is_taken_before_the_first_simulation(self):
        import os, tempfile
        from bench.record import report_columns
        s = plain(lambda d, c: {"power_uW": 1.8 * d["Itail"] * (2 + d["ratio"])})
        seen = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(h, "OUT", os.path.join(d, "handgmid")), \
                mock.patch.object(h, "Session", lambda *a, **k: s), mock.patch("builtins.print"), \
                mock.patch.object(h.phase5, "stamp", lambda: seen.append(s.sims) or {"code_sha256": "x"}), \
                mock.patch.object(h, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)):
            h.main(["--sheet", "medium", "--seed", "61"])
        self.assertEqual(seen, [0])


if __name__ == "__main__":
    unittest.main()
