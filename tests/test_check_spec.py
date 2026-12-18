"""Phase 2 checks for the spec checker.

Run:  python3 -m unittest -v tests.test_check_spec
All tests but the last use hand-made results (no ngspice); the last simulates the
known design on the medium sheet (~20 s).
"""
import copy
import json
import math
import shutil
import unittest

from sim import ngspice_sim as ns
from spec.check_spec import (analyses_for, check_spec, conditions_for, format_report,
                             load_spec, parse_limit)

SIZES = {"W_in": 3.27, "L": 0.429, "Itail": 17.3, "W6": 55.4, "Cc": 0.633, "Rz": 0.0}
GOOD = {"gain_dB": 70.0, "gbw_MHz": 30.0, "pm_deg": 65.0, "slew_V_per_us": 20.0,
        "swing_V": 1.3, "cmrr_dB": 70.0, "psrr_dB": 70.0, "power_uW": 250.0}
NOMINAL = {"corner": "tt", "temp": 27.0, "vdd": 1.8}


def result(cond=NOMINAL, sizes=SIZES, status="ok", reason="", sat_ok=True, warnings="", **vals):
    """A hand-made simulator result: every medium spec passes unless overridden."""
    return {**GOOD, **vals, "cond": dict(cond), "sizes": dict(sizes), "status": status,
            "reason": reason, "sat_ok": sat_ok, "warnings": warnings}


def full_pvt():
    """45 passing results for the medium sheet."""
    return [result(c) for c in conditions_for("medium")]


def sheet(**extra):
    """A small inline sheet: gain and PM at two conditions."""
    return {"name": "mini", "goal": "minimize power_uW",
            "specs": {"gain_dB": ">65", "pm_deg": ">60"},
            "constraints": {"power_uW": "<300", "load_pF": 2},
            "conditions": {"corners": ["tt", "ss"], "temp_C": [27], "vdd": [1.8]}, **extra}


SS = {"corner": "ss", "temp": 27.0, "vdd": 1.8}


class TestLoading(unittest.TestCase):
    def test_parse_limit(self):
        self.assertEqual(parse_limit(">65"), (">", 65.0))
        self.assertEqual(parse_limit("<= 1e-3"), ("<=", 1e-3))
        self.assertEqual(parse_limit(">=-2.5"), (">=", -2.5))
        for bad in ("65", "=65", ">", ">abc", "> 6 5"):
            with self.assertRaises(ValueError, msg=bad):
                parse_limit(bad)

    def test_sheets_load(self):
        self.assertEqual(len(conditions_for("medium")), 45)
        self.assertEqual(conditions_for("easy"), [NOMINAL])
        self.assertEqual(analyses_for("easy"), ("ac",))
        self.assertEqual(analyses_for("medium"), ("ac", "cmrr", "psrr", "slew", "swing"))
        self.assertFalse(load_spec("medium")["require_saturation"])

    def test_unknown_spec_key_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "does not measure"):
            load_spec(sheet(specs={"offset_mV": "<2"}))

    def test_load_mismatch_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "load_pF"):
            load_spec(sheet(constraints={"power_uW": "<300", "load_pF": 5}))

    def test_unknown_corner_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "unknown corners"):
            load_spec(sheet(conditions={"corners": ["xx"], "temp_C": [27], "vdd": [1.8]}))

    def test_bad_goal_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "goal"):
            load_spec(sheet(goal="make it good"))


class TestVerdicts(unittest.TestCase):
    def test_all_pass(self):
        rep = check_spec(full_pvt(), "medium")
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual((rep["n_simulated"], rep["n_required"]), (45, 45))
        self.assertTrue(all(s["passed"] for s in rep["specs"].values()))
        self.assertEqual(rep["warnings"], [])

    def test_one_fail_names_spec_condition_and_margin(self):
        res = full_pvt()
        bad = {"corner": "sf", "temp": 27.0, "vdd": 1.89}
        for r in res:
            if r["cond"] == bad:
                r["pm_deg"] = 57.34
        rep = check_spec(res, "medium")
        self.assertEqual(rep["verdict"], "FAIL")
        pm = rep["specs"]["pm_deg"]
        self.assertEqual((pm["n_pass"], pm["n_fail"]), (44, 1))
        self.assertEqual(pm["worst"]["cond"], bad)
        self.assertAlmostEqual(pm["worst"]["margin"], -2.66, places=6)
        self.assertAlmostEqual(pm["worst"]["rel_margin"], -2.66 / 60, places=6)
        self.assertEqual(rep["worst_spec"], "pm_deg")
        others = [k for k, s in rep["specs"].items() if not s["passed"]]
        self.assertEqual(others, ["pm_deg"])

    def test_less_than_margin_sign(self):
        res = full_pvt()
        res[0]["power_uW"] = 320.0
        p = check_spec(res, "medium")["specs"]["power_uW"]
        self.assertFalse(p["passed"])
        self.assertAlmostEqual(p["worst"]["margin"], -20.0)

    def test_strict_and_inclusive_limits_at_the_boundary(self):
        r = [result(NOMINAL, gain_dB=65.0), result(SS)]
        self.assertEqual(check_spec(r, sheet())["verdict"], "FAIL")          # 65 is not > 65
        incl = sheet(specs={"gain_dB": ">=65", "pm_deg": ">60"})
        self.assertEqual(check_spec(r, incl)["verdict"], "PASS")

    def test_nan_counts_as_failure_with_reason(self):
        res = full_pvt()
        res[3]["swing_V"] = float("nan")
        res[3]["reason"] = "swing not measured: output never crossed VDD/2"
        rep = check_spec(res, "medium")
        self.assertEqual(rep["verdict"], "FAIL")
        sw = rep["specs"]["swing_V"]
        self.assertEqual(sw["n_fail"], 1)
        self.assertIsNone(sw["worst"]["value"])        # NaN rows rank as the worst
        self.assertIn("no measurement", sw["worst"]["note"])
        self.assertIn("never crossed", sw["worst"]["note"])

    def test_bad_op_counts_as_failure_for_every_spec(self):
        res = full_pvt()
        res[5].update(status="bad_op", reason="DC operating point broken: output stuck at 0.07 V",
                      gain_dB=-150.0)
        rep = check_spec(res, "medium")
        self.assertEqual(rep["verdict"], "FAIL")
        for key, s in rep["specs"].items():    # even specs whose number looks fine
            self.assertEqual(s["n_fail"], 1, key)
            self.assertIn("bad_op", s["failing"][0]["note"])

    def test_testbench_fail_counts_as_failure(self):
        res = full_pvt()
        res[7].update(status="fail", reason="timeout after 120 s")
        rep = check_spec(res, "medium")
        self.assertEqual(rep["verdict"], "FAIL")
        self.assertIn("timeout", rep["specs"]["gain_dB"]["failing"][0]["note"])

    def test_missing_conditions_give_incomplete(self):
        res = full_pvt()[:40]
        rep = check_spec(res, "medium")
        self.assertEqual(rep["verdict"], "INCOMPLETE")
        self.assertEqual(len(rep["missing"]), 5)

    def test_failure_beats_incomplete(self):
        res = full_pvt()[:10]
        res[0]["gain_dB"] = 60.0
        self.assertEqual(check_spec(res, "medium")["verdict"], "FAIL")

    def test_no_results_is_incomplete(self):
        rep = check_spec([], "easy")
        self.assertEqual(rep["verdict"], "INCOMPLETE")
        self.assertIsNone(rep["worst_spec"])

    def test_extra_conditions_are_warned_and_not_counted(self):
        res = [result(NOMINAL), result(SS), result({"corner": "ff", "temp": 27.0, "vdd": 1.8},
                                                   gain_dB=10.0)]
        rep = check_spec(res, sheet())
        self.assertEqual(rep["verdict"], "PASS")       # the failing ff result is not counted
        self.assertEqual(rep["n_simulated"], 2)
        self.assertEqual(len(rep["warnings"]), 1)
        self.assertIn("not in the sheet", rep["warnings"][0])
        self.assertIn("ff 27C 1.8V", rep["warnings"][0])

    def test_saturation_is_a_warning_by_default(self):
        res = [result(NOMINAL), result(SS, sat_ok=False, warnings="not saturated: m5")]
        rep = check_spec(res, sheet())
        self.assertEqual(rep["verdict"], "PASS")
        self.assertNotIn("saturation", rep["specs"])
        self.assertIn("ss 27C 1.8V m5", rep["warnings"][0])

    def test_require_saturation_makes_it_a_failure(self):
        res = [result(NOMINAL), result(SS, sat_ok=False, warnings="not saturated: m5")]
        rep = check_spec(res, sheet(require_saturation=True))
        self.assertEqual(rep["verdict"], "FAIL")
        sat = rep["specs"]["saturation"]
        self.assertEqual((sat["n_pass"], sat["n_fail"]), (1, 1))
        self.assertEqual(sat["failing"][0]["cond"], SS)
        self.assertIn("m5", sat["failing"][0]["note"])
        self.assertEqual(rep["warnings"], [])

    def test_objective_is_worst_case(self):
        res = [result(NOMINAL, power_uW=200.0), result(SS, power_uW=260.0)]
        o = check_spec(res, sheet())["objective"]
        self.assertEqual(o["worst_case"], 260.0)
        self.assertEqual(o["at"], SS)

    def test_two_designs_is_an_error(self):
        other = dict(SIZES, Cc=1.0)
        with self.assertRaisesRegex(ValueError, "different designs"):
            check_spec([result(NOMINAL), result(SS, sizes=other)], sheet())

    def test_duplicate_condition_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "twice"):
            check_spec([result(NOMINAL), result(NOMINAL)], sheet())

    def test_report_is_json_and_readable(self):
        res = full_pvt()
        res[0]["cmrr_dB"] = float("nan")
        rep = check_spec(res, "medium")
        json.dumps(rep, allow_nan=False)               # NaN never leaks into the report
        text = format_report(rep)
        self.assertIn("sheet medium: FAIL", text)
        self.assertIn("cmrr_dB fails at", text)

    def test_input_is_not_modified(self):
        res = full_pvt()
        before = copy.deepcopy(res)
        check_spec(res, "medium")
        self.assertEqual(res, before)


@unittest.skipUnless(shutil.which("ngspice"), "needs ngspice")
class TestKnownDesignOnMedium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):   # one real 45-condition sweep, shared by the tests below
        res = ns.simulate(list(SIZES.values()), conditions_for("medium"),
                          analyses=analyses_for("medium"))
        cls.rep = check_spec(res, "medium")

    def test_gain_fails_only_at_ff_125C_1v71(self):
        g = self.rep["specs"]["gain_dB"]
        self.assertEqual((g["n_pass"], g["n_fail"]), (44, 1))
        bad = g["failing"][0]
        self.assertEqual(bad["cond"], {"corner": "ff", "temp": 125.0, "vdd": 1.71})
        self.assertAlmostEqual(bad["value"], 64.63, delta=0.05)
        self.assertLess(bad["margin"], 0)

    def test_known_design_fails_where_phase1_said(self):
        rep = self.rep
        self.assertEqual(rep["verdict"], "FAIL")
        pm = rep["specs"]["pm_deg"]["worst"]
        self.assertEqual(pm["cond"]["corner"], "sf")
        self.assertAlmostEqual(pm["value"], 57.3, delta=0.5)
        cm = rep["specs"]["cmrr_dB"]["worst"]
        self.assertIn(cm["cond"]["corner"], ("ss", "fs"))
        self.assertEqual(cm["cond"]["vdd"], 1.71)
        for key in ("gbw_MHz", "slew_V_per_us", "psrr_dB", "power_uW"):
            self.assertTrue(rep["specs"][key]["passed"], key)


if __name__ == "__main__":
    unittest.main()
