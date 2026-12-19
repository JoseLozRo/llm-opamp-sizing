"""The frozen hard conditions and the screening rule.

Run:   python3 -m unittest -v tests.test_screening
"""
import json
import os
import unittest

from sim import ngspice_sim as ns
from spec import screening as sc
from spec.check_spec import cond_str, load_spec

CHOICE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "results/phase4/hard_conditions.json")
GOOD = {"gain_dB": 70, "gbw_MHz": 30, "pm_deg": 70, "slew_V_per_us": 20, "swing_V": 1.3, "cmrr_dB": 65,
        "psrr_dB": 60, "power_uW": 200}


def results(**change):
    out = [{"cond": dict(zip(("corner", "temp", "vdd"), h)), "status": "ok", **GOOD} for h in sc.HARD_CONDITIONS]
    out[2].update(change)
    return out


class TestFrozen(unittest.TestCase):
    def test_hard_conditions_are_frozen(self):
        self.assertEqual(sc.HARD_CONDITIONS, (("fs", -40.0, 1.71), ("fs", -40.0, 1.89), ("fs", 125.0, 1.71),
                                              ("sf", -40.0, 1.71), ("sf", 125.0, 1.71)))
        self.assertEqual(sc.EXTRA_MARGIN, {"pm_deg": 2.5})

    def test_they_are_the_ones_the_rule_chose(self):
        with open(CHOICE) as f:
            choice = json.load(f)
        self.assertEqual(sc.hard_indices(), choice["chosen"])
        self.assertEqual([cond_str(ns.pvt_grid()[i]) for i in sc.hard_indices()], choice["names"])


class TestScreen(unittest.TestCase):
    def test_pm_needs_2p5_deg_more_than_the_sheet(self):
        self.assertTrue(sc.passes_screen(results(pm_deg=62.6)))
        self.assertFalse(sc.passes_screen(results(pm_deg=62.4)))     # meets the sheet, not the screen

    def test_only_pm_is_changed(self):
        sheet = {l["key"]: l["limit"] for l in load_spec("medium")["limits"]}
        screen = {l["key"]: l["limit"] for l in sc.screening_limits()}
        self.assertEqual({k for k in sheet if sheet[k] != screen[k]}, {"pm_deg"})
        self.assertEqual(sheet["pm_deg"], 60)                         # check_spec still uses 60

    def test_cmrr_and_psrr_margins_are_for_predicted_worst_cases_only(self):
        self.assertEqual(sc.PREDICTED_WORST_MARGIN, {"cmrr_dB": 4.2, "psrr_dB": 4.3})
        sheet = {l["key"]: l["limit"] for l in load_spec("medium")["limits"]}
        added = lambda **kw: {l["key"]: round(l["limit"] - sheet[l["key"]], 6)
                              for l in sc.screening_limits(**kw) if l["limit"] != sheet[l["key"]]}
        self.assertEqual(added(), {"pm_deg": 2.5})
        self.assertEqual(added(predicted=True), {"pm_deg": 2.5, "cmrr_dB": 4.2, "psrr_dB": 4.3})
        for k in sc.PREDICTED_WORST_MARGIN:             # simulated results: the sheet's own limit
            self.assertTrue(sc.passes_screen(results(**{k: sheet[k] + 0.1})), k)
            self.assertFalse(sc.passes_screen(results(**{k: sheet[k] - 0.1})), k)

    def test_failures(self):
        self.assertFalse(sc.passes_screen(results(power_uW=301)))
        self.assertFalse(sc.passes_screen(results(status="bad_op")))
        self.assertFalse(sc.passes_screen(results(gain_dB=float("nan"))))
        with self.assertRaises(ValueError):
            sc.passes_screen(results()[:4])


if __name__ == "__main__":
    unittest.main()
