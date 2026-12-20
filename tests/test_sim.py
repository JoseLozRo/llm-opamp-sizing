"""Phase 0 + Phase 1 checks for the ngspice testbench.

Run all:   python3 -m unittest -v tests.test_sim
The simulator tests need ngspice and the SKY130 models (see SETUP.md); the whole file
takes about a minute on a 16-core machine.
"""
import unittest
import warnings

import numpy as np

from sim import ngspice_sim as ns
from spec.check_spec import check_spec, load_spec

KNOWN = [3.27, 0.429, 17.3, 55.4, 0.633]          # the Phase 0 design
K_B, T_K = 1.380649e-23, 300.15


def ratio_ok(sim, hand, tol=0.20):
    return abs(sim / hand - 1) <= tol


# --------------------------------------------------------------------------- pure functions
class TestHelpers(unittest.TestCase):
    def test_pvt_grid_has_45_conditions(self):
        g = ns.pvt_grid()
        self.assertEqual(len(g), 45)
        self.assertEqual(len({(c["corner"], c["temp"], c["vdd"]) for c in g}), 45)

    def test_as_sizes(self):
        self.assertEqual(ns.as_sizes(KNOWN)["Rz"], 0.0)
        self.assertEqual(ns.as_sizes(KNOWN + [0.9])["Rz"], 0.9)
        self.assertEqual(ns.as_sizes(dict(zip(ns.KNOBS, KNOWN)))["Cc"], 0.633)
        with self.assertRaises(ValueError):
            ns.as_sizes([1, 2, 3])

    def test_as_design_list_one_vs_many(self):
        d = dict(zip(ns.KNOBS, KNOWN))
        self.assertEqual(len(ns.as_design_list(KNOWN)), 1)
        self.assertEqual(len(ns.as_design_list(d)), 1)
        self.assertEqual(len(ns.as_design_list([d])), 1)          # a list of ONE dict
        self.assertEqual(len(ns.as_design_list([d, d])), 2)
        self.assertEqual(len(ns.as_design_list([KNOWN, KNOWN])), 2)
        self.assertEqual(ns.as_design_list([d])[0], d)

    def test_swing_from_sweep_on_a_known_curve(self):
        # output = 0.9 + 0.7*tanh(1000*vin): gain peak 700 at 0, half the peak where
        # sech^2 = 0.5 -> tanh = +-0.7071 -> output 0.9 +- 0.495
        vin = np.linspace(-5e-3, 5e-3, 20001)
        vout = 0.9 + 0.7 * np.tanh(1000 * vin)
        sw, lo, hi, peak = ns.swing_from_sweep(vin, vout)
        self.assertAlmostEqual(peak, 700, delta=1)
        self.assertAlmostEqual(sw, 2 * 0.7 * np.sqrt(0.5), delta=0.005)
        self.assertAlmostEqual(lo, 0.9 - 0.495, delta=0.005)

    def test_swing_from_sweep_too_narrow_gives_nan(self):
        vin = np.linspace(-1e-4, 1e-4, 101)
        sw, *_ = ns.swing_from_sweep(vin, 0.9 + 1000 * vin)   # straight line: never drops
        self.assertTrue(np.isnan(sw))

    def test_slew_from_tran_on_ideal_ramps(self):
        # output: 1.2 V, falls at 10 V/us from 0.1 us to 0.6 V, rises at 5 V/us from 2.1 us
        t = np.linspace(0, 4.2e-6, 42001)
        v = np.full_like(t, 1.2)
        f = (t > 0.1e-6)
        v[f] = np.maximum(1.2 - 10e6 * (t[f] - 0.1e-6), 0.6)
        r = (t > 2.1e-6)
        v[r] = np.minimum(0.6 + 5e6 * (t[r] - 2.1e-6), 1.2)
        fall, rise = ns.slew_from_tran(t, v)
        self.assertAlmostEqual(fall, 10, delta=0.1)
        self.assertAlmostEqual(rise, 5, delta=0.1)
        # an offset shifts both levels and changes nothing
        np.testing.assert_allclose(ns.slew_from_tran(t, v - 0.1), (fall, rise), rtol=1e-9)
        # ngspice can write a time twice: no warning, same result
        twice = np.sort(np.r_[0:len(t), 10000, 21000])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(ns.slew_from_tran(t[twice], v[twice]), (fall, rise))

    def test_slew_is_not_fooled_by_a_first_jump(self):
        # a large Rz: 15% of the step within 5 ns (18 V/us), then 2 V/us
        t = np.linspace(0, 4.2e-6, 42001)
        x = [0, 0.1e-6, 0.105e-6, 0.36e-6, 2.1e-6, 2.105e-6, 2.36e-6, 4.2e-6]
        v = np.interp(t, x, [1.2, 1.2, 1.11, 0.6, 0.6, 0.69, 1.2, 1.2])
        for sr in ns.slew_from_tran(t, v):
            self.assertAlmostEqual(sr, 2, delta=0.01)

    def test_edge_that_covers_too_little_is_missing(self):
        t = np.linspace(0, 4.2e-6, 42001)
        v = np.interp(t, [0, 0.1e-6, 0.2e-6, 2.1e-6, 2.2e-6, 4.2e-6], [1.2, 1.2, 0.6, 0.6, 0.8, 0.8])
        fall, rise = ns.slew_from_tran(t, v)                  # rises by 0.2 V only
        self.assertAlmostEqual(fall, 6, delta=0.1)
        self.assertTrue(np.isnan(rise))

    def test_a_missing_edge_fails_in_any_order(self):
        self.assertEqual(ns.worst_slew(20.0, 12.0), 12.0)
        self.assertEqual(ns.worst_slew(12.0, 20.0), 12.0)
        for fall, rise in ((20.0, np.nan), (np.nan, 20.0), (np.nan, np.nan)):
            slew = ns.worst_slew(fall, rise)
            self.assertTrue(np.isnan(slew), (fall, rise))
            # transient complete: the design is at fault; stopped early: the testbench is
            for done, want in ((True, "bad_op"), (False, "fail")):
                self.judged_fail(slew, 0.0, done, want)

    def judged_fail(self, slew, ripple, done, want):
        op = {d: {p: np.nan for p in ns.OP_PARAMS} for d in ns.DEVICES}
        r = {"power_uW": 100.0, "vout_dc_V": 0.9, "gain_dB": 80.0, "gbw_MHz": 30.0, "pm_deg": 70.0,
             "slew_V_per_us": slew, "slew_ripple_V": ripple, "_tran_done": done, "op": op}
        status, reasons, _ = ns.diagnose(r, "", ("ac", "slew"), 1.8)
        self.assertEqual(status, want)
        self.assertIn("slew not measured", reasons[0])
        row = {**r, "sizes": {}, "cond": dict(ns.NOMINAL), "status": status, "reason": reasons[0], "warnings": ""}
        medium = load_spec("medium")
        sheet = {**medium, "conditions": [dict(ns.NOMINAL)], "goal": None,
                 "limits": [l for l in medium["limits"] if l["key"] == "slew_V_per_us"]}
        self.assertEqual(check_spec([row], sheet)["verdict"], "FAIL")

    def test_oscillation_is_bad_op_even_with_a_slew_value(self):
        t = np.linspace(0, 4.2e-6, 42001)
        step = np.interp(t, [0, 0.1e-6, 0.2e-6, 2.1e-6, 2.2e-6, 4.2e-6], [1.2, 1.2, 0.6, 0.6, 1.2, 1.2])
        slow = np.interp(t, [0, 0.1e-6, 2.1e-6, 4.1e-6, 4.2e-6], [1.2, 1.2, 0.6, 1.2, 1.2])     # one direction only
        ring = np.where(t > 0.1e-6, 0.2 * np.sin(2 * np.pi * 15e6 * t), 0)
        fading = ring * np.exp(-(t - 2.1e-6 * (t > 2.1e-6)) / 0.2e-6)
        for v, want in ((step, 0), (slow, 0), (step + ring, 0.4)):
            self.assertAlmostEqual(ns.residual_ripple(t, v), want, delta=0.005)
        self.assertLess(ns.residual_ripple(t, step + fading), 0.01)
        self.judged_fail(15.0, 0.4, True, "bad_op")

    def test_diagnose_categories(self):
        op = {d: {p: np.nan for p in ns.OP_PARAMS} for d in ns.DEVICES}
        no_op = {"power_uW": np.nan, "vout_dc_V": np.nan, "op": op}
        self.assertEqual(ns.diagnose(no_op, "Error: singular matrix", ("ac",), 1.8)[0], "fail")
        stuck = {"power_uW": 200, "vout_dc_V": 0.05, "gain_dB": -150, "gbw_MHz": np.nan,
                 "pm_deg": np.nan, "op": op}
        st, reasons, _ = ns.diagnose(stuck, "", ("ac",), 1.8)
        self.assertEqual(st, "bad_op")
        self.assertIn("output stuck at 0.05 V", reasons[0])
        healthy_no_ugf = {"power_uW": 200, "vout_dc_V": 0.9, "gain_dB": 60, "gbw_MHz": np.nan,
                          "pm_deg": np.nan, "op": op}
        st, reasons, _ = ns.diagnose(healthy_no_ugf, "", ("ac",), 1.8)
        self.assertEqual(st, "fail")
        self.assertIn("no UGF", reasons[0])


# --------------------------------------------------------------------------- simulator
class TestPhase0Regression(unittest.TestCase):
    def test_known_point_matches_cloud_run(self):
        from ngspice_sim import simulate           # the old interface still works
        gain, lgbw, pm, pwr = simulate([KNOWN])[0]
        self.assertLess(abs(gain - 67.4), 0.5)
        self.assertTrue(ratio_ok(10 ** lgbw, 28.0e6, 0.03))
        self.assertLess(abs(pm - 61.4), 2.0)
        self.assertTrue(ratio_ok(pwr, 231, 0.03))


class TestHandCalculations(unittest.TestCase):
    """Each measurement vs a hand formula fed with the simulator's own gm/gds/Vdsat."""

    @classmethod
    def setUpClass(cls):
        cls.r = ns.simulate(KNOWN)[0]
        cls.op = cls.r["op"]

    def test_status_ok(self):
        self.assertEqual(self.r["status"], "ok", self.r["reason"])
        self.assertTrue(self.r["sat_ok"], self.r["warnings"])

    def test_gain(self):   # A1*A2 = gm1/(gds2+gds4) * gm6/(gds6+gds7)
        o = self.op
        hand = o["m1"]["gm"] / (o["m2"]["gds"] + o["m4"]["gds"]) * o["m6"]["gm"] / (o["m6"]["gds"] + o["m7"]["gds"])
        self.assertTrue(ratio_ok(10 ** (self.r["gain_dB"] / 20), hand))

    def test_gbw(self):    # gm1 / (2 pi Cc)
        hand = self.op["m1"]["gm"] / (2 * np.pi * 0.633e-12) / 1e6
        self.assertTrue(ratio_ok(self.r["gbw_MHz"], hand))

    def test_slew(self):   # I_tail / Cc, both edges
        hand = self.op["m5"]["id"] / 0.633e-12 / 1e6
        self.assertTrue(ratio_ok(self.r["slew_rise_V_per_us"], hand))
        self.assertTrue(ratio_ok(self.r["slew_fall_V_per_us"], hand))

    def test_swing(self):  # VDD - Vdsat6 - Vdsat7 (6 dB definition is a bit stricter)
        hand = 1.8 - abs(self.op["m6"]["vdsat"]) - abs(self.op["m7"]["vdsat"])
        self.assertTrue(ratio_ok(self.r["swing_V"], hand))

    def test_cmrr(self):   # 2 gm1 gm3 ro5 (ro2||ro4), compared in dB, plus a sanity range
        o = self.op
        hand = 20 * np.log10(2 * o["m1"]["gm"] * o["m3"]["gm"] / o["m5"]["gds"] / (o["m2"]["gds"] + o["m4"]["gds"]))
        self.assertLess(abs(self.r["cmrr_dB"] - hand), 6)
        self.assertTrue(40 < self.r["cmrr_dB"] < 100)

    def test_psrr_in_sensible_range(self):
        self.assertTrue(40 < self.r["psrr_dB"] < 120)

    def test_noise_shape(self):
        # flicker region: BSIM4 ef = 0.84 -> amplitude ~ f^-0.42, i.e. 1k->1M drops ~18x
        drop = self.r["noise_1k_nV"] / self.r["noise_1M_nV"]
        self.assertTrue(10 < drop < 30, drop)

    @unittest.expectedFailure
    def test_noise_thermal_floor(self):
        # KNOWN GAP (Phase 1): textbook 16kT/(3 gm1) * (1 + gm3/gm1) is 3.5x below the
        # 1 MHz value here, because flicker still dominates at 1 MHz for this design. On
        # large-area designs the floor is still 1.5-1.7x the formula; not yet explained.
        o = self.op
        hand = np.sqrt(16 * K_B * T_K / (3 * o["m1"]["gm"]) * (1 + o["m3"]["gm"] / o["m1"]["gm"])) * 1e9
        self.assertTrue(ratio_ok(self.r["noise_1M_nV"], hand))


class TestRz(unittest.TestCase):
    def test_rz_equal_1_over_gm6_improves_pm(self):
        r0 = ns.simulate(KNOWN, analyses=("ac",))[0]
        rz_k = 1 / r0["op"]["m6"]["gm"] / 1e3
        r1 = ns.simulate(KNOWN + [rz_k], analyses=("ac",))[0]
        self.assertGreater(r1["pm_deg"], r0["pm_deg"] + 3)
        # hand: removing the RHP zero gives back atan(GBW / f_z), f_z = gm6 / (2 pi Cc)
        fz = r0["op"]["m6"]["gm"] / (2 * np.pi * 0.633e-12) / 1e6
        hand = np.degrees(np.arctan(r0["gbw_MHz"] / fz))
        self.assertTrue(ratio_ok(r1["pm_deg"] - r0["pm_deg"], hand, 0.3))


class TestRobustness(unittest.TestCase):
    def test_known_design_all_45_pvt_conditions_ok(self):
        res = ns.simulate(KNOWN, ns.pvt_grid())
        bad = [(r["cond"], r["reason"]) for r in res if r["status"] != "ok"]
        self.assertEqual(bad, [])

    def test_random_designs_testbench_failure_rate_below_5pct(self):
        from scipy.stats import qmc
        lo, hi = np.log([1, 0.15, 5, 2, 0.3]), np.log([20, 2, 50, 60, 3])
        u = qmc.LatinHypercube(d=6, seed=1).random(50)
        X = np.exp(lo + u[:, :5] * (hi - lo))
        rz = np.where(u[:, 5] < 1 / 3, 0, (u[:, 5] - 1 / 3) * 1.5 * 5)
        res = ns.simulate([list(x) + [z] for x, z in zip(X, rz)])
        fails = [(r["sizes"], r["reason"]) for r in res if r["status"] == "fail"]
        self.assertLess(len(fails) / len(res), 0.05, fails)


if __name__ == "__main__":
    unittest.main()
