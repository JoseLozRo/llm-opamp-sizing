"""Phase 0 + Phase 1 checks for the ngspice testbench.

Run all:   python3 -m unittest -v tests.test_sim
The simulator tests need ngspice and the SKY130 models (see SETUP.md); the whole file
takes about a minute on a 16-core machine.
"""
import hashlib
import os
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np

from sim import ngspice_sim as ns
from spec.check_spec import check_spec, load_spec

# easy seed 7 and medium seed 1 of the paid Phase 4 runs
EASY7 = dict(gmid_in=18.98, L_in=1.257, gmid_mir=10.13, L_mir=1.679, gmid_tail=12.5, L_tail=1.409, gmid_6=15.31,
             L_6=0.6, Itail=13.52, ratio=2.706, Cc=1.972, Rz=10.5)
MEDIUM1 = dict(gmid_in=17.16, L_in=1.643, gmid_mir=12.25, L_mir=0.562, gmid_tail=18.85, L_tail=0.335, gmid_6=14.36,
               L_6=0.8, Itail=15.48, ratio=2.134, Cc=0.8, Rz=9.847)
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


class TestSettlingFromTran(unittest.TestCase):
    """Known curves around 0.9 V: up at 0.1 us, down at 2.1 us, 1 ns input edges."""
    t = np.arange(0, 4.1e-6 + 1e-12, 0.25e-9)

    def curve(self, up, down=None):
        """up / down: normalized response (0 -> 1) as a function of the time since the edge."""
        a, b = self.t - 0.1e-6, self.t - 2.1e-6
        y = np.where(a > 0, up(np.maximum(a, 0)), 0) - np.where(b > 0, (down or up)(np.maximum(b, 0)), 0)
        return 0.895 + 0.01 * y

    def settle(self, *a):
        return ns.settling_from_tran(self.t, self.curve(*a))

    def test_exponential(self):      # e^(-t/tau) = 2% at tau ln 50; time counts from the middle of the edge
        for tau in (10e-9, 100e-9):
            for x in self.settle(lambda t: 1 - np.exp(-t / tau)):
                self.assertAlmostEqual(x, tau * 1e9 * np.log(50) - 0.5, delta=0.05)

    def test_ringing_counts_the_last_time_it_leaves_the_band(self):
        f = lambda t: 1 - np.exp(-t / 50e-9) * np.cos(2 * np.pi * 20e6 * t)
        x = np.arange(0, 1e-6, 1e-11)
        last = x[np.abs(f(x) - 1) > 0.02][-1] * 1e9 - 0.5
        first = x[np.abs(f(x) - 1) <= 0.02][0] * 1e9
        self.assertGreater(last, 5 * first)          # it enters the band long before it settles
        for v in self.settle(f):
            self.assertAlmostEqual(v, last, delta=0.3)

    def test_edges_are_separate(self):
        up, down = self.settle(lambda t: 1 - np.exp(-t / 10e-9), lambda t: 1 - np.exp(-t / 30e-9))
        self.assertAlmostEqual(down / up, 3, delta=0.05)

    def test_never_settling_is_missing(self):
        ring = lambda t: 1 - 0.3 * np.cos(2 * np.pi * 15.3e6 * t)     # doesn't cancel between the edges
        slow = lambda t: 1 - np.exp(-t / 3e-6)
        stuck = lambda t: 0.1 * (1 - np.exp(-t / 10e-9))
        for f in (ring, slow, stuck):
            self.assertTrue(np.isnan(self.settle(f)).all())
        good = lambda t: 1 - np.exp(-t / 10e-9)
        up, down = self.settle(good, ring)
        self.assertTrue(np.isfinite(up) and np.isnan(down))
        jump = np.where(self.t < 0.1e-6 - 1e-12, 0.895, 0.905)         # no point recorded on the edge
        self.assertTrue(np.isnan(ns.settling_from_tran(self.t, jump)[0]))

    def test_a_transient_that_stopped_early_is_missing(self):
        v, n = self.curve(lambda t: 1 - np.exp(-t / 10e-9)), np.searchsorted(self.t, 3e-6)
        up, down = ns.settling_from_tran(self.t[:n], v[:n])
        self.assertTrue(np.isfinite(up) and np.isnan(down))

    def test_slower_edge_wins_and_a_missing_edge_is_never_hidden(self):
        for edges, want in (((20.0, 30.0), 30.0), ((30.0, 20.0), 30.0), ((np.nan, 20.0), np.nan), ((20.0, np.nan), np.nan)):
            with mock.patch.object(ns, "settling_from_tran", return_value=edges), \
                 mock.patch.object(ns, "_ngspice", lambda net, tmp: np.savetxt(os.path.join(tmp, "settle.txt"), np.ones((9, 2)))):
                np.testing.assert_equal(ns.settle_one(KNOWN, ns.NOMINAL), want)
        with mock.patch.object(ns, "_ngspice", lambda net, tmp: ("", True)):      # no output file
            self.assertTrue(np.isnan(ns.settle_one(KNOWN, ns.NOMINAL)))


class TestNetlistUnchanged(unittest.TestCase):
    def test_only_one_measure_line_was_added(self):
        """Hashes of the netlists before gain x frequency was added (commit 367241e)."""
        v2 = dict(gmid_in=17.0, L_in=0.6, gmid_mir=14.0, L_mir=0.3, gmid_tail=17.0, L_tail=1.3, gmid_6=12.0, L_6=0.4,
                  Itail=18.0, ratio=3.0, Cc=2.0, Rz=8.0)
        for s, want in ((KNOWN, "7153652caed60ec2"), (v2, "7cacdacc24832b76")):
            net = ns.build_netlist(ns.as_sizes(s), dict(ns.NOMINAL), ns.ANALYSES, "DATA").replace(ns.MODEL_DIR, "MODELS")
            self.assertEqual(net.count(ns.GAIN_FREQ_MEAS + "\n"), 1)
            net = net.replace(ns.GAIN_FREQ_MEAS + "\n", "")
            self.assertEqual(hashlib.sha256(net.encode()).hexdigest()[:16], want)


# --------------------------------------------------------------------------- simulator
class TestGainFreqCrossings(unittest.TestCase):
    """The simulator's own measure line, in ngspice, on simple circuits with a known gain curve."""

    def measure(self, dc_gain, *stages):
        """dc_gain, then buffered stages: ("rc", f0) or ("lc", f0, Q), a resonance of height Q."""
        L, n = [f"e0 n0 0 in 0 {dc_gain}", "vin in 0 dc 0 ac 1"], 0
        for kind, f0, *q in stages:
            w = 2 * np.pi * f0
            if kind == "rc":
                L += [f"r{n} n{n} m{n} 1k", f"c{n} m{n} 0 {1 / (w * 1e3):.8g}"]
            else:                                    # series R-L, then C: Q = w L / R
                L += [f"r{n} n{n} x{n} 1", f"l{n} x{n} m{n} {q[0] / w:.8g}", f"c{n} m{n} 0 {1 / (w * q[0]):.8g}"]
            L.append(f"e{n + 1} n{n + 1} 0 m{n} 0 1")
            n += 1
        net = "\n".join(["* gain curve", *L, ".control", "ac dec 30 1 10G", f"let mag = vdb(n{n})",
                         "meas ac gain find mag at=1", ns.GAIN_FREQ_MEAS, ".endc", ".end"]) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = ns._ngspice(net, tmp)
        gain = ns._grab(out, "gain")
        self.assertAlmostEqual(gain, 20 * np.log10(dc_gain), delta=0.01)
        return ns.gain_freq(out, gain), ns._grab(out, "fgf")

    def test_one_crossing(self):                     # gain 1000, pole at 10 kHz: 10 MHz
        self.assertAlmostEqual(self.measure(1000, ("rc", 1e4))[0], 10.0, delta=0.02)

    def test_several_crossings_use_the_first_fall(self):
        # falls through 20 dB at 1 MHz, then a resonance at 3 MHz lifts it above 20 dB again
        got, _ = self.measure(1000, ("rc", 1e4), ("lc", 3e6, 30))
        x = np.linspace(0.9e6, 1.5e6, 60001)
        g = 1000 / np.hypot(1, x / 1e4) / np.hypot(1 - (x / 3e6) ** 2, x / 3e6 / 30)
        self.assertGreater(1000 / 300 * 30, 10 * 1.5)                  # the peak does pass 20 dB
        self.assertAlmostEqual(got, 10 * x[np.argmax(g < 10)] / 1e6, delta=0.05)

    def test_gain_below_20_db_is_missing_even_with_a_peak_above(self):
        got, fall = self.measure(5, ("lc", 1e6, 20))                   # 14 dB, peaks at 40 dB
        self.assertTrue(np.isfinite(fall))                             # ngspice does find a fall
        self.assertTrue(np.isnan(got))
        self.assertTrue(np.isnan(self.measure(5, ("rc", 1e4))[0]))     # never above 20 dB

    def test_gain_that_never_falls_to_20_db_is_missing(self):
        self.assertTrue(np.isnan(self.measure(1000, ("rc", 1e12))[0]))

    def test_a_missing_value_changes_no_status(self):
        self.assertTrue(np.isnan(ns.gain_freq("fgf = 1e6", np.nan)))
        op = {d: {p: np.nan for p in ns.OP_PARAMS} for d in ns.DEVICES}
        r = {"power_uW": 100.0, "vout_dc_V": 0.9, "gain_dB": 15.0, "gbw_MHz": 30.0, "pm_deg": 70.0,
             "gain_freq_MHz": np.nan, "op": op}
        self.assertEqual(ns.diagnose(r, "", ("ac",), 1.8)[0], "ok")


class TestReportColumnsOnRealDesigns(unittest.TestCase):
    def test_rz_stretches_the_unity_gain_frequency_only(self):
        for rz, ugf, settle in ((0.0, 9.66, 57.3), (10.5, 33.2, 98.1)):
            k = {**EASY7, "Rz": rz}
            r = ns.run_one(k, analyses=("ac",))
            self.assertTrue(ratio_ok(r["gbw_MHz"], ugf, 0.02))
            self.assertTrue(ratio_ok(r["gain_freq_MHz"], 9.84, 0.02))
            self.assertTrue(ratio_ok(r["gain_freq_MHz"], r["op"]["m1"]["gm"] / (2 * np.pi * k["Cc"] * 1e-12) / 1e6, 0.05))
            self.assertAlmostEqual(ns.measure_settling(k, [ns.NOMINAL])[0], settle, delta=1.0)

    def test_paid_medium_seed_1(self):
        g = [r["gain_freq_MHz"] for r in ns.simulate(MEDIUM1, ns.pvt_grid(), analyses=("ac",))]
        self.assertAlmostEqual(min(g), 18.2, delta=0.1)
        self.assertEqual(sum(x > 20 for x in g), 30)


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
