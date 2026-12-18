"""Phase 3 quick checks for the surrogate (no ngspice; about 20 s).

Run:  python3 -m unittest -v tests.test_surrogate
The Phase 3 gate itself (MAE, classifier, optimizer) is measured by the step 3 scripts.
"""
import os
import tempfile
import unittest

import numpy as np

from surrogate import dataset
from surrogate import surrogate as sg

HAVE_TRAIN = os.path.exists(dataset.path_for("train"))
KNOWN = [3.27, 0.429, 17.3, 55.4, 0.633, 0.0]


class TestEncoding(unittest.TestCase):
    def rows(self, **kw):
        base = {"W_in": [1.0], "L": [0.15], "Itail": [5.0], "W6": [2.0], "Cc": [0.3], "Rz": [0.0],
                "corner": ["tt"], "temp": [-40.0], "vdd": [1.71]}
        base.update({k: [v] for k, v in kw.items()})
        return base

    def test_box_corners_map_to_0_and_1(self):
        lo = sg.encode(self.rows())[0]
        self.assertTrue(np.allclose(lo, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]))
        hi = sg.encode(self.rows(W_in=20, L=2, Itail=50, W6=60, Cc=3, Rz=5, corner="ff",
                                 temp=125, vdd=1.89))[0]
        self.assertTrue(np.allclose(hi, [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]))

    def test_corner_speeds(self):
        for c, (n, p) in {"tt": (0, 0), "ff": (1, 1), "ss": (-1, -1), "fs": (1, -1), "sf": (-1, 1)}.items():
            x = sg.encode(self.rows(corner=c))[0]
            self.assertEqual((x[6], x[7]), (n, p), c)

    def test_rz_zero_is_zero_and_log_scale(self):
        x = sg.encode(self.rows(Rz=0.0, W_in=np.sqrt(20.0)))[0]   # geometric middle of 1..20
        self.assertEqual(x[5], 0.0)
        self.assertAlmostEqual(x[0], 0.5)

    def test_design_condition_rows_is_design_major(self):
        r = sg.design_condition_rows([KNOWN, KNOWN[:5] + [1.0]], [{"corner": "tt", "temp": 27, "vdd": 1.8},
                                                                  {"corner": "ss", "temp": 125, "vdd": 1.71}])
        self.assertEqual(list(r["Rz"]), [0.0, 0.0, 1.0, 1.0])
        self.assertEqual(list(r["corner"]), ["tt", "ss", "tt", "ss"])


class TestDatasetIds(unittest.TestCase):
    def test_row_numbers_unique_and_design_ids_consistent(self):
        for name in dataset.SETS:
            pairs = dataset.make_pairs(name)
            idx = [i for i, _, _ in pairs]
            self.assertEqual(len(set(idx)), len(idx), name)
            # rows of the same design_id must share the same sizes
            by_design = {}
            for i, d, _ in pairs:
                by_design.setdefault(dataset.design_id_of(name, i), []).append(d)
            for did, ds in by_design.items():
                self.assertTrue(all(x == ds[0] for x in ds), (name, did))
        self.assertEqual(len({dataset.design_id_of("worstcase", i)
                              for i, _, _ in dataset.make_pairs("worstcase")}), 30)


class TestPmPhys(unittest.TestCase):
    def test_hand_value_without_rz(self):
        # known design: GBW 28 MHz, gm6 1.111 mS, Cc 0.633 pF, CL 2 pF
        gbw, gm6, cc = 28e6, 1.111e-3, 0.633e-12
        hand = 90 - np.degrees(np.arctan(gbw / (gm6 / (2 * np.pi * 2e-12)))) \
                  - np.degrees(np.arctan(gbw / (gm6 / (2 * np.pi * cc))))
        self.assertAlmostEqual(sg.pm_phys(28.0, gm6, 0.633, 0.0), hand, places=6)

    def test_guard_at_rz_equal_one_over_gm6(self):
        gm6 = 1.111e-3
        v = sg.pm_phys(28.0, gm6, 0.633, 1 / gm6 / 1e3)
        self.assertTrue(np.isfinite(v))
        only_pole = 90 - np.degrees(np.arctan(28e6 * 2 * np.pi * 2e-12 / gm6))
        self.assertAlmostEqual(float(v), only_pole, places=6)
        near = sg.pm_phys(28.0, gm6, 0.633, np.array([0.9, 0.9001, 0.9002]) * (1 / gm6 / 1e3) / 0.9001)
        self.assertTrue(np.all(np.isfinite(near)))

    def test_lhp_zero_adds_phase(self):
        gm6 = 1.111e-3
        pm = sg.pm_phys(28.0, gm6, 0.633, np.array([0.0, 0.9, 3.0]))
        self.assertTrue(pm[0] < pm[1] < pm[2])


class TestGp(unittest.TestCase):
    def test_recovers_a_smooth_function(self):
        rng = np.random.default_rng(0)
        X = rng.random((250, 10))
        f = lambda X: 3 * np.sin(3 * X[:, 0]) + 2 * X[:, 1] ** 2 - X[:, 3]   # inputs 2,4.. unused
        gp = sg.fit_gp(X, f(X), restarts=0, threads=2)
        Xt = rng.random((200, 10))
        mu, sd = sg.predict_gp(gp, Xt, threads=2)
        self.assertLess(np.mean(np.abs(mu - f(Xt))), 0.05)
        ls = gp.kernel_.k1.k2.length_scale
        self.assertGreater(ls[5], 5 * ls[0])        # learns that input 5 does not matter

    def test_batched_prediction_matches_one_shot(self):
        rng = np.random.default_rng(1)
        X = rng.random((60, 10))
        gp = sg.fit_gp(X, X[:, 0], threads=1)
        Xt = rng.random((23, 10))
        a = sg.predict_gp(gp, Xt, batch=5, threads=1)
        b = gp.predict(Xt, return_std=True)
        self.assertTrue(np.allclose(a[0], b[0]) and np.allclose(a[1], b[1]))


class _Stub(sg.Surrogate):
    """predict() returns hand-set values: power rises with VDD, gain falls with temperature."""

    def __init__(self):
        super().__init__("A")

    def predict(self, X, keys=None):
        n = len(X)
        vdd, temp = X[:, 9], X[:, 8]
        out = {k: (np.zeros(n), np.full(n, 0.1)) for k in sg.TARGETS}
        out["power_uW"] = (np.log10(200 + 50 * vdd), np.full(n, 0.01))
        out["gain_dB"] = (70 - 10 * temp, np.full(n, 1.0))
        out["pm_deg"] = (np.full(n, 65.0), np.full(n, 2.0))
        out["gbw_MHz"] = (np.full(n, np.log10(30.0)), np.full(n, 0.01))
        return out

    def p_valid(self, X):
        return 1 - 0.1 * X[:, 6] ** 2


class TestWorstCase(unittest.TestCase):
    def test_direction_follows_the_spec(self):
        w = _Stub().predict_worst_case([KNOWN], _sheet())[0]
        # '<' power: the HIGHEST value, at the highest VDD
        self.assertAlmostEqual(w["specs"]["power_uW"]["value"], 250.0, places=6)
        self.assertEqual(w["specs"]["power_uW"]["at"]["vdd"], 1.89)
        self.assertAlmostEqual(w["specs"]["power_uW"]["margin"], 50.0, places=6)
        # '>' gain: the LOWEST value, at the highest temperature
        self.assertAlmostEqual(w["specs"]["gain_dB"]["value"], 60.0, places=6)
        self.assertEqual(w["specs"]["gain_dB"]["at"]["temp"], 125.0)
        self.assertAlmostEqual(w["objective"]["value"], 250.0, places=6)
        self.assertAlmostEqual(w["p_valid_min"], 0.9)

    def test_k_sigma_is_pessimistic_in_the_spec_direction(self):
        w0 = _Stub().predict_worst_case([KNOWN], _sheet(), k=0)[0]["specs"]
        w2 = _Stub().predict_worst_case([KNOWN], _sheet(), k=2)[0]["specs"]
        self.assertAlmostEqual(w2["gain_dB"]["value"], w0["gain_dB"]["value"] - 2.0)   # lower
        self.assertGreater(w2["power_uW"]["value"], w0["power_uW"]["value"])          # higher
        self.assertAlmostEqual(w2["power_uW"]["value"], 10 ** (np.log10(250) + 0.02), places=6)

    def test_list_of_one_dict_is_one_design(self):
        d = dict(zip(("W_in", "L", "Itail", "W6", "Cc", "Rz"), KNOWN))
        a = _Stub().predict_worst_case([d], _sheet())
        b = _Stub().predict_worst_case(KNOWN, _sheet())
        self.assertEqual(len(a), 1)
        self.assertEqual(a, b)

    def test_unmodelled_spec_is_an_error(self):
        s = _sheet(); s["specs"] = {"noise_1M_nV": "<30"}
        with self.assertRaises(ValueError):
            _Stub().predict_worst_case([KNOWN], s)


def _sheet():
    return {"name": "t", "goal": "minimize power_uW",
            "specs": {"gain_dB": ">65", "pm_deg": ">60"},
            "constraints": {"power_uW": "<300", "load_pF": 2},
            "conditions": {"corners": ["tt", "ff", "ss"], "temp_C": [-40, 27, 125],
                           "vdd": [1.71, 1.8, 1.89]}}


@unittest.skipUnless(HAVE_TRAIN, "needs surrogate/data/train.csv (python3 -m surrogate.dataset train)")
class TestWithData(unittest.TestCase):
    def test_save_load_roundtrip(self):
        d = {k: v[:150] for k, v in dataset.load("train").items()}
        s = sg.Surrogate("B").fit(d, restarts=0, n_jobs=2)
        with tempfile.TemporaryDirectory() as tmp:
            p = s.save(os.path.join(tmp, "m.joblib"))
            s2 = sg.Surrogate.load(p)
        a = s.predict_worst_case([KNOWN], "medium")[0]
        b = s2.predict_worst_case([KNOWN], "medium")[0]
        self.assertEqual(a, b)

    def test_cv_never_reads_the_test_set(self):
        from unittest import mock
        from surrogate import cv
        seen, real = [], dataset.load

        def spy(name):
            seen.append(name)
            return real(name)

        with mock.patch.object(dataset, "load", side_effect=spy):
            cv.run(folds=2, restarts=0, n_jobs=2, limit=120, out_dir=None, verbose=False)
        self.assertEqual(seen, ["train"])


if __name__ == "__main__":
    unittest.main()
