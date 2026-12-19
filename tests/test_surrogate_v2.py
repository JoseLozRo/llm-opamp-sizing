"""Adding rows to the v2 surrogate must give the same model as a full rebuild.

Run:   python3 -m unittest -v tests.test_surrogate_v2
Uses a small model on synthetic data, so it needs neither the saved model nor any simulation.
"""
import copy
import os
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from surrogate import surrogate_v2 as s2
from surrogate.surrogate import TARGETS, fwd

NOISE = {"gbw_MHz": 3e-3, "pm_deg": 3e-3, "power_uW": 6e-5}     # the real model's range


def values(X):
    """Smooth positive outputs, a different one per key."""
    return {k: 50 + 10 * np.sin(3 * X[:, j] + X[:, j + 1]) + 5 * X[:, j + 2] ** 2 for j, k in enumerate(s2.KEYS)}


class TestAppend(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.X, self.new, self.at = r.random((300, 16)), r.random((45, 16)), r.random((200, 16))
        self.new[40:] = self.X[:5] + 1e-4                 # near copies, as when a design is refined
        kern = {k: ConstantKernel(2.0) * Matern(np.full(16, 1.5), nu=2.5) + WhiteKernel(NOISE.get(k, 1e-2))
                for k in s2.KEYS}
        y = values(self.X)
        self.saved = {"kernels": kern, "X": self.X, "y": {k: fwd(TARGETS[k], y[k]) for k in s2.KEYS}, "sat": None}

    def rebuilt(self, X):
        y = values(X)
        return s2.SurrogateV2({**self.saved, "X": X, "y": {k: fwd(TARGETS[k], y[k]) for k in s2.KEYS}})

    def same(self, a, b):
        pa, pb = a.predict(self.at), b.predict(self.at)
        for k in s2.KEYS:
            np.testing.assert_allclose(pa[k][0], pb[k][0], rtol=1e-7, err_msg=k)
            np.testing.assert_allclose(pa[k][1], pb[k][1], rtol=1e-6, err_msg=k)

    def test_append_equals_full_rebuild(self):
        m = s2.SurrogateV2(self.saved)
        before = m.predict(self.at)["pm_deg"][0]
        m.append(self.new, values(self.new))
        self.same(m, self.rebuilt(np.vstack([self.X, self.new])))
        self.assertGreater(np.abs(m.predict(self.at)["pm_deg"][0] - before).max(), 1e-3)   # it did learn

    def test_ten_rounds_equal_one_full_rebuild(self):
        m = s2.SurrogateV2(self.saved)
        for part in np.array_split(np.arange(45), 10):
            m.append(self.new[part], values(self.new[part]))
        self.same(m, self.rebuilt(np.vstack([self.X, self.new])))

    def test_a_sheet_with_fewer_specs_updates_only_those_outputs(self):
        m, v = s2.SurrogateV2(self.saved), values(self.new)
        m.append(self.new, {k: v[k] for k in ("gain_dB", "power_uW")})
        self.assertEqual({k for k, g in m.gps.items() if len(g.X_train_) == 345}, {"gain_dB", "power_uW"})

    def test_each_run_starts_from_the_original_model(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.joblib")
            joblib.dump(self.saved, path)
            first = s2.SurrogateV2.load(path)
            kept = copy.deepcopy(first.predict(self.at))
            first.append(self.new, values(self.new))
            again = s2.SurrogateV2.load(path)
            self.assertEqual(len(again.gps["pm_deg"].X_train_), 300)
            for k in s2.KEYS:
                np.testing.assert_allclose(again.predict(self.at)[k][0], kept[k][0], rtol=1e-12)

    def test_bad_rows_are_refused_and_change_nothing(self):
        m = s2.SurrogateV2(self.saved)
        v = values(self.new)
        v["psrr_dB"][3] = np.nan
        with self.assertRaises(ValueError):
            m.append(self.new, v)
        self.assertTrue(all(len(g.X_train_) == 300 for g in m.gps.values()))


if __name__ == "__main__":
    unittest.main()
