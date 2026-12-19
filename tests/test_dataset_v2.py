"""Step 3 sampler checks. No ngspice run: simulations are replaced by a stand-in.

Run:   python3 -m unittest -v tests.test_dataset_v2
"""
import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from bench import probe_v2
from sim import gmid
from sim import ngspice_sim as ns
from surrogate import dataset_v2 as dv

REPORT = os.path.join(probe_v2.ROOT, "results/phase4/probe/report.json")


def fake_run(sizes, cond, analyses):
    op = {d: {p: 0.2 for p in ns.OP_PARAMS} for d in ns.DEVICES}
    return {"sizes": ns.as_sizes(sizes), "cond": cond, "status": "ok", "sat_ok": True, "reason": "",
            "warnings": "", "sim_time_s": 0.0, "op": op, "gain_dB": sizes["Itail"]}


def jobs(n):
    grid = ns.pvt_grid()
    out, _ = dv.sample_set(n, 0, seed=900)
    return [(i, i, part, d, grid[i % 45]) for i, (part, d) in enumerate(out)]


class TestBoxAndRule(unittest.TestCase):
    def test_probe_box_is_frozen(self):
        with open(REPORT) as f:
            rep = json.load(f)
        us, skipped = probe_v2.sample(300, 21)
        self.assertEqual(skipped, rep["skipped"])
        first = probe_v2.design_from_coords(us[0])
        saved = dv.probe_designs()[0]["sizes"]
        for k, v in first.items():
            self.assertAlmostEqual(v, saved[k], places=9)

    def test_probe_box_lies_inside_the_step3_box(self):
        for k, (lo, hi) in probe_v2.BOX_PROBE.items():
            self.assertTrue(gmid.BOX_V2[k][0] <= lo and hi <= gmid.BOX_V2[k][1], k)
        self.assertGreater(gmid.RZ_MAX_K_V2, probe_v2.RZ_MAX_PROBE)

    def test_table_covers_every_L_in_the_box(self):
        for k, (lo, hi) in gmid.BOX_V2.items():
            if k.startswith("L_"):
                self.assertTrue(gmid.L_GRID[0] <= lo and hi <= gmid.L_GRID[-1], k)

    def test_headroom_formula_is_the_fixed_one(self):
        # gmid_in = gmid_tail = 10, L = 1 um: a = c = 1, b = d = 0 -> 1 + a + c + aa + cc + ac
        s = {"gmid_in": 10, "L_in": 1, "gmid_tail": 10, "L_tail": 1}
        self.assertAlmostEqual(dv.headroom_est(s), -527.1 + 118.1 + 398.9 + 12.2 - 88.9 - 34.0)
        # with L_in = e and L_tail = e^2: b = 1, d = 2 (all 15 terms)
        s = {"gmid_in": 20, "L_in": np.e, "gmid_tail": 10, "L_tail": np.e ** 2}
        want = (-527.1 + 118.1 * 2 + 24.9 + 398.9 + 5.2 * 2 + 12.2 * 4 - 1.8 - 88.9 - 1.9 * 4
                + 1.9 * 2 - 34.0 * 2 - 0.2 * 4 + 4.2 - 0.4 * 2 - 10.0 * 2)
        self.assertAlmostEqual(dv.headroom_est(s), want)


class TestSampler(unittest.TestCase):
    def test_parts_filter_and_sizes(self):
        out, stats = dv.sample_set(40, 10, seed=901)
        self.assertEqual([p for p, _ in out], ["filtered"] * 40 + ["unfiltered"] * 10)
        for part, d in out:
            self.assertIsNone(dv.reject_reason(d))
            if part == "filtered":
                self.assertGreaterEqual(dv.headroom_est(d), 0)
        self.assertEqual(stats["unfiltered"]["headroom below 0"], 0)
        for st in stats.values():
            self.assertEqual(st["drawn"], sum(v for k, v in st.items() if k != "drawn"))

    def test_same_seed_same_designs(self):
        self.assertEqual(dv.sample_set(5, 5, seed=902)[0], dv.sample_set(5, 5, seed=902)[0])

    def test_designs_too_close_are_replaced(self):
        out, _ = dv.sample_set(5, 5, seed=903)
        near_copy = dict(out[2][1])
        near_copy["Itail"] *= 1.01
        new, stats = dv.sample_set(5, 5, seed=903, avoid=[near_copy])
        self.assertEqual(stats["filtered"]["too close"], 1)
        self.assertNotIn(out[2][1], [d for _, d in new])
        dist = np.linalg.norm(dv.coords([d for _, d in new]) - dv.coords([near_copy]), axis=1)
        self.assertGreaterEqual(dist.min(), dv.MIN_DIST)

    def test_nearpass_designs(self):
        near = dv.nearpass_designs()
        self.assertEqual(len(near), 24)
        self.assertTrue(all(p["near_pass"] for p in near))
        self.assertEqual({p["family"] for p in near}, {23, 237, 257})

    def test_finalists_are_all_in_the_held_out_family(self):
        fams = {p["family"] for p in dv.probe_designs() if p["finalist"]}
        self.assertEqual(fams, {dv.HELD_OUT_FAMILY})


class TestPauseAndResume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.jobs = jobs(30)
        self.ran = []
        for p in (mock.patch.object(dv, "CHUNK", 8), mock.patch("builtins.print"),
                  mock.patch.object(ns, "ensure_models")):
            p.start()
            self.addCleanup(p.stop)

    def go(self, run=None):
        def counted(d, c, a):
            self.ran.append(d["Itail"])
            return (run or fake_run)(d, c, a)
        return dv.generate("train", self.dir, self.jobs, counted, workers=4)

    def assert_complete_once(self):
        d = dv.load("train", self.dir)
        self.assertEqual(d["i"].tolist(), list(range(30)))
        self.assertTrue(np.allclose(d["gain_dB"], [j[3]["Itail"] for j in self.jobs]))

    def test_pause_then_continue(self):
        def pause_soon(d, c, a):
            if len(self.ran) == 3:
                open(dv._pause_file(self.dir), "w").close()
            return fake_run(d, c, a)
        self.assertFalse(self.go(pause_soon))
        self.assertEqual(len(self.ran), 8)                   # the chunk in progress is finished
        self.assertTrue(self.go())
        self.assertEqual(len(self.ran), 30)                  # nothing simulated twice
        self.assert_complete_once()

    def test_pause_in_the_last_chunk_stops_the_next_set(self):
        def pause_at_end(d, c, a):
            if len(self.ran) == 30:
                open(dv._pause_file(self.dir), "w").close()
            return fake_run(d, c, a)
        self.assertTrue(self.go(pause_at_end))
        self.assertFalse(dv.generate("worstcase", self.dir, self.jobs, fake_run, workers=4))
        self.assertEqual(dv._done(dv.path_for("worstcase", self.dir)), set())

    def test_half_written_line_is_redone(self):
        self.go()
        path = dv.path_for("train", self.dir)
        with open(path, "rb+") as f:                          # killed in the middle of a write
            f.truncate(os.path.getsize(path) - 40)
        self.ran.clear()
        self.assertTrue(self.go())
        self.assertEqual(len(self.ran), 1)
        self.assert_complete_once()

    def test_test_set_is_sealed(self):
        with self.assertRaises(PermissionError):
            dv.load("test", self.dir)


if __name__ == "__main__":
    unittest.main()
