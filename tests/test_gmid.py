"""Phase 4 step 1 checks: v2 knobs (gm/ID + L -> W) and the unchanged v1 mode.

Run:   python3 -m unittest -v tests.test_gmid
"""
import unittest

import numpy as np
from scipy.stats import qmc

from sim import gmid
from sim import ngspice_sim as ns

KNOWN = [3.27, 0.429, 17.3, 55.4, 0.633]
V1_SUBCKT = """\
.subckt opamp inp inn out vdd vss
iref vdd nb 17.3u
xmb  nb nb vss vss sky130_fd_pr__nfet_01v8 w=4 l=0.429
xm5  tail nb vss vss sky130_fd_pr__nfet_01v8 w=4 l=0.429
xm1  d1 inn tail vss sky130_fd_pr__nfet_01v8 w=3.27 l=0.429
xm2  out1 inp tail vss sky130_fd_pr__nfet_01v8 w=3.27 l=0.429
xm3  d1 d1 vdd vdd sky130_fd_pr__pfet_01v8 w=4 l=0.429
xm4  out1 d1 vdd vdd sky130_fd_pr__pfet_01v8 w=4 l=0.429
xm6  out out1 vdd vdd sky130_fd_pr__pfet_01v8 w=55.4 l=0.429
xm7  out nb vss vss sky130_fd_pr__nfet_01v8 w=16 l=0.429
ccomp out1 out 0.633p
.ends opamp
"""
V2 = {"gmid_in": 16, "L_in": 0.4, "gmid_mir": 11, "L_mir": 0.5, "gmid_tail": 14, "L_tail": 0.6,
      "gmid_6": 11, "L_6": 0.3, "Itail": 15, "ratio": 4, "Cc": 0.6, "Rz": 1.0}


def random_v2(n, seed):
    """The first n designs of a Latin hypercube over the v2 ranges that have a legal W."""
    out = []
    for u in qmc.LatinHypercube(d=12, seed=seed).random(6 * n):
        d = {k: float(np.exp(np.log(lo) + u[j] * np.log(hi / lo)))
             for j, (k, (lo, hi)) in enumerate(gmid.BOX_V2.items())}
        d["Rz"] = float(u[11] * gmid.RZ_MAX_K_V2)
        try:
            ns.device_sizes(d)
        except gmid.SizeError:
            continue
        out.append(d)
        if len(out) == n:
            break
    return out


class TestV1Unchanged(unittest.TestCase):
    def test_v1_netlist_text(self):
        self.assertEqual(ns._subckt(ns.as_sizes(KNOWN)), V1_SUBCKT)


class TestTable(unittest.TestCase):
    def test_width_carries_the_requested_current(self):
        """width() then current_density() gives the current back, over the whole v2 range."""
        rng, n = np.random.default_rng(0), 0
        for _ in range(3000):
            kind = "np"[rng.integers(2)]
            g, L = rng.uniform(6, 22), float(np.exp(rng.uniform(np.log(0.15), np.log(2))))
            i = float(np.exp(rng.uniform(np.log(2.5), np.log(400))))
            try:
                w = gmid.width(kind, i, g, L)
            except gmid.SizeError:
                continue
            if 0.42 <= w <= 100:
                self.assertAlmostEqual(w * gmid.current_density(kind, g, L, w) / i, 1, places=6)
                n += 1
        self.assertGreater(n, 1000)

    def test_first_peak_ignores_the_leakage_branch(self):
        self.assertEqual(gmid._first_peak(np.array([22, 18, 14, 14.5, 15, 12, 6, 3.0])), 4)


class TestV2Sizes(unittest.TestCase):
    def test_groups_share_sizes(self):
        d = ns.device_sizes(ns.as_sizes(V2))
        self.assertEqual(d["m1"], d["m2"])
        self.assertEqual(d["m3"], d["m4"])
        self.assertEqual(d["mb"], d["m5"])
        self.assertAlmostEqual(d["m7"][0] / d["m5"][0], V2["ratio"])
        self.assertEqual(d["m7"][1], d["m5"][1])

    def test_too_wide_is_rejected_not_clipped(self):
        with self.assertRaises(gmid.SizeError) as e:
            ns.device_sizes(ns.as_sizes({**V2, "gmid_6": 15, "Itail": 50, "ratio": 8}))
        self.assertIn("m6 needs W", str(e.exception))
        with self.assertRaises(gmid.SizeError):               # the batch stops before any run
            ns.simulate([V2, {**V2, "gmid_6": 15, "Itail": 50, "ratio": 8}])


class TestV2Simulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.res = ns.simulate(random_v2(20, seed=3), analyses=("ac",))

    def test_designs_simulate(self):
        self.assertEqual([r["reason"] for r in self.res if r["status"] == "fail"], [])

    def test_table_matches_ngspice_within_10pct(self):
        """In-circuit gm/ID of every saturated device against the table at the current that
        device really carries. (The current itself can differ from the request when M5 has
        too little headroom; that is the circuit, not the table.)"""
        n = 0
        for r in self.res:
            if r["status"] != "ok":
                continue
            for dev in ("m1", "m3", "m5", "m6", "m7"):
                p, (w, L) = r["op"][dev], r["devices"][dev]
                if abs(p["vds"]) < abs(p["vdsat"]) + 0.05:
                    continue
                kind = "p" if dev in ("m3", "m6") else "n"
                g = abs(p["gm"] / p["id"])
                # compare as gm/ID: find the table's gm/ID at the real ID/W
                grid = np.arange(4.0, 25.0, 0.05)
                dens = []
                for x in grid:
                    try:
                        dens.append(gmid.current_density(kind, x, L, w))
                    except gmid.SizeError:
                        dens.append(np.nan)
                dens = np.array(dens)
                m = np.isfinite(dens)
                tab = np.interp(np.log(abs(p["id"]) * 1e6 / w), np.log(dens[m])[::-1], grid[m][::-1])
                self.assertLess(abs(g / tab - 1), 0.10, (dev, r["sizes"], g, tab))
                n += 1
        self.assertGreater(n, 60)


if __name__ == "__main__":
    unittest.main()
