"""
v2 design knobs: gm/ID and L per device group, converted to W with SKY130 lookup tables.

Knobs (12):
  gmid_in,   L_in     input pair M1/M2          gm/ID in 1/V, L in um
  gmid_mir,  L_mir    mirror load M3/M4
  gmid_tail, L_tail   tail M5, and also MB and M7 (same gate voltage and same L, so M7 has
                      the same gm/ID as M5)
  gmid_6,    L_6      second-stage M6
  Itail               tail current, uA
  ratio               W7/W5 = second-stage current / Itail
  Cc, Rz              pF, kOhm (0 = no resistor), as in v1

The table holds the current ID each width carries at a given gm/ID and L (ID/W depends a little on
W, up to about 12% for narrow devices), and W is read back from it. It is made at tt / 27 C, so gm/ID is a nominal target: the W is fixed and ngspice then shows what that
device really does at each corner.

Make the table (under a minute; the result is committed):  python3 -m sim.gmid
"""
import json
import os
import subprocess
import tempfile

import numpy as np

TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gmid_table.json")

KNOBS_V2 = ("gmid_in", "L_in", "gmid_mir", "L_mir", "gmid_tail", "L_tail", "gmid_6", "L_6",
            "Itail", "ratio", "Cc", "Rz")
# Step 3 box (PLAN_PHASE4.md 4.1). The probe ran on a smaller one, kept in bench/probe_v2.py.
BOX_V2 = {"gmid_in": (10.0, 24.0), "L_in": (0.15, 2.0),
          "gmid_mir": (6.0, 18.0), "L_mir": (0.15, 2.0),
          "gmid_tail": (8.0, 22.0), "L_tail": (0.3, 3.0),
          "gmid_6": (6.0, 18.0), "L_6": (0.15, 1.0),
          "Itail": (5.0, 50.0), "ratio": (1.5, 8.0), "Cc": (0.3, 5.0)}
RZ_MAX_K_V2 = 15.0

W_LIMITS = {"n": (0.42, 100.0), "p": (0.42, 100.0)}     # um, range of the SKY130 models
L_GRID = (0.15, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
GMID_GRID = tuple(float(x) for x in np.arange(4.0, 25.01, 0.5))
W_GRID = (0.42, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 40.0, 70.0, 100.0)    # um
VDS_REF = 0.6                   # V, the bias the table is made with


class SizeError(ValueError):
    """The requested knobs need a transistor the models don't cover."""


# ----------------------------------------------------------------------------- making the table
def _sweep(kind, w):
    """ID and gm against VGS for every L in L_GRID, at width w. Returns (vgs, id[L], gm[L]), magnitudes."""
    from sim import ngspice_sim as ns
    ns.ensure_models()
    model, s = (ns.NF, 1) if kind == "n" else (ns.PF, -1)
    net = [f"* gm/ID sweep, {model}", f'.include "{ns.model_file("tt")}"', ".temp 27",
           "vg g 0 0", f"vd d 0 {s * VDS_REF}"]
    net += [f"x{i} d g 0 0 {model} w={w:g} l={L:g}" for i, L in enumerate(L_GRID)]
    vecs = []
    for i in range(len(L_GRID)):
        vecs += [f"@m.x{i}.m{model}[id]", f"@m.x{i}.m{model}[gm]"]
    with tempfile.TemporaryDirectory(prefix="gmid_") as tmp:
        out = os.path.join(tmp, "sweep.txt")
        net += [".control", "save " + " ".join(vecs), f"dc vg 0 {s * 1.8} {s * 0.005}",
                f"wrdata {out} " + " ".join(vecs), ".endc", ".end"]
        path = os.path.join(tmp, "sweep.sp")
        with open(path, "w") as f:
            f.write("\n".join(net) + "\n")
        p = subprocess.run(["ngspice", "-b", path], capture_output=True, text=True, timeout=120,
                           cwd=tmp, stdin=subprocess.DEVNULL)
        if not os.path.exists(out):
            raise RuntimeError("gm/ID sweep failed:\n" + p.stdout[-2000:] + p.stderr[-2000:])
        d = np.abs(np.loadtxt(out))
    return d[:, 0], d[:, 1::4].T, d[:, 3::4].T      # wrdata repeats the x column per vector


def _first_peak(ratio):
    """Index of the first gm/ID peak met coming down from strong inversion (the end of the sweep).
    Short devices have a second rise at almost zero current, where the drain controls the
    leakage; a gm/ID from that side would give an absurdly wide device."""
    best = len(ratio) - 1
    for i in range(len(ratio) - 1, -1, -1):
        if ratio[i] >= ratio[best]:
            best = i
        elif ratio[i] < 0.99 * ratio[best]:
            break
    return best


def make_table():
    """ID/W (uA/um) on a W x L x gm/ID grid, for both types. None = gm/ID not reachable."""
    table = {"W": list(W_GRID), "L": list(L_GRID), "gmid": list(GMID_GRID), "VDS_ref": VDS_REF}
    for kind in ("n", "p"):
        table[kind] = []
        for w in W_GRID:
            _, ids, gms = _sweep(kind, w)
            rows = []
            for i_d, g_m in zip(ids, gms):
                jd, ratio = i_d * 1e6 / w, g_m / np.maximum(i_d, 1e-30)
                k = _first_peak(ratio)               # from here on, gm/ID falls with ID/W
                jd, ratio = jd[k:], np.minimum.accumulate(ratio[k:])
                lj = np.interp(GMID_GRID, ratio[::-1], np.log(jd[::-1]), left=np.nan, right=np.nan)
                rows.append([None if not np.isfinite(v) else round(float(np.exp(v)), 5) for v in lj])
            table[kind].append(rows)
    return table


# ----------------------------------------------------------------------------- using the table
_table = None


def _load():
    global _table
    if _table is None:
        with open(TABLE_PATH) as f:
            t = json.load(f)
        for k in ("n", "p"):
            t[k] = np.log(np.array([[[np.nan if v is None else v for v in r] for r in m] for m in t[k]], float))
        t["logW"], t["logL"], t["gmid"] = np.log(t["W"]), np.log(t["L"]), np.array(t["gmid"])
        _table = t
    return _table


def _log_density(kind, gmid, L):
    """log(ID/W) for every width in the table, interpolated over gm/ID and log(L)."""
    t = _load()
    if not (t["L"][0] - 1e-9 <= L <= t["L"][-1] + 1e-9):
        raise SizeError(f"L = {L:g} um is outside the table ({t['L'][0]:g}-{t['L'][-1]:g} um)")
    if not (t["gmid"][0] <= gmid <= t["gmid"][-1]):
        raise SizeError(f"gm/ID = {gmid:g} is outside the table ({t['gmid'][0]:g}-{t['gmid'][-1]:g} 1/V)")
    out = np.array([np.interp(np.log(L), t["logL"], [np.interp(gmid, t["gmid"], row) for row in m])
                    for m in t[kind]])
    if not np.all(np.isfinite(out)):
        raise SizeError(f"gm/ID = {gmid:g} is not reachable at L = {L:g} um ({kind}-type)")
    return out


def current_density(kind, gmid, L, W):
    """ID/W in uA/um at this gm/ID, L and W."""
    return float(np.exp(np.interp(np.log(W), _load()["logW"], _log_density(kind, gmid, L))))


def width(kind, id_uA, gmid, L):
    """W in um that carries id_uA at this gm/ID and L. Beyond the table's widths it returns the
    W extrapolated at constant ID/W, so the caller can say how far out of range it is."""
    lw = _load()["logW"]
    li = lw + _log_density(kind, gmid, L)           # log of the current at each table width
    x = np.log(id_uA)
    if x <= li[0] or x >= li[-1]:
        k = 0 if x <= li[0] else -1
        return float(np.exp(lw[k] + x - li[k]))
    # first width that carries this much: at a model-bin edge the current can dip a little as W
    # grows, so it is not strictly rising and np.interp(x, li, lw) would not be safe
    k = int(np.argmax(li >= x))
    return float(np.exp(lw[k - 1] + (x - li[k - 1]) / (li[k] - li[k - 1]) * (lw[k] - lw[k - 1])))


def is_v2(s):
    return isinstance(s, dict) and "gmid_in" in s


def as_sizes_v2(s):
    d = {k: float(s[k]) for k in KNOBS_V2[:-1]}
    d["Rz"] = float(s.get("Rz", 0.0))
    return d


def device_sizes_v2(s):
    """v2 knobs -> {device: (W um, L um)}. Raises SizeError instead of clipping a W."""
    s = as_sizes_v2(s)
    half, i2 = s["Itail"] / 2, s["Itail"] * s["ratio"]
    w1 = width("n", half, s["gmid_in"], s["L_in"])
    w3 = width("p", half, s["gmid_mir"], s["L_mir"])
    w5 = width("n", s["Itail"], s["gmid_tail"], s["L_tail"])
    w6 = width("p", i2, s["gmid_6"], s["L_6"])
    dev = {"mb": (w5, s["L_tail"]), "m5": (w5, s["L_tail"]),
           "m1": (w1, s["L_in"]), "m2": (w1, s["L_in"]),
           "m3": (w3, s["L_mir"]), "m4": (w3, s["L_mir"]),
           "m6": (w6, s["L_6"]), "m7": (w5 * s["ratio"], s["L_tail"])}
    for name, (w, _) in dev.items():
        lo, hi = W_LIMITS["p" if name in ("m3", "m4", "m6") else "n"]
        if not lo <= w <= hi:
            raise SizeError(f"{name} needs W = {w:.3g} um, outside the models' {lo:g}-{hi:g} um")
    return dev


if __name__ == "__main__":
    tab = make_table()
    with open(TABLE_PATH, "w") as f:
        json.dump(tab, f)
    for kind in ("n", "p"):
        missing = sum(v is None for m in tab[kind] for r in m for v in r)
        print(f"{kind}: {len(tab['W'])} W x {len(tab['L'])} L x {len(tab['gmid'])} gm/ID, {missing} unreachable points")
    print("wrote", TABLE_PATH)
