"""
Full testbench for a SKY130 two-stage Miller op-amp, run with ngspice.

One ngspice run = one design at one PVT condition (corner, temperature, supply).
The op-amp is a .subckt; the netlist holds up to three copies of it, each with its
own supply so they don't disturb each other:

  A  open loop      DC feedback through a 1 TH inductor (closed at DC, open for AC).
                    -> operating point, power, gain/GBW/PM, CMRR, PSRR, input noise
  B  unity buffer   out tied to inn, step on the input
                    -> slew rate (rising and falling edge)
  C  no feedback    differential DC sweep of a few mV
                    -> output swing (range where gain is within 6 dB of its peak)

Design knobs, v1 (units):  W_in um, L um, Itail uA, W6 um, Cc pF, Rz kOhm (0 = no resistor)
Design knobs, v2: gm/ID and L per device group plus currents, a dict; see sim/gmid.py.
Topology: NMOS input pair M1/M2, PMOS mirror load M3/M4, NMOS tail M5 mirrored from an
ideal reference current through MB, PMOS common-source 2nd stage M6, NMOS sink M7
(W=16 vs 4, so ~4x the tail current), Miller cap Cc (+ optional Rz in series) from
out1 to out, 2 pF load. VCM = VDD/2.

Main entry points:
  simulate(sizes, conditions)  -> list of result dicts (one per design x condition)
  measure_settling(sizes, conditions) -> small-signal settling time, for reports only
  pvt_grid()                   -> the 45 conditions of the medium spec sheet
  simulate_legacy(X)           -> old interface: N x 4 array [gain, log10 GBW, PM, power]
"""
import itertools
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sim import gmid

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
MODEL_DIR = os.environ.get("SKY130_MODEL_DIR", os.path.join(_ROOT, "pdk/fd_pr/models"))
TT_TEMPLATE = os.path.join(_HERE, "mini_tt.spice")

NF, PF = "sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8"
CORNERS = ("tt", "ff", "ss", "fs", "sf")
KNOBS = ("W_in", "L", "Itail", "W6", "Cc", "Rz")
ANALYSES = ("ac", "cmrr", "psrr", "noise", "slew", "swing")
NOMINAL = {"corner": "tt", "temp": 27.0, "vdd": 1.8}
LOAD_PF = 2.0
SLEW_STEP_V = 0.6         # inverting-amp step: output swings VCM+0.3 V <-> VCM-0.3 V
SLEW_R = "100k"           # input and feedback resistors of the gain -1 slew test
SLEW_LEVEL_S = 0.05e-6    # output levels before and after an edge: mean over this long
SLEW_MIN_TRAVEL = 0.5     # an edge that covers less of the step than this is not measured
SLEW_WINDOW = (0.2, 0.8)  # slew = average slope between these fractions of the step
SLEW_END_S = 4.2e-6       # the transient runs to here; a shorter one means the simulator stopped early
RIPPLE_WINDOW_S = 0.5e-6  # residual ripple: looked for in the last part of each output state
RIPPLE_MAX = 0.1          # more ripple than this fraction of the step = the output oscillates
SETTLE_STEP_V = 0.01      # unity-gain buffer, output steps VCM-5 mV <-> VCM+5 mV: small signal
SETTLE_BAND = 0.02        # settled = stays within this fraction of the step around the final level
SETTLE_EDGE_S = 2e-6      # time for each edge; the output level is the mean over the last SLEW_LEVEL_S
GAIN_FREQ_DB = 20.0       # gain x frequency is taken where the gain has fallen to this
SWING_COARSE_V = 0.3      # coarse sweep +-0.3 V finds where the output crosses VCM
SWING_POINTS = 4000       # fine sweep resolution
BAD_OP_V = 0.1            # copy A output this far from VCM at DC = operating point broken
TIMEOUT_S = 120

# device name -> (model, is_pmos); used for the operating-point readout
DEVICES = {"mb": NF, "m1": NF, "m2": NF, "m3": PF, "m4": PF, "m5": NF, "m6": PF, "m7": NF}
OP_PARAMS = ("id", "gm", "gds", "vgs", "vds", "vth", "vdsat")

# ngspice messages that mean the solver got into trouble
_CONVERGENCE_MSGS = ("singular matrix", "timestep too small", "iteration limit",
                     "gmin stepping failed", "source stepping failed", "no convergence")


# ----------------------------------------------------------------------------- models
_model_lock = threading.Lock()


def ensure_models():
    """Write pdk/.../models/mini_<corner>.spice for every corner, from sim/mini_tt.spice.

    The official sky130 corner libraries (models/corners/<c>.spice) load, for our two
    devices, the nfet <c>.pm3 file and the pfet <c>.corner file. mini_tt does the same
    for tt, so the other corners only differ by the corner name in those two file names.
    """
    with _model_lock:
        with open(TT_TEMPLATE) as f:
            tt = f.read()
        for c in CORNERS:
            path = os.path.join(MODEL_DIR, f"mini_{c}.spice")
            text = tt.replace("__tt.", f"__{c}.").replace("minimal sky130 tt", f"minimal sky130 {c}")
            current = None
            if os.path.exists(path):
                with open(path) as f:
                    current = f.read()
            if current != text:
                with open(path, "w") as f:
                    f.write(text)


def model_file(corner):
    if corner not in CORNERS:
        raise ValueError(f"unknown corner {corner!r}; use one of {CORNERS}")
    return os.path.join(MODEL_DIR, f"mini_{corner}.spice")


# ----------------------------------------------------------------------------- inputs
def pvt_grid(corners=CORNERS, temps=(-40.0, 27.0, 125.0), vdds=(1.71, 1.8, 1.89)):
    """All combinations of corner x temperature x supply, as a list of condition dicts."""
    return [{"corner": c, "temp": float(t), "vdd": float(v)}
            for c, t, v in itertools.product(corners, temps, vdds)]


def as_sizes(s):
    """Accept a dict with KNOBS keys or a sequence of 5 (Rz = 0) or 6 numbers (v1), or a
    dict with the v2 knobs (gmid.KNOBS_V2)."""
    if gmid.is_v2(s):
        return gmid.as_sizes_v2(s)
    if isinstance(s, dict):
        d = {k: float(s[k]) for k in KNOBS[:5]}
        d["Rz"] = float(s.get("Rz", 0.0))
        return d
    s = list(s)
    if len(s) not in (5, 6):
        raise ValueError(f"sizes need 5 or 6 values {KNOBS}, got {len(s)}")
    return {k: float(v) for k, v in zip(KNOBS, s + [0.0] * (6 - len(s)))}


def as_design_list(x):
    """One design (dict, or a flat list of 5-6 numbers) -> [design]; a list of designs
    (dicts or number lists) -> the same list. A list of dicts is NOT one design."""
    if isinstance(x, dict):
        return [x]
    x = list(x)
    if x and all(isinstance(v, (int, float, np.integer, np.floating)) for v in x):
        return [x]
    return x


# ----------------------------------------------------------------------------- netlist
def device_sizes(sz):
    """{device: (W um, L um)} for a v1 or v2 design. v1: one L for all, fixed W except the
    input pair and M6. v2: from gm/ID; raises gmid.SizeError if a W is out of range."""
    if gmid.is_v2(sz):
        return gmid.device_sizes_v2(sz)
    L = sz["L"]
    return {"mb": (4, L), "m5": (4, L), "m1": (sz["W_in"], L), "m2": (sz["W_in"], L),
            "m3": (4, L), "m4": (4, L), "m6": (sz["W6"], L), "m7": (16, L)}


def _subckt(sz):
    wl = {d: f"w={w:.6g} l={l:.6g}" for d, (w, l) in device_sizes(sz).items()}
    rz = sz["Rz"]
    if rz > 0:   # nulling resistor in series with the Miller cap
        comp = f"rz out1 nz {rz:.6g}k\nccomp nz out {sz['Cc']:.6g}p"
    else:        # Rz = 0: plain Miller cap, exactly the original circuit
        comp = f"ccomp out1 out {sz['Cc']:.6g}p"
    return f"""\
.subckt opamp inp inn out vdd vss
iref vdd nb {sz['Itail']:.6g}u
xmb  nb nb vss vss {NF} {wl['mb']}
xm5  tail nb vss vss {NF} {wl['m5']}
xm1  d1 inn tail vss {NF} {wl['m1']}
xm2  out1 inp tail vss {NF} {wl['m2']}
xm3  d1 d1 vdd vdd {PF} {wl['m3']}
xm4  out1 d1 vdd vdd {PF} {wl['m4']}
xm6  out out1 vdd vdd {PF} {wl['m6']}
xm7  out nb vss vss {NF} {wl['m7']}
{comp}
.ends opamp
"""


# frequency where the gain falls through 20 dB for the first time; mag = gain in dB
GAIN_FREQ_MEAS = f"meas ac fgf when mag={GAIN_FREQ_DB:g} fall=1"


def build_netlist(sz, cond, analyses, datadir):
    vdd, vcm = cond["vdd"], cond["vdd"] / 2
    parts = [f"* two-stage miller opamp, {cond['corner']} {cond['temp']}C {vdd}V",
             f'.include "{model_file(cond["corner"])}"',
             f".temp {cond['temp']:.6g}",
             _subckt(sz),
             # copy A: open loop; inn is held at the input's DC level through lfb, and
             # AC-tied to the common-mode node through cfb (so a CM test moves both inputs)
             f"vdda vdda 0 {vdd:.6g}",
             f"vcma cma 0 {vcm:.6g}",
             "vin inpa cma dc 0 ac 1",
             "lfb outa inna 1T",
             "cfb inna cma 1T",
             "xa inpa inna outa vdda 0 opamp",
             f"cla outa 0 {LOAD_PF}p"]
    if "slew" in analyses:
        # copy B: inverting amplifier, gain -1. Both op-amp inputs stay at VCM while the
        # output steps, so the test does not depend on the input common-mode range (a
        # unity-gain buffer would drag the inputs along with the step).
        h = SLEW_STEP_V / 2
        parts += [f"vddb vddb 0 {vdd:.6g}",
                  f"vcmb cmb 0 {vcm:.6g}",
                  f"vstep inb 0 pulse({vcm - h:.6g} {vcm + h:.6g} 0.1u 1n 1n 2u 10u)",
                  f"rinb inb innb {SLEW_R}",
                  f"rfb outb innb {SLEW_R}",
                  "xb cmb innb outb vddb 0 opamp",
                  f"clb outb 0 {LOAD_PF}p"]
    if "swing" in analyses:  # copy C: no feedback, swept differential input
        parts += [f"vddc vddc 0 {vdd:.6g}",
                  f"vcmc cmc 0 {vcm:.6g}",
                  "vdc inpc cmc dc 0",
                  "xc inpc cmc outc vddc 0 opamp",
                  f"clc outc 0 {LOAD_PF}p"]

    ctl = [".control", "op",
           f"let power_uw = {vdd:.6g}*abs(i(vdda))*1e6",
           "let vouta = v(outa)",
           "print power_uw vouta"]
    for dev, model in DEVICES.items():
        for p in OP_PARAMS:
            ctl.append(f"let {dev}_{p} = @m.xa.x{dev}.m{model}[{p}]")
        ctl.append("print " + " ".join(f"{dev}_{p}" for p in OP_PARAMS))

    # differential AC (always run: CMRR and PSRR are relative to this gain)
    ctl += ["ac dec 30 1 10G",
            "let mag = vdb(outa)",
            "let ph = 180/pi*cph(v(outa))",
            "meas ac gain find mag at=1",
            "meas ac ugf when mag=0",
            "meas ac phu find ph when mag=0",
            GAIN_FREQ_MEAS]
    if "cmrr" in analyses:   # same AC signal on both inputs, read the output at 1 Hz
        ctl += ["alter @vin[acmag]=0", "alter @vcma[acmag]=1",
                "ac lin 1 1 1", "let gcm = db(v(outa))", "print gcm",
                "alter @vcma[acmag]=0", "alter @vin[acmag]=1"]
    if "psrr" in analyses:   # DC PSRR: AC signal on VDD only, read the output at 1 Hz
        ctl += ["alter @vin[acmag]=0", "alter @vdda[acmag]=1",
                "ac lin 1 1 1", "let gdd = db(v(outa))", "print gdd",
                "alter @vdda[acmag]=0", "alter @vin[acmag]=1"]
    if "noise" in analyses:  # input-referred noise at 1k, 10k, 100k, 1M Hz
        ctl += ["noise v(outa) vin dec 1 1k 1Meg",
                "setplot previous",   # spectrum plot (the newest one is the integrated noise)
                "let noise_1k = inoise_spectrum[0]*1e9",
                "let noise_1m = inoise_spectrum[3]*1e9",
                "print noise_1k noise_1m"]
    if "slew" in analyses:   # output falls at t = 0.1 us and rises at t = 2.1 us
        ctl += [f"tran 1n {SLEW_END_S * 1e6:g}u 0 2n",
                f"wrdata {os.path.join(datadir, 'slew.txt')} v(outb)"]
    if "swing" in analyses:
        # pass 1: coarse sweep finds the input where the output crosses VCM, and the peak
        # gain. pass 2: fine sweep centred there, wide enough (2*VDD/gain each side) to see
        # the gain fall off at both ends, whatever the design's gain and offset are.
        ctl += [f"dc vdc {-SWING_COARSE_V} {SWING_COARSE_V} 1e-4",
                f"meas dc swc when v(outc)={vcm:.6g}",
                "let swg = vecmax(deriv(v(outc)))",
                f"let swa = swc - 2*{vdd:.6g}/swg",
                f"let swb = swc + 2*{vdd:.6g}/swg",
                f"let sws = (swb - swa)/{SWING_POINTS}",
                "print swc swg",
                "dc vdc $&swa $&swb $&sws",
                f"wrdata {os.path.join(datadir, 'swing.txt')} v(outc)"]
    ctl += [".endc", ".end"]
    return "\n".join(parts + ctl) + "\n"


# ----------------------------------------------------------------------------- parsing
def _grab(out, key):
    m = re.search(rf"^{key}\s*=\s*([-+0-9.eE]+)", out, re.M | re.I)
    return float(m.group(1)) if m else np.nan


def gain_freq(out, gain_dB):
    """True gain x frequency (MHz): 10 x the frequency where the gain falls to 20 dB.

    Unlike the unity-gain frequency it is not stretched by a large Rz. If the gain peaks and
    crosses 20 dB several times, the first fall counts (the lowest, so the cautious value).
    NaN if the gain is not above 20 dB at 1 Hz (a later fall would belong to a peak) or never
    falls to 20 dB. A missing value never changes a result's status: no sheet uses it."""
    if not gain_dB > GAIN_FREQ_DB:
        return np.nan
    return 10 ** (GAIN_FREQ_DB / 20) * _grab(out, "fgf") / 1e6


def swing_from_sweep(vin, vout, drop_db=6.0):
    """Output range over which the DC gain dVout/dVin stays within drop_db of its peak.

    Returns (swing, out_low, out_high, peak_gain). The region is the contiguous run of
    points around the peak, so a second hump elsewhere in the sweep is ignored.
    """
    g = np.gradient(vout, vin)
    k = int(np.argmax(g))
    if not np.isfinite(g[k]) or g[k] <= 0:
        return np.nan, np.nan, np.nan, np.nan
    ok = g >= g[k] * 10 ** (-drop_db / 20)
    a = k
    while a > 0 and ok[a - 1]:
        a -= 1
    b = k
    while b < len(ok) - 1 and ok[b + 1]:
        b += 1
    if a == 0 or b == len(ok) - 1:   # gain never dropped: the sweep was too narrow
        return np.nan, np.nan, np.nan, g[k]
    lo, hi = vout[a], vout[b]
    return hi - lo, lo, hi, g[k]


def slew_from_tran(t, v, step=SLEW_STEP_V, t_fall=0.1e-6, t_rise=2.1e-6):
    """Slew rate (V/us) of the falling and rising output edges of the gain -1 test.

    Slew rate = average slope while the output travels from 20% to 80% of its step. The step is
    taken between the levels the output really has before the edge and settles at after it (mean
    over SLEW_LEVEL_S), because an offset shifts both. The average is used, not the steepest
    slope: a large Rz makes the output jump by about Itail x Rz first, and the steepest slope
    picks up that jump (PLAN_PHASE4.md 4.10; Phase 4 runs used the steepest slope).
    Returns (fall, rise); NaN for an edge that covers less than SLEW_MIN_TRAVEL of the step.
    """
    new = np.r_[True, np.diff(t) > 0]      # ngspice can write the same time twice at a breakpoint
    t, v = t[new], v[new]
    lo, hi = SLEW_WINDOW

    def level(t_end):
        return float(np.mean(np.interp(np.linspace(t_end - SLEW_LEVEL_S, t_end, 101), t, v)))

    def edge(t0, t1, sign):
        start, end = level(t0), level(t1)
        if not sign * (end - start) >= SLEW_MIN_TRAVEL * step:
            return np.nan
        m = (t > t0) & (t <= t1)
        tt, frac = np.r_[t0, t[m]], np.r_[0.0, (v[m] - start) / (end - start)]

        def first(x):                      # time the output first reaches this fraction
            if not np.any(frac >= x):
                return np.nan
            k = int(np.argmax(frac >= x))
            return tt[k - 1] + (tt[k] - tt[k - 1]) * (x - frac[k - 1]) / (frac[k] - frac[k - 1])
        return float((hi - lo) * abs(end - start) / (first(hi) - first(lo))) / 1e6

    return edge(t_fall, t_rise, -1), edge(t_rise, t[-1], 1)


def residual_ripple(t, v, ends=(2.1e-6, SLEW_END_S)):
    """Largest back-and-forth movement (V) of the output at the end of its two states.

    In each window: the smaller of the largest rise and the largest drop. A settled output and
    one still slewing in one direction give about 0; an oscillation gives its peak-to-peak."""
    out = []
    for e in ends:
        w = v[(t >= e - RIPPLE_WINDOW_S) & (t <= e)]
        if len(w) < 3:
            return np.nan
        out.append(min(np.max(w - np.minimum.accumulate(w)), np.max(np.maximum.accumulate(w) - w)))
    return float(max(out))


def settling_from_tran(t, v, step=SETTLE_STEP_V, edges=(0.1e-6, 0.1e-6 + SETTLE_EDGE_S)):
    """Settling times (ns) of the rising and falling edge: from the middle of the 1 ns input edge
    until the output last leaves the +-2% band around the level it really settles at.

    NaN for an edge that covers less than half the step, is cut short, or is still leaving the
    band while its final level is measured (slow or ringing: it has no settling time)."""
    new = np.r_[True, np.diff(t) > 0]
    t, v = t[new], v[new]

    def level(t_end):
        return float(np.mean(np.interp(np.linspace(t_end - SLEW_LEVEL_S, t_end, 101), t, v)))

    def edge(t0, sign):
        t1 = t0 + SETTLE_EDGE_S
        if not t[-1] >= t1 - 1e-12:
            return np.nan
        start, end = level(t0), level(t1)
        if not sign * (end - start) >= 0.5 * step:
            return np.nan
        m = (t >= t0) & (t <= t1)
        tt, err = t[m], np.abs(v[m] - end) / abs(end - start)
        outside = np.flatnonzero(err > SETTLE_BAND)
        if not len(outside):                   # no point of the edge itself: nothing to time
            return np.nan
        k = int(outside[-1])
        if k + 1 >= len(tt) or tt[k + 1] > t1 - SLEW_LEVEL_S:
            return np.nan
        cross = tt[k] + (tt[k + 1] - tt[k]) * (err[k] - SETTLE_BAND) / (err[k] - err[k + 1])
        return float(cross - t0 - 0.5e-9) * 1e9

    return edge(edges[0], 1), edge(edges[1], -1)


def worst_slew(fall, rise):
    """The slower edge; NaN if either edge is missing. (Python's min(5, nan) is 5.)"""
    return float(np.minimum(fall, rise))


def parse_output(out, sz, cond, analyses, datadir):
    r = {"power_uW": _grab(out, "power_uw"), "vout_dc_V": _grab(out, "vouta")}
    op = {}
    for dev in DEVICES:
        op[dev] = {p: _grab(out, f"{dev}_{p}") for p in OP_PARAMS}
    r["op"] = op

    gain, ugf, phu = _grab(out, "gain"), _grab(out, "ugf"), _grab(out, "phu")
    pm = (180 + phu + 180) % 360 - 180 if np.isfinite(phu) else np.nan  # wrap to (-180, 180]
    r.update(gain_dB=gain, gbw_MHz=ugf / 1e6, pm_deg=pm, gain_freq_MHz=gain_freq(out, gain))
    if "cmrr" in analyses:
        r["cmrr_dB"] = gain - _grab(out, "gcm")
    if "psrr" in analyses:
        r["psrr_dB"] = gain - _grab(out, "gdd")
    if "noise" in analyses:
        r["noise_1k_nV"] = _grab(out, "noise_1k")
        r["noise_1M_nV"] = _grab(out, "noise_1m")
    if "slew" in analyses:
        path = os.path.join(datadir, "slew.txt")
        fall = rise = ripple = np.nan
        if os.path.exists(path):
            d = np.loadtxt(path, ndmin=2)
            if len(d) > 3:
                fall, rise = slew_from_tran(d[:, 0], d[:, 1])
                ripple = residual_ripple(d[:, 0], d[:, 1])
                r["_tran_done"] = bool(d[-1, 0] >= 0.999 * SLEW_END_S and np.isfinite(d).all())
        r["slew_fall_V_per_us"], r["slew_rise_V_per_us"] = fall, rise
        r["slew_V_per_us"], r["slew_ripple_V"] = worst_slew(fall, rise), ripple
    if "swing" in analyses:
        path = os.path.join(datadir, "swing.txt")
        sw = (np.nan,) * 4
        if os.path.exists(path):
            d = np.loadtxt(path, ndmin=2)
            if len(d) > 3:
                sw = swing_from_sweep(d[:, 0], d[:, 1])
        r["swing_V"], r["out_low_V"], r["out_high_V"], r["dc_gain_peak"] = sw
        r["_swing_cross"] = _grab(out, "swc")
    return r


def diagnose(r, out, analyses, vdd):
    """Return (status, reasons, warnings).

    ok      every requested measurement was made.
    bad_op  the simulation ran fine, but the design is broken. Either its DC operating point:
            the open-loop copy's output sits far from VCM (e.g. M6 cannot source M7's
            current, so the output is stuck near ground), and no number means anything.
            Or its step response: the transient ran to the end, but the output oscillates or
            doesn't complete the step, so slew has no meaning. A design failure, not a
            simulator failure.
    fail    the simulator or testbench could not produce a requested measurement for a
            design whose operating point looks sane; reasons say why.
    warnings: the numbers are valid but something is off, e.g. a transistor is not in
            saturation at the operating point.
    """
    low = out.lower()
    reasons, warnings = [], []
    conv = [m for m in _CONVERGENCE_MSGS if m in low]

    if not np.isfinite(r["power_uW"]):
        reasons.append("no operating point" + (f" (convergence error: {', '.join(conv)})" if conv else ""))
        r["sat_ok"] = False
        return "fail", reasons, warnings

    bad = [d for d, p in r["op"].items()
           if np.isfinite(p["vds"]) and np.isfinite(p["vdsat"]) and abs(p["vds"]) < abs(p["vdsat"])]
    if bad:
        warnings.append("not saturated: " + ", ".join(bad))
    r["sat_ok"] = not bad

    vcm, vo = vdd / 2, r["vout_dc_V"]
    if np.isfinite(vo) and abs(vo - vcm) > BAD_OP_V:
        why = ("M6 cannot source the current M7 sinks" if vo < vcm
               else "M7 cannot sink the current M6 sources")
        reasons.append(f"DC operating point broken: output stuck at {vo:.2f} V instead of "
                       f"~{vcm:.2f} V ({why})" + (f"; not saturated: {', '.join(bad)}" if bad else ""))
        return "bad_op", reasons, warnings
    if np.isfinite(r["gain_dB"]) and r["gain_dB"] <= 0:
        reasons.append(f"amplifier has no gain: {r['gain_dB']:.1f} dB at 1 Hz"
                       + (f"; not saturated: {', '.join(bad)}" if bad else ""))
        return "bad_op", reasons, warnings

    if not np.isfinite(r["gain_dB"]):
        reasons.append("AC analysis failed")
    elif not np.isfinite(r["gbw_MHz"]):
        if r["gain_dB"] <= 0:
            reasons.append(f"no UGF found: gain at 1 Hz is {r['gain_dB']:.1f} dB (<= 0)")
        else:
            reasons.append("no UGF found: gain stays above 0 dB up to 10 GHz")
    elif not np.isfinite(r["pm_deg"]):
        reasons.append("phase at UGF not found")
    for key, label in (("cmrr_dB", "CMRR"), ("psrr_dB", "PSRR"), ("noise_1k_nV", "noise")):
        if key in r and not np.isfinite(r[key]):
            reasons.append(f"{label} not measured")
    broken_step = None
    if "slew" in analyses:
        ringing = r.get("slew_ripple_V", np.nan) > RIPPLE_MAX * SLEW_STEP_V
        if r.get("_tran_done") and (ringing or not np.isfinite(r["slew_V_per_us"])):
            broken_step = "slew not measured: output oscillates or doesn't complete the step"
            if ringing:
                broken_step += f" (ripple {r['slew_ripple_V']:.2f} V after settling time)"
        elif not np.isfinite(r["slew_V_per_us"]):
            reasons.append("slew not measured: the transient stopped early or gave no usable data")
    if "swing" in analyses and not np.isfinite(r["swing_V"]):
        if not np.isfinite(r.get("_swing_cross", np.nan)):
            reasons.append(f"swing not measured: output never crossed VDD/2 within the "
                           f"+-{SWING_COARSE_V} V input sweep")
        else:
            reasons.append("swing not measured: gain did not fall 6 dB at both ends of the fine sweep")
    if broken_step and not reasons:
        return "bad_op", [broken_step], warnings
    if reasons and conv:
        reasons.append(f"ngspice reported: {', '.join(conv)}")
    return ("fail" if reasons else "ok"), reasons, warnings


# ----------------------------------------------------------------------------- running
def _ngspice(net, tmp):
    """Run one netlist in the folder tmp. Returns (text output, timed out)."""
    path = os.path.join(tmp, "tb.sp")
    with open(path, "w") as f:
        f.write(net)
    # The system spinit sets num_threads=8. With many ngspice runs in parallel those
    # threads spin-wait on each other and every run stalls, so use one thread per run
    # and get the parallelism from running several runs at once instead.
    with open(os.path.join(tmp, ".spiceinit"), "w") as f:
        f.write("set num_threads=1\n")
    try:
        p = subprocess.run(["ngspice", "-b", path], capture_output=True, text=True,
                           timeout=TIMEOUT_S, cwd=tmp, stdin=subprocess.DEVNULL)
        return p.stdout + "\n" + p.stderr, False
    except subprocess.TimeoutExpired as e:
        return (e.stdout or "") if isinstance(e.stdout, str) else "", True


def run_one(sizes, cond=None, analyses=ANALYSES, debug_dir=None):
    """Simulate one design at one condition. Returns a result dict."""
    sz = as_sizes(sizes)
    cond = {**NOMINAL, **(cond or {})}
    analyses = tuple(analyses)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="opamp_") as tmp:
        net = build_netlist(sz, cond, analyses, tmp)
        out, timed_out = _ngspice(net, tmp)
        r = parse_output(out, sz, cond, analyses, tmp)
        if timed_out:
            status, reasons, warnings = "fail", [f"timeout after {TIMEOUT_S} s"], []
            r.setdefault("sat_ok", False)
        else:
            status, reasons, warnings = diagnose(r, out, analyses, cond["vdd"])
        r.pop("_swing_cross", None)
        r.pop("_tran_done", None)
        if status == "fail" and debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            tag = f"{cond['corner']}_{cond['temp']:g}C_{cond['vdd']:g}V_{abs(hash(str(sz))) % 10**8}"
            shutil.copy(os.path.join(tmp, "tb.sp"), os.path.join(debug_dir, tag + ".sp"))
            with open(os.path.join(debug_dir, tag + ".log"), "w") as f:
                f.write(out)
    if gmid.is_v2(sz):
        r["devices"] = device_sizes(sz)
    r.update(sizes=sz, cond=cond, status=status, reason="; ".join(reasons),
             warnings="; ".join(warnings), sim_time_s=time.time() - t0)
    return r


def simulate(sizes, conditions=None, analyses=ANALYSES, workers=None, debug_dir=None):
    """Simulate every design at every condition, in parallel.

    sizes:      one design or a list of designs (v1: dict, or [W_in, L, Itail, W6, Cc(, Rz)];
                v2: dict). A v2 design that needs an impossible W raises before any run.
    conditions: list of {"corner", "temp", "vdd"} dicts; default = nominal tt/27C/1.8V
    analyses:   subset of ANALYSES; "ac" (gain, GBW, PM, power) always runs
    Returns a flat list of result dicts, ordered design-major (all conditions of design 0,
    then design 1, ...).
    """
    sizes = as_design_list(sizes)
    conditions = conditions or [NOMINAL]
    bad = set(analyses) - set(ANALYSES)
    if bad:
        raise ValueError(f"unknown analyses {bad}; choose from {ANALYSES}")
    for s in sizes:
        device_sizes(as_sizes(s))
    ensure_models()
    jobs = [(s, c) for s in sizes for c in conditions]
    workers = workers or min(len(jobs), os.cpu_count() or 2)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda j: run_one(j[0], j[1], analyses, debug_dir), jobs))


def settling_netlist(sz, cond, datadir):
    """Unity-gain buffer, 10 mV step. A netlist of its own: it needs a tighter solver tolerance
    (the band is 0.2 mV), and a 4th op-amp in build_netlist would slightly change slew."""
    vdd, vcm, h = cond["vdd"], cond["vdd"] / 2, SETTLE_STEP_V / 2
    return "\n".join([
        f"* settling, {cond['corner']} {cond['temp']}C {vdd}V",
        f'.include "{model_file(cond["corner"])}"',
        f".temp {cond['temp']:.6g}",
        ".options reltol=1e-5 vntol=1e-8 abstol=1e-14",
        _subckt(sz),
        f"vdd vdd 0 {vdd:.6g}",
        # 1 ns edges that start at 0.1 us (up) and SETTLE_EDGE_S later (down)
        f"vin in 0 pulse({vcm - h:.6g} {vcm + h:.6g} 0.1u 1n 1n {SETTLE_EDGE_S * 1e9 - 1:g}n 100u)",
        "x in out out vdd 0 opamp",
        f"cl out 0 {LOAD_PF}p",
        ".control",
        f"tran 0.5n {0.1 + 2 * SETTLE_EDGE_S * 1e6:g}u 0 0.5n",
        "option numdgt=10",
        f"wrdata {os.path.join(datadir, 'settle.txt')} v(out)",
        ".endc", ".end"]) + "\n"


def settle_one(sizes, cond):
    """Settling time (ns, the slower edge) of one design at one condition; NaN if not measured."""
    sz = as_sizes(sizes)
    with tempfile.TemporaryDirectory(prefix="opamp_") as tmp:
        _ngspice(settling_netlist(sz, cond, tmp), tmp)
        path = os.path.join(tmp, "settle.txt")
        d = np.loadtxt(path, ndmin=2) if os.path.exists(path) else np.zeros((0, 2))
    if len(d) < 4 or not np.isfinite(d).all():
        return np.nan
    return float(np.maximum(*settling_from_tran(d[:, 0], d[:, 1])))     # NaN if either edge is


def measure_settling(sizes, conditions):
    """Settling time (ns) of one design at every condition, in order. One short extra ngspice run
    per condition. For reports only: never part of simulate(), a sheet or a verdict."""
    ensure_models()
    with ThreadPoolExecutor(min(len(conditions), os.cpu_count() or 2)) as ex:
        return list(ex.map(lambda c: settle_one(sizes, c), conditions))


def simulate_legacy(X, workers=None):
    """Old interface used by the surrogate script: rows of [W_in, L, Itail, W6, Cc] at
    tt/27C/1.8V -> N x 4 array [gain_dB, log10_GBW_Hz, PM_deg, power_uW] (NaN on failure)."""
    res = simulate(list(np.atleast_2d(X)), analyses=("ac",), workers=workers)
    return np.array([[r["gain_dB"], np.log10(r["gbw_MHz"] * 1e6) if r["gbw_MHz"] > 0 else np.nan,
                      r["pm_deg"], r["power_uW"]] for r in res])


if __name__ == "__main__":
    t = time.time()
    r = simulate([3.27, 0.429, 17.3, 55.4, 0.633])[0]
    for k, v in r.items():
        if k != "op":
            print(f"{k:20s} {v}")
    print(f"{time.time() - t:.2f} s")
