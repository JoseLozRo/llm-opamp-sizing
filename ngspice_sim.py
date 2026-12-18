"""
Real simulator for the surrogate loop: two-stage Miller op-amp in SKY130, run with ngspice.

Set MODEL_LINE to point at YOUR sky130 library, e.g. from open_pdks:
    MODEL_LINE = '.lib "/path/to/sky130A/libs.tech/ngspice/sky130.lib.spice" tt'

Design variables (x columns): W_in (um), L (um), Itail (uA), W6 (um), Cc (pF)
Outputs: gain_dB, log10_GBW, PM_deg, power_uW   (NaN if the run failed)

Topology: NMOS input pair M1/M2, PMOS mirror load M3/M4, NMOS tail M5 (mirrored from an
ideal reference current), PMOS common-source 2nd stage M6, NMOS sink M7 (4x tail current),
Miller cap Cc from out1 to out, 2 pF load, VDD = 1.8 V, VCM = 0.9 V.
Open-loop AC with a DC-only feedback path (1 TH inductor) so the bias settles by itself.
"""
import os, re, subprocess, tempfile
import numpy as np
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_LINE = os.environ.get(
    "SKY130_MODEL_LINE",
    '.include "' + os.path.join(_HERE, "pdk/fd_pr/models/mini_tt.spice") + '"')

NF, PF = "sky130_fd_pr__nfet_01v8", "sky130_fd_pr__pfet_01v8"

TEMPLATE = """* two-stage miller opamp
{model}
.param win={win} lch={l} itail={it}u w6={w6} cc={cc}p
vdd vdd 0 1.8
vcm cm 0 0.9
vin inp cm dc 0 ac 1
* DC feedback out->inn, AC-open (huge L, huge C to ground)
lfb out inn 1T
cfb inn 0 1T
iref vdd nb {{itail}}
xmb  nb nb 0 0 {nf} w=4 l={{lch}}
xm5  tail nb 0 0 {nf} w=4 l={{lch}}
xm1  d1 inn tail 0 {nf} w={{win}} l={{lch}}
xm2  out1 inp tail 0 {nf} w={{win}} l={{lch}}
xm3  d1 d1 vdd vdd {pf} w=4 l={{lch}}
xm4  out1 d1 vdd vdd {pf} w=4 l={{lch}}
xm6  out out1 vdd vdd {pf} w={{w6}} l={{lch}}
xm7  out nb 0 0 {nf} w=16 l={{lch}}
ccomp out1 out {{cc}}
cl out 0 2p
.control
op
let pwr = 1.8*abs(i(vdd))*1e6
print pwr
ac dec 30 1 10G
let mag = vdb(out)
let ph = 180/pi*cph(v(out))
meas ac gain find mag at=1
meas ac ugf when mag=0
meas ac phu find ph when mag=0
.endc
.end
"""


def _run(x):
    win, l, it, w6, cc = x
    net = TEMPLATE.format(model=MODEL_LINE, win=f"{win:.4g}", l=f"{l:.4g}", it=f"{it:.4g}",
                          w6=f"{w6:.4g}", cc=f"{cc:.4g}", nf=NF, pf=PF)
    with tempfile.NamedTemporaryFile("w", suffix=".sp", delete=False) as f:
        f.write(net); path = f.name
    try:
        out = subprocess.run(["ngspice", "-b", path], capture_output=True, text=True, timeout=60).stdout
    except subprocess.TimeoutExpired:
        out = ""
    finally:
        os.unlink(path)

    def grab(key):
        m = re.search(rf"^{key}\s*=\s*([-+0-9.eE]+)", out, re.M)
        return float(m.group(1)) if m else np.nan

    gain, ugf, phu, pwr = grab("gain"), grab("ugf"), grab("phu"), grab("pwr")
    pm = 180 + phu if not np.isnan(phu) else np.nan
    # wrap PM into (-180, 180]
    if not np.isnan(pm):
        pm = (pm + 180) % 360 - 180
    return [gain, np.log10(ugf) if ugf > 0 else np.nan, pm, pwr]


def simulate(X, workers=2):
    X = np.atleast_2d(X)
    with ThreadPoolExecutor(workers) as ex:
        return np.array(list(ex.map(_run, X)))


if __name__ == "__main__":
    import time
    t = time.time()
    print(simulate([[5, 0.5, 20, 20, 1.0], [10, 1.0, 10, 40, 0.5]]))
    print(f"{time.time() - t:.2f} s for 2 runs")
