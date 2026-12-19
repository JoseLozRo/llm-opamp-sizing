"""
Independent check of the screening margins on a fresh worst-case set (PLAN_PHASE4.md 4.6).

30 new designs x 45 conditions (seed 34). Error = predicted - simulated worst case over all 45, so
above 0 means the prediction is too good. Reported as it is: nothing is changed because of it.

Run:  python3 -m surrogate.dataset_v2 margincheck     (1,350 simulations, once)
      python3 -m surrogate.margin_check
Out:  results/phase4/margin_check.{txt,json}
"""
import json
import os

import numpy as np

from spec.check_spec import load_spec
from spec.screening import EXTRA_MARGIN, PREDICTED_WORST_MARGIN
from surrogate import dataset_v2 as dv
from surrogate import surrogate_v2 as s2

OUT = os.path.join(os.path.dirname(dv.HERE), "results/phase4/margin_check")
MARGIN = {**PREDICTED_WORST_MARGIN, **EXTRA_MARGIN}


def errors(d, pred, key):
    """Predicted minus simulated worst case for each design valid at all conditions ('>' specs)."""
    ids = d["design_id"].astype(int)
    good = [i for i in np.unique(ids) if (d["status"][ids == i] == "ok").all()]
    return good, np.array([pred[key][0][ids == i].min() - d[key][ids == i].min() for i in good])


def main():
    d = dv.load("margincheck")
    assert len(d["i"]) == len(dv.make_jobs("margincheck")), "the set is not complete"
    pred = s2.SurrogateV2.load().predict(s2.encode(d))
    ids = d["design_id"].astype(int)
    part = {i: d["part"][ids == i][0] for i in np.unique(ids)}
    L = ["Independent check of the screening margins, reported as it is",
         f"{len(part)} fresh designs x 45 conditions, seed 34; rows: " + ", ".join(
             f"{int((d['status'] == s).sum())} {s}" for s in ("ok", "bad_op", "fail")),
         "Error = predicted - simulated worst case over 45 conditions; above 0 = predicted too good.", "",
         f"{'':9s}{'margin':>8s}{'mean':>9s}{'90th pct':>10s}{'max':>9s}{'mean after':>12s}{'90th after':>12s}{'still too good':>17s}"]
    js = {"designs": len(part)}
    for k, m in MARGIN.items():
        assert next(l for l in load_spec("medium")["limits"] if l["key"] == k)["op"].startswith(">")
        good, e = errors(d, pred, k)
        p90 = float(np.percentile(e, 90))
        js[k] = {"margin": m, "n": len(e), "mean": float(e.mean()), "p90": p90, "max": float(e.max()),
                 "sd": float(e.std(ddof=1)), "still_too_good": int((e > m).sum()),
                 "mean_filtered": float(e[[part[i] == "filtered" for i in good]].mean()),
                 "mean_unfiltered": float(e[[part[i] == "unfiltered" for i in good]].mean()),
                 "errors": [float(x) for x in e]}
        L.append(f"{k:9s}{m:8g}{e.mean():+9.2f}{p90:+10.2f}{e.max():+9.2f}{e.mean() - m:+12.2f}{p90 - m:+12.2f}"
                 f"{int((e > m).sum()):11d} of {len(e)}")
    L += ["", "Mean error by part (before the margin): " + ", ".join(
        f"{k} {js[k]['mean_filtered']:+.2f} filtered, {js[k]['mean_unfiltered']:+.2f} unfiltered" for k in MARGIN)]
    text = "\n".join(L)
    with open(OUT + ".txt", "w") as f:
        f.write(text + "\n")
    with open(OUT + ".json", "w") as f:
        json.dump(js, f, indent=1)
    print(text)


if __name__ == "__main__":
    main()
