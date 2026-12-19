"""
Choose the 5 hard conditions by the rule in PLAN_PHASE4.md 4.5. No simulation.

Choice: the v2 worst-case set (60 designs) and the 24 near-pass probe designs. Check, not used to
choose: the 5 probe finalists, whose family is held out of both the choice and the training.

Run:  python3 -m surrogate.hard_conditions
Out:  results/phase4/hard_conditions.{txt,json}
"""
import itertools
import json
import os

import numpy as np

from bench import probe_v2 as pv
from sim import ngspice_sim as ns
from spec.check_spec import cond_str
from surrogate import dataset_v2 as dv

GRID = ns.pvt_grid()
NAMES = [cond_str(c) for c in GRID]
OUT = os.path.join(pv.ROOT, "results/phase4/hard_conditions")
TIE = 0.001          # scores this close are decided by the overall mean
MAX_CHECK_GAP = 0.02


def rel_margins(value_of):
    """(45, 8) relative margins; value_of(condition number, spec key) -> value."""
    out = np.empty((len(GRID), len(pv.LIMITS)))
    for k, l in enumerate(pv.LIMITS):
        sign = 1 if l["op"].startswith(">") else -1
        out[:, k] = [sign * (value_of(c, l["key"]) - l["limit"]) / abs(l["limit"]) for c in range(len(GRID))]
    return out


def csv_designs(name):
    """{design_id: {condition number: (status, {spec: value})}} of a full-PVT set."""
    d, out = dv.load(name), {}
    for j in range(len(d["i"])):
        out.setdefault(int(d["design_id"][j]), {})[int(d["i"][j]) % len(GRID)] = (
            str(d["status"][j]), {k: float(d[k][j]) for k in pv.KEYS})
    return out


def probe_rows():
    """{design: {condition number: (status, {spec: value})}} from the probe's saved simulations."""
    out = {}
    with open(os.path.join(pv.ROOT, "results/phase4/probe/sims.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out.setdefault(json.dumps(r["sizes"], sort_keys=True), {})[NAMES.index(cond_str(r["cond"]))] = (
                    r["status"], {k: r[k] for k in pv.KEYS})
    return out


def load_groups():
    probe = probe_rows()
    key = lambda p: json.dumps(ns.as_sizes(p["sizes"]), sort_keys=True)
    near = csv_designs("nearpass")
    for di, p in enumerate(dv.nearpass_designs()):          # add the 5 conditions the probe ran
        near[di].update({c: v for c, v in probe[key(p)].items() if c not in near[di]})
    finalists = [probe[key(p)] for p in dv.probe_designs() if p["finalist"]]
    groups = {"worstcase": list(csv_designs("worstcase").values()), "nearpass": list(near.values()),
              "finalists": finalists}
    for name, ds in groups.items():
        assert all(len(d) == len(GRID) for d in ds), f"{name}: not every design has all 45 conditions"
    return groups


def split(designs):
    """Margins (designs, 45, 8) of designs valid everywhere, and (designs, 45) True = not ok for
    the others."""
    ok, bad = [], []
    for d in designs:
        st = np.array([d[c][0] != "ok" for c in range(len(GRID))])
        if st.any():
            bad.append(st)
        else:
            ok.append(rel_margins(lambda c, k: d[c][1][k]))
    return np.array(ok).reshape(-1, len(GRID), len(pv.LIMITS)), np.array(bad, bool).reshape(-1, len(GRID))


def gaps(margins):
    """How far each condition is above the design's worst of 45, clipped at 1."""
    return np.clip(margins - margins.min(1, keepdims=True), 0, 1).astype(np.float32)


def spec_means(gap, conds):
    """Mean gap per spec when only these conditions are simulated."""
    return gap[:, list(conds), :].min(1).mean(0)


def choose(gap_groups, bad, n=5, chunk=4000):
    """Best set of n conditions. gap_groups: list of (designs, conditions, specs) arrays."""
    nc = gap_groups[0].shape[1]
    sets = np.array(list(itertools.combinations(range(nc), n)))
    flags = np.ones(len(sets), bool)
    for b in bad:
        flags &= b[sets].any(1)
    sets = sets[flags]
    if not len(sets):
        raise RuntimeError("no set flags every design with a bad_op or fail")
    means = []
    for g in gap_groups:
        out = np.empty((len(sets), g.shape[2]), np.float32)
        for s in range(0, len(sets), chunk):
            c = sets[s:s + chunk]
            low = g[:, c[:, 0], :].copy()
            for j in range(1, n):
                np.minimum(low, g[:, c[:, j], :], out=low)
            out[s:s + chunk] = low.mean(0)
        means.append(out)
    allm = np.concatenate(means, 1)                         # 8 specs x groups
    score, mean = allm.max(1), allm.mean(1)
    close = np.where(score <= score.min() + TIE)[0]
    order = close[np.argsort(mean[close], kind="stable")]
    return sets[order], score[order], mean[order], int(flags.sum())


def main():
    groups = load_groups()
    data = {k: split(v) for k, v in groups.items()}
    G = {k: gaps(m) for k, (m, _) in data.items()}
    bad = np.concatenate([data[k][1] for k in ("worstcase", "nearpass")])
    sets, score, mean, allowed = choose([G["worstcase"], G["nearpass"]], bad)
    best = [int(c) for c in sets[0]]
    L = ["Hard conditions for the v2 knobs, chosen by the rule in PLAN_PHASE4.md 4.5",
         f"choice: {len(G['worstcase'])} worst-case and {len(G['nearpass'])} near-pass designs valid at all 45 "
         f"conditions; {len(bad)} with a bad_op or fail somewhere; {allowed} sets allowed",
         f"{len(sets)} set(s) within {TIE} of the lowest score, decided by the overall mean", "",
         "CHOSEN: " + ", ".join(NAMES[c] for c in best),
         f"score (largest of the 16 means) {score[0]:.4f}, overall mean {mean[0]:.4f}", "",
         "Mean gap to the true 45-condition worst case, in % of the limit",
         f"  {'':16s}" + "".join(f"{h:>13s}" for h in ("worst-case", "near-pass", "finalists", "fin., old set"))]
    old = pv.HARD_IDX
    cols = [spec_means(G["worstcase"], best), spec_means(G["nearpass"], best), spec_means(G["finalists"], best),
            spec_means(G["finalists"], old)]
    for k, key in enumerate(pv.KEYS):
        L.append(f"  {key:16s}" + "".join(f"{100 * c[k]:13.2f}" for c in cols))
    ok = cols[2].max() <= MAX_CHECK_GAP
    L += ["", f"CHECK on the 5 finalists (held-out family, not used to choose): largest mean gap "
          f"{100 * cols[2].max():.2f}% ({pv.KEYS[int(cols[2].argmax())]}), limit {100 * MAX_CHECK_GAP:.0f}%: "
          + ("OK" if ok else "OVER THE LIMIT, stop"), "",
          f"The probe's old set on the choice data: score "
          f"{max(spec_means(G['worstcase'], old).max(), spec_means(G['nearpass'], old).max()):.4f}", "",
          "Where the worst case falls (designs per condition, top 3)"]
    for k, key in enumerate(pv.KEYS):
        for name in ("worstcase", "nearpass", "finalists"):
            n = np.bincount(data[name][0][:, :, k].argmin(1), minlength=len(GRID))
            L.append(f"  {key:14s} {name:10s} " + ", ".join(
                f"{NAMES[c]}{'*' if c in best else ''} {n[c]}" for c in np.argsort(-n, kind="stable")[:3] if n[c]))
    L.append("  * = in the chosen set")
    text = "\n".join(L)
    with open(OUT + ".txt", "w") as f:
        f.write(text + "\n")
    with open(OUT + ".json", "w") as f:
        json.dump({"chosen": best, "names": [NAMES[c] for c in best], "score": float(score[0]),
                   "overall_mean": float(mean[0]), "check_ok": bool(ok),
                   "mean_gap": {h: dict(zip(pv.KEYS, map(float, c))) for h, c in
                                zip(("worstcase", "nearpass", "finalists", "finalists_old_set"), cols)},
                   "alternatives": [[NAMES[c] for c in s] for s in sets[1:6]]}, f, indent=1)
    print(text)


if __name__ == "__main__":
    main()
