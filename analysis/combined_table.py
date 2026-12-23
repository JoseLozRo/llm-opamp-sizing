"""
One table of all 89 runs: the 69 Phase 5 runs and the 20 BO runs (PLAN_BO.md), in the format of bench.phase5 table.

    python3 -m analysis.combined_table        analysis/combined_table.md and combined_table.csv

It only reads results/phase5/ and results/phase5_bo/. Rows, checkpoints, ranking and medians come from bench/phase5.py.
"""
import csv
import json
import os
import statistics
from unittest import mock

from bench import phase5 as p5
from bo import config as bc

DEST = os.path.join(p5.ROOT, "analysis")
RESULTS = os.path.join(p5.ROOT, "results")
BO = bc.METHOD
HAND = p5.METHODS["hand"][1]
LABELS = [m[1] for m in p5.METHODS.values()] + [BO]
N = len(p5.SEEDS)


def bo_rows():
    """One row per BO run, made by the benchmark's own row(). Every seed must have exactly one counted run."""
    with open(bc.FROZEN_FILE) as f:
        frozen = json.load(f)[-1]
    rows = []
    with mock.patch.dict(p5.METHODS, {"bo": (os.path.basename(bc.OUT), BO, False, False)}):
        for sheet in p5.SHEETS:
            for seed in bc.SEEDS:
                st, r, void = p5.status("bo", sheet, seed, RESULTS)
                if st != "done" or void:
                    raise SystemExit(f"BO, {sheet} seed {seed}: {st}, {len(void)} void folder(s)")
                rows.append(p5.row("bo", sheet, seed, r))
                s = r["summary"]
                if (s["stamp"]["bo_sha256"], s["stamp"]["untracked_bo"], s["bo"]["refit"]) != (frozen["bo_sha256"], [], frozen["refit"]):
                    raise SystemExit(f"BO, {sheet} seed {seed}: not the frozen BO code or refit level")
    return rows


def at_mark(r, j):
    """Best PASS power of a run by checkpoint j, None without one. After a run's end: its final value."""
    v = r[f"best_{j}"]
    return float(v.split()[0]) if v else None


def final(r):
    return r["power_uW"] if r["verdict"] == "PASS" else None


def score(pairs):
    """(BO lower, other lower, neither). A PASS beats no PASS; the lower power wins; equal or both without: neither."""
    top = lambda v: float("inf") if v is None else v
    a, b = sum(top(x) < top(y) for x, y in pairs), sum(top(y) < top(x) for x, y in pairs)
    return a, b, len(pairs) - a - b


def line(cells):
    return "| " + " | ".join("" if c is None else str(c) for c in cells) + " |"


def runs_table(mine, sheet):
    """The same columns as bench.phase5 table."""
    marks = p5.marks(sheet)
    show = ["method", "seed", "verdict", "sims_used", "sims_to_first_pass", *(f"best_{j}" for j in range(1, len(marks) + 1)),
            "power_uW", "tightest_margins", "gain_freq_MHz", "settling_ns", "full_checks", "minutes", "usd", "offline", "note"]
    head = [f"best after {marks[int(k[5:]) - 1]}" if k.startswith("best_") else
            ("verdict (stop reason)" if k == "verdict" else k) for k in show]
    L = [line(head), "|" + "---|" * len(show)]
    L += [line(f"{r['verdict']} ({r['stopped_by']})" if k == "verdict" else r[k] for k in show) for r in mine]
    L += ["", "| method | runs | PASS | CANNOT MEET | NOT FOUND | ERROR | median power | range |", "|---|---|---|---|---|---|---|---|"]
    for m in LABELS:
        if any(r["method"] == m for r in mine):
            s = p5.summarise(mine, sheet, m)
            v, lo_hi = s["verdicts"], s["range"]
            L.append(line([m, f"{s['runs']} of {s['of']}", f"{s['passes']} of {s['of']}", v.get("CANNOT MEET", 0), v.get("NOT FOUND", 0),
                           v.get("ERROR", 0), p5._fmt(s["median"]) or "none (fewer than 3 PASS)",
                           f"{p5._fmt(lo_hi[0])} - {p5._fmt(lo_hi[1])}" if lo_hi else ""]))
    return L + [""]


def bo_against(mine, sheet):
    """BO against each method, seed by seed at every checkpoint; then the count per method and checkpoint."""
    marks, others = p5.marks(sheet), [m for m in LABELS if m != BO and any(r["method"] == m for r in mine)]
    get = {(r["method"], r["seed"]): r for r in mine}
    pick = lambda m, seed: get[m, p5.HAND_SEED if m == HAND else seed]
    stages = [(f"after {n} simulations", lambda r, j=j: at_mark(r, j), 1) for j, n in enumerate(marks, 1)]
    stages.append(("final result", final, 2))
    L, counts = [f"### BO against each method, seed by seed: {sheet}", "",
                 "Lowest worst-case PASS power so far, uW. \"-\" = no PASS yet. **Bold** = lowest in the row.", ""], {}
    for name, value, nd in stages:
        L += [f"**{name[0].upper() + name[1:]}**", "", line(["seed", BO, *others]), "|" + "---|" * (len(others) + 2)]
        for seed in p5.SEEDS:
            v = [value(pick(m, seed)) for m in [BO, *others]]
            low = min((x for x in v if x is not None), default=None)
            L.append(line([seed, *("-" if x is None else f"**{x:.{nd}f}**" if x == low else f"{x:.{nd}f}" for x in v)]))
        med = []
        for m in [BO, *others]:
            p = [x for x in (value(pick(m, s)) for s in p5.SEEDS) if x is not None]
            med.append(f"{statistics.median(p):.{nd}f}" if m != HAND and len(p) >= 3 else "")
            if m != BO:
                counts[m, name] = score([(value(pick(BO, s)), value(pick(m, s))) for s in p5.SEEDS])
        L += [line(["median", *med]), ""]
    L += [f"**Seeds where BO is lower / the other method is lower / neither, out of {N}**", "",
          line(["BO against", *(s[0] for s in stages)]), "|" + "---|" * (len(stages) + 1)]
    L += [line([m, *(" / ".join(map(str, counts[m, s[0]])) for s in stages)]) for m in others]
    return L + [""], counts


def verdict_text(counts, sheet):
    """Where BO wins and where it loses, from the counts."""
    L = []
    for word, pos in (("wins", 0), ("loses", 1), ("ties", None)):
        hits = []
        for (m, stage), c in counts.items():
            if (c[0] == c[1]) if pos is None else (c[pos] > c[1 - pos]):
                hits.append((m, stage, c))
        for m in dict.fromkeys(h[0] for h in hits):
            L.append(f"- **BO {word}** against {m}: " + "; ".join(
                f"{s}, BO lower in {c[0]} and the other in {c[1]} of {N} seeds" for x, s, c in hits if x == m) + ".")
    return [f"**{sheet}**", "", *L, ""]


def impossible(mine, sheet):
    L = [f"### BO against each method: {sheet}", "",
         "No method has a PASS, so there is no power to compare. CANNOT MEET is the strongest answer here.", "",
         "| method | CANNOT MEET | simulations used by the search | with the closing report and final test | minutes |", "|---|---|---|---|---|"]
    span = lambda v: f"{min(v)}" if min(v) == max(v) else f"{min(v)} - {max(v)}"
    for m in LABELS:
        x = [r for r in mine if r["method"] == m]
        if x:
            L.append(line([m, f"{sum(r['verdict'] == 'CANNOT MEET' for r in x)} of {len(x)}", *(span([r[k] for r in x]) for k in ("sims_used", "sims_total", "minutes"))]))
    return L + [""]


def build(rows):
    L = ["# Phase 5 benchmark results with the BO baseline: all 89 runs", "",
         "Generated by `python3 -m analysis.combined_table` from the 69 runs in `results/phase5/` and the 20 BO runs in "
         "`results/phase5_bo/`. Every run is shown. Power is the lowest worst-case power of a PASS design, in uW. 5 seeds "
         "support no strong claim: only \"lower in n of 5 seeds in this benchmark\".", "",
         "- \"(final)\" = the run had ended before that checkpoint; its final value is shown. The agents stop by choice, so "
         "at later checkpoints they are compared after fewer simulations than BO.",
         "- BO was added after the Phase 5 freeze. Its settings were locked on Dec 22, when some Phase 5 results had already "
         "been seen (PLAN_BO.md section 13). Its last bug fix, its freeze and its final runs came after all 69 had been seen. "
         "No BO setting was chosen because of a result.",
         "- The surrogate script is scripted (no LLM), with real ngspice simulations. Its run folders carry an old internal "
         "name: see `results/README.md`.",
         "- For the same seed, BO starts with random search's first designs (24; 12 on easy).",
         "- " + p5.SHARED, "",
         "## Offline simulations", "",
         f"| method | offline simulations used while searching |", "|---|---|"]
    for f, label, paid, uses in p5.METHODS.values():
        L.append(line([label, f"**yes: {p5.OFFLINE}** (the surrogate's training data, a one-time cost)" if uses else "none"]))
    L += [line([BO, "none"]), "",
          "The program's final test for CANNOT MEET uses the surrogate for every method, including those that don't use it while "
          "they search (\"final test used it\" in the tables). The shared offline knowledge above applies to every method, BO included.", ""]
    body, said = [], []
    for sheet in p5.SHEETS:
        mine = [r for r in rows if r["sheet"] == sheet]
        body += [f"## {sheet}", "", *runs_table(mine, sheet)]
        if any(r["verdict"] == "PASS" for r in mine):
            text, counts = bo_against(mine, sheet)
            body += text
            said += verdict_text(counts, sheet)
        else:
            body += impossible(mine, sheet)
    L += ["## Where BO wins and where it loses", "",
          "A method wins a checkpoint here if its power is lower in more seeds than the other's. The textbook recipe has one run "
          "per sheet, compared with every seed.", "", *said,
          "**impossible_gbw and impossible_conflict**", ""]
    for sheet in p5.SHEETS[2:]:
        x = {m: [r for r in rows if r["sheet"] == sheet and r["method"] == m] for m in LABELS}
        L.append(f"- {sheet}, CANNOT MEET (search simulations per run): " + "; ".join(
            f"{m} {sum(r['verdict'] == 'CANNOT MEET' for r in v)} of {len(v)} ({min(r['sims_used'] for r in v)}-{max(r['sims_used'] for r in v)})"
            for m, v in x.items() if v) + ".")
    return "\n".join(L + [""] + body).rstrip() + "\n"


def main():
    old, new = p5.collect(), bo_rows()
    if (len(old), len(new)) != (69, 20):
        raise SystemExit(f"expected 69 + 20 runs, found {len(old)} + {len(new)}")
    rows = [r for sheet in p5.SHEETS for r in old + new if r["sheet"] == sheet]
    with open(os.path.join(DEST, "combined_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(DEST, "combined_table.md"), "w") as f:
        f.write(build(rows))
    print(f"{len(rows)} runs -> analysis/combined_table.md and combined_table.csv")


if __name__ == "__main__":
    main()
