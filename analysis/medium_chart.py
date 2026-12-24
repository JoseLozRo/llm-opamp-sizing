"""
Chart for the README: best power so far against simulations used, medium sheet, every seed of every method with a PASS.

    python3 -m analysis.medium_chart        analysis/medium_power.png (needs matplotlib)

It only reads summary.json files in results/phase5/ and results/phase5_bo/. It runs no simulation.
"""
import glob
import json
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "analysis", "medium_power.png")
METHODS = (("Agent (Claude + surrogate)", "phase5/agent"), ("Agent without the surrogate", "phase5/agent_nosurrogate"),
           ("Surrogate script (no LLM)", "phase5/script"), ("Bayesian optimization (SCBO)", "phase5_bo"))
CAP = 830                                    # simulations a run can use on medium
BLUE, GRAY, GRID, INK, INK2 = "#257de0", "#d0d0d0", "#ececec", "#191919", "#666666"


def runs(folder):
    """One (simulations, best power) staircase per run, from its first PASS to its last simulation."""
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "results", folder, "medium_seed*", "summary.json"))):
        with open(path) as f:
            s = json.load(f)
        x, y, best = [], [], float("inf")
        for p in s["passes"]:
            best = min(best, p["power_uW"])
            x.append(p["sims"])
            y.append(best)
        out.append((x + [s["sims"]], y + [best]))
    assert len(out) == 5
    return out


def main():
    data = [(name, runs(folder)) for name, folder in METHODS]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), sharex=True, sharey=True, dpi=160)
    for i, (ax, (name, own)) in enumerate(zip(axes.flat, data)):
        for other, lines in data:
            if other != name:
                for x, y in lines:
                    ax.step(x, y, where="post", color=GRAY, lw=1, zorder=1)
        for x, y in own:
            ax.step(x, y, where="post", color=BLUE, lw=1.8, zorder=3)
            ax.plot(x[-1], y[-1], "o", ms=8, color=BLUE, mec="white", mew=1.5, zorder=4, clip_on=False)
        ends, first = [y[-1] for _, y in own], [x[0] for x, _ in own]
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", color=INK, pad=20)
        ax.text(0, 1.025, f"first PASS after {min(first)}-{max(first)} simulations, final median {statistics.median(ends):.1f} uW",
                transform=ax.transAxes, fontsize=9, color=INK2)
        ax.set(xlim=(0, CAP), ylim=(60, 220), xticks=(0, 200, 400, 600, CAP))
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK2, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        if i % 2 == 0:
            ax.set_ylabel("Best worst-case power so far (uW)", color=INK2)
        if i > 1:
            ax.set_xlabel("Simulations used", color=INK2)
    fig.suptitle("Medium sheet: best power so far against simulations used", x=0.012, y=0.985, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.012, 0.93, "Blue: the 5 seeds of the method named above each panel. Gray: the other three methods. "
             "Dot: where the run ended. Lower is better.", fontsize=10, color=INK2)
    fig.text(0.012, 0.908, "Offline simulations aren't counted here: 16,210 for the agent with the surrogate and the script, "
             "none for the other two.", fontsize=10, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=2, w_pad=2.5)
    fig.savefig(DEST, facecolor="white")
    print(DEST)
    for name, own in data:
        print(name, statistics.median(y[-1] for _, y in own), [(x[0], x[-1], y[-1]) for x, y in own])


if __name__ == "__main__":
    main()
