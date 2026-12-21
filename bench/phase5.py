"""
Phase 5 benchmark: the run list, the lock, the run stamp, the free runner and the results table (PLAN_PHASE4.md 7.5).

    python3 -m bench.phase5 list               the 69 runs in protocol order, their status, the next commands
    python3 -m bench.phase5 run-free           every free run still to do, in protocol order; paid runs are skipped
    python3 -m bench.phase5 run-free --dry-run what run-free would start
    python3 -m bench.phase5 table              results/phase5/table.md and table.csv

Paid runs are only printed, for Jose to start in his own terminal; nothing here can start one. Every method takes
the lock results/phase5/.running while it runs, so two runs never overlap, whichever terminal starts them.
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

from agent import config as cfg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results/phase5")
SHEETS = ("easy", "medium", "impossible_gbw", "impossible_conflict")
SEEDS = (51, 52, 53, 54, 55)
HAND_SEED = 51                    # the recipe has no randomness: the seed only reaches the final test's surrogate
MODEL_FILE = os.path.join(ROOT, "surrogate/data_v2/model_v2.joblib")
OFFLINE = "14,860 + 1,350 sims"   # one-time cost of the surrogate's training data (PLAN_PHASE4.md, benchmark reporting)
LOCK_BUSY = 75                    # exit status of a method that found another run holding the lock

# The code commits the benchmark ran on: the freeze, then one entry per bug fix during the benchmark (7.5).
# A run on an earlier entry is marked "before the fix: <note of the next entry>". Empty until the freeze.
FROZEN_COMMITS = []               # [(commit, note)]

METHODS = {   # folder, label, paid, uses the surrogate
    "agent": ("agent", "agent", True, True),
    "nosurrogate": ("agent_nosurrogate", "agent without surrogate tool", True, False),
    "script": ("script", "surrogate script", False, True),
    "random": ("random12", "random search (12 knobs)", False, False),
    "hand": ("handgmid", "textbook gm/ID recipe", False, False),
}


# ----------------------------------------------------------------------------- the lock
class Busy(SystemExit):
    def __init__(self, text):
        print(text, file=sys.stderr)
        super().__init__(LOCK_BUSY)


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def holder(path=None):
    """The lock's content if a live process holds it, else None (a dead holder's lock is removed)."""
    path = path or os.path.join(OUT, ".running")
    try:
        with open(path) as f:
            info = json.load(f)
    except FileNotFoundError:
        return None
    except (ValueError, OSError):
        info = {"pid": -1}
    if info.get("pid", -1) > 0 and _alive(info["pid"]):
        return info
    try:
        os.remove(path)
    except FileNotFoundError:
        pass
    return None


class lock:
    """with lock("medium seed 51 random"): ... Refuses (exit 75) while another live run holds it."""

    def __init__(self, what, folder=None):
        self.what, self.path = what, os.path.join(folder or OUT, ".running")

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                h = holder(self.path)
                if h:
                    raise Busy(f"another run is going on: {h.get('what')} (pid {h['pid']}); start this one when it ends")
                continue
            with os.fdopen(fd, "w") as f:
                json.dump({"pid": os.getpid(), "what": self.what, "since": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            return self
        raise Busy("could not take the lock")

    def __exit__(self, *exc):
        try:
            with open(self.path) as f:
                mine = json.load(f).get("pid") == os.getpid()
        except (OSError, ValueError):
            mine = False
        if mine:
            os.remove(self.path)
        return False


# ----------------------------------------------------------------------------- the stamp
def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stamp(prompt_sha=None):
    """What a run ran on: written into every benchmark summary.json."""
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    out = {"commit": _git("rev-parse", "HEAD"), "clean_tree": dirty == "" if dirty is not None else None,
           "surrogate_sha256": sha256(MODEL_FILE),
           "caps": {"budget": cfg.BUDGETS, "default_budget": cfg.DEFAULT_BUDGET, "full_checks": cfg.FULL_CHECKS_CONTINUE,
                    "max_time_s": cfg.MAX_TIME_S, "usd": cfg.MAX_COST_CONTINUE_USD}}
    if prompt_sha:
        out["prompt_sha256"] = prompt_sha
    return out


# ----------------------------------------------------------------------------- the run list
def runs():
    """The 69 runs in protocol order: sheet by sheet; per sheet the hand recipe once, then seed by seed."""
    out = []
    for sheet in SHEETS:
        out.append(("hand", sheet, HAND_SEED))
        for seed in SEEDS:
            out += [("agent", sheet, seed)] + ([("nosurrogate", sheet, seed)] if sheet == "medium" else []) + \
                   [("script", sheet, seed), ("random", sheet, seed)]
    return out


def command(method, sheet, seed):
    py = "python3 -m "
    return {"agent": f"{py}agent.run --sheet {sheet} --seed {seed} --paid --continue --benchmark",
            "nosurrogate": f"{py}agent.run --sheet {sheet} --seed {seed} --paid --continue --no-surrogate --benchmark",
            "script": f"{py}agent.run --sheet {sheet} --seed {seed} --fake --continue --benchmark",
            "random": f"{py}bench.random12 --sheet {sheet} --seed {seed}",
            "hand": f"{py}bench.handgmid --sheet {sheet} --seed {seed}"}[method]


def _log(folder):
    """The log's events, skipping a half-written last line."""
    out = []
    try:
        with open(os.path.join(folder, "log.jsonl")) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    return out


def read_run(folder):
    """One run folder: its summary (None if the run never wrote one), simulations used by the method itself
    (before the closing report) and dollars."""
    try:
        with open(os.path.join(folder, "summary.json")) as f:
            summary = json.load(f)
    except (FileNotFoundError, ValueError):
        summary = None
    events = _log(folder)
    used = max((e["sims"] for e in events if e.get("event") == "tool"), default=0)
    usd = summary["usd"] if summary else max((e.get("spent_usd", 0.0) for e in events if e.get("event") == "reply"), default=0.0)
    sims = summary["sims"] if summary else used
    return {"folder": folder, "summary": summary, "sims": sims, "used": used, "usd": usd}


def folders(method, sheet, seed, base=None):
    d = os.path.join(base or OUT, METHODS[method][0])
    pre = f"{sheet}_seed{seed}_"
    return sorted(os.path.join(d, x) for x in os.listdir(d) if x.startswith(pre)) if os.path.isdir(d) else []


def status(method, sheet, seed, base=None):
    """('missing' | 'repeat allowed' | 'done' | 'more than one counted run', counted run or None, repeated folders).
    Only a run with 0 simulations and $0 may be repeated (7.5); every other run counts, crashes included."""
    rs = [read_run(f) for f in folders(method, sheet, seed, base)]
    void = [r for r in rs if r["sims"] == 0 and r["usd"] == 0]
    counted = [r for r in rs if r not in void]
    if len(counted) > 1:
        return "more than one counted run", counted[0], void
    if counted:
        return "done", counted[0], void
    return ("repeat allowed" if void else "missing"), None, void


# ----------------------------------------------------------------------------- list and run-free
def show_list(base=None, out=print):
    todo_paid, todo_free = [], []
    for m, sheet, seed in runs():
        st, r, void = status(m, sheet, seed, base)
        label, paid = METHODS[m][1], METHODS[m][2]
        extra = f", {len(void)} void folder(s) kept" if void else ""
        out(f"{sheet:20s} seed {seed}  {label:30s} {'paid' if paid else 'free'}  {st}{extra}")
        if st in ("missing", "repeat allowed"):
            (todo_paid if paid else todo_free).append(command(m, sheet, seed))
    out(f"\nfree runs to do: {len(todo_free)} (python3 -m bench.phase5 run-free)")
    out(f"paid runs to do: {len(todo_paid)}; the next, in your terminal with the key:")
    for c in todo_paid[:3]:
        out("  " + c)
    return todo_free, todo_paid


def run_free(dry_run=False, base=None, start=subprocess.run, wait=time.sleep, out=print, poll_s=60):
    """Every free run still to do, in protocol order, one at a time; paid runs are skipped (Jose, 2026-12-20).
    Waits while another run (a paid one in the other terminal) holds the lock. A run that ends with 0 simulations
    and $0 is tried once more; a run that crashes after simulating counts, as the protocol says."""
    done = []
    for m, sheet, seed in runs():
        if METHODS[m][2]:
            continue
        tries = 0
        while status(m, sheet, seed, base)[0] in ("missing", "repeat allowed") and tries < 2:
            cmd = command(m, sheet, seed)
            if dry_run:
                out(cmd)
                done.append(cmd)
                break
            while holder() is not None:
                out(f"waiting: {holder().get('what')} holds the lock")
                wait(poll_s)
            out(f"{time.strftime('%H:%M:%S')}  {cmd}")
            r = start(cmd.split(), cwd=ROOT)
            if r.returncode == LOCK_BUSY:
                continue                                         # someone started first: wait for the lock again
            tries += 1
            done.append(cmd)
    return done


# ----------------------------------------------------------------------------- the table
def _fmt(x, nd=1):
    return "" if x is None else f"{x:.{nd}f}"


def marks(sheet):
    return cfg.CHECKPOINTS.get(sheet, cfg.DEFAULT_CHECKPOINTS)


def row(method, sheet, seed, r):
    """One table row from one run (r from read_run), with the marks the protocol asks for."""
    s = r["summary"] or {}
    st = s.get("stamp") or {}
    best = s.get("best_power_after_sims") or {}
    at = {}
    for j, n in enumerate(marks(sheet), 1):                     # a mark past the last simulation: the final value
        v = best.get(str(n))
        at[f"best_{j}"] = "" if v is None else _fmt(v) + (" (final)" if n > r["used"] else "")
    fp = s.get("first_pass") or {}
    col = s.get("report_columns") if isinstance(s.get("report_columns"), dict) else {}
    top = (col.get("designs") or [{}])[0]
    tight = ", ".join(f"{k} {w['margin_pct']}%" for k, w in list((top.get("margins") or {}).items())[:2])
    note = []
    commits = [c for c, _ in FROZEN_COMMITS]
    if st.get("commit") in commits[:-1]:
        note.append("before the fix: " + FROZEN_COMMITS[commits.index(st["commit"]) + 1][1])
    elif st.get("commit") not in commits:
        note.append("not a frozen commit")
    if st and not st.get("clean_tree"):
        note.append("uncommitted changes")
    if not s:
        note.append("no summary (stopped before the end)")
    passes = s.get("verdict") == "PASS"
    return {"sheet": sheet, "method": METHODS[method][1], "seed": seed, "verdict": s.get("verdict", "ERROR"),
            "stopped_by": s.get("stopped_by", ""), "sims_used": r["used"], "sims_total": r["sims"],
            "sims_to_first_pass": fp.get("sims"), **at,
            "power_uW": (s.get("specs") or {}).get("power_uW", {}).get("worst") if passes else None,
            "tightest_margins": tight if passes else "",
            "gain_freq_MHz": (top.get("gain_freq_MHz") or {}).get("worst") if passes else None,
            "settling_ns": (top.get("settling_ns") or {}).get("worst") if passes else None,
            "full_checks": s.get("full_checks"), "minutes": round(s["wall_s"] / 60, 1) if s.get("wall_s") else None,
            "usd": round(r["usd"], 2), "offline": OFFLINE if METHODS[method][3] else
            ("final test used it" if s.get("final_test") else ""),
            "note": "; ".join(note), "folder": os.path.relpath(r["folder"], ROOT)}


def collect(base=None):
    rows = []
    for m, sheet, seed in runs():
        st, r, void = status(m, sheet, seed, base)
        if r:
            rows.append(row(m, sheet, seed, r))
            if void:                                             # the void folders stay, and are listed
                rows[-1]["note"] = "; ".join(filter(None, [rows[-1]["note"], "repeats " +
                                                           ", ".join(os.path.basename(v["folder"]) for v in void)]))
            if st != "done":
                rows[-1]["note"] = "; ".join(filter(None, [rows[-1]["note"], st]))
    return rows


def summarise(rows, sheet, method):
    """PASS count, median and range of the lowest worst-case power (no median with fewer than 3 PASSes)."""
    mine = [r for r in rows if r["sheet"] == sheet and r["method"] == method]
    p = sorted(r["power_uW"] for r in mine if r["verdict"] == "PASS" and r["power_uW"] is not None)
    n = 1 if method == METHODS["hand"][1] else len(SEEDS)
    return {"runs": len(mine), "of": n, "passes": len(p), "median": statistics.median(p) if len(p) >= 3 else None,
            "range": (p[0], p[-1]) if p else None}


def lower(a, b):
    """True if run a is better than run b: a PASS beats no PASS; between PASSes the lower power."""
    if a is None or a["verdict"] != "PASS" or a["power_uW"] is None:
        return False
    return b is None or b["verdict"] != "PASS" or b["power_uW"] is None or a["power_uW"] < b["power_uW"]


def compare(rows, sheet, other):
    """'agent lower in n of 5 seeds': paired by seed; the hand recipe's one run is compared with every seed."""
    pick = lambda m, seed: next((r for r in rows if r["sheet"] == sheet and r["method"] == m and
                                 (r["seed"] == seed or m == METHODS["hand"][1])), None)
    agent = METHODS["agent"][1]
    pairs = [(pick(agent, s), pick(other, s)) for s in SEEDS]
    pairs = [(a, b) for a, b in pairs if a and b]
    return sum(lower(a, b) for a, b in pairs), sum(lower(b, a) for a, b in pairs), len(pairs)


def table(base=None, dest=None):
    rows, dest = collect(base), dest or OUT
    os.makedirs(dest, exist_ok=True)
    cols = list(rows[0]) if rows else ["sheet"]          # best_1..best_4: the sheet's marks, named in table.md
    with open(os.path.join(dest, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    L = ["# Phase 5 benchmark results", "",
         "Generated by `python3 -m bench.phase5 table`. Every run is shown. Power is the lowest worst-case power of a "
         "PASS design, in uW. 5 seeds support no strong claim: only \"lower in n of 5 seeds in this benchmark\".", ""]
    for sheet in SHEETS:
        mine = [r for r in rows if r["sheet"] == sheet]
        L += [f"## {sheet}", ""]
        if not mine:
            L += ["No runs yet.", ""]
            continue
        show = ["method", "seed", "verdict", "stopped_by", "sims_used", "sims_to_first_pass",
                *(f"best_{j}" for j in range(1, len(marks(sheet)) + 1)), "power_uW", "tightest_margins",
                "gain_freq_MHz", "settling_ns", "full_checks", "minutes", "usd", "offline", "note"]
        head = [f"best after {marks(sheet)[int(k[5:]) - 1]}" if k.startswith("best_") else k for k in show]
        L += ["| " + " | ".join(head) + " |", "|" + "---|" * len(show)]
        for r in mine:
            L.append("| " + " | ".join("" if r[k] is None else str(r[k]) for k in show) + " |")
        L += ["", "| method | runs | PASS | median power | range |", "|---|---|---|---|---|"]
        for m in METHODS.values():
            if any(r["method"] == m[1] for r in mine):
                s = summarise(rows, sheet, m[1])
                L.append(f"| {m[1]} | {s['runs']} of {s['of']} | {s['passes']} of {s['of']} | "
                         f"{_fmt(s['median']) or 'none (fewer than 3 PASS)'} | "
                         f"{'' if not s['range'] else _fmt(s['range'][0]) + ' - ' + _fmt(s['range'][1])} |")
        L.append("")
        for m in METHODS.values():
            if m[1] != METHODS["agent"][1] and any(r["method"] == m[1] for r in mine):
                a, b, n = compare(rows, sheet, m[1])
                if n:
                    L.append(f"- agent against {m[1]}: agent lower in {a} of {n} seeds, {m[1]} lower in {b} of {n} "
                             "seeds in this benchmark.")
        L.append("")
    with open(os.path.join(dest, "table.md"), "w") as f:
        f.write("\n".join(L))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("what", choices=("list", "run-free", "table"))
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.what == "list":
        show_list()
    elif a.what == "run-free":
        run_free(dry_run=a.dry_run)
    else:
        rows = table()
        print(f"{len(rows)} runs -> {os.path.join(OUT, 'table.md')} and table.csv")


if __name__ == "__main__":
    sys.exit(main())
