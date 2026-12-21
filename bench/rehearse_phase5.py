"""
Free rehearsal of the Phase 5 runner (PLAN_PHASE4.md 7.11): script, random and hand on the 4 sheets with seed 71,
which the benchmark doesn't use. It checks that everything works, not settings.

    mkdir -p results/phase5_rehearsal
    nohup python3 -u -m bench.rehearse_phase5 > results/phase5_rehearsal/rehearse.log 2>&1 &

The parent process runs the real bench.phase5.run_free with the output folder and the seeds replaced. Every run is its
own process ("--one ..."), so its memory, the surrogate's included, is returned to the system before the next one
starts. The child replaces the same values, then calls the method's own main() with the runner's own arguments,
--benchmark included. Nothing is written to results/phase5/. Paid runs are refused.
"""
import os
import resource
import subprocess
import sys
import time

from bench import phase5

REAL_OUT = phase5.OUT
OUT = os.path.join(phase5.ROOT, "results/phase5_rehearsal")
SEED = 71


def use_rehearsal_values():
    """Replace the output folders and the seeds, in this process only."""
    from bench import handgmid, random12
    phase5.OUT, phase5.SEEDS, phase5.HAND_SEED = OUT, (SEED,), SEED
    random12.OUT = os.path.join(OUT, phase5.METHODS["random"][0])
    handgmid.OUT = os.path.join(OUT, phase5.METHODS["hand"][0])


def one(module, argv):
    """In the child process: one run, through the method's own main()."""
    if "--paid" in argv:
        raise SystemExit("a rehearsal is free: --paid refused")
    use_rehearsal_values()
    from agent import run
    from bench import handgmid, random12
    start = time.time()
    {"agent.run": run, "bench.random12": random12, "bench.handgmid": handgmid}[module].main(argv)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f"process {os.getpid()} ends: {(time.time() - start) / 60:.1f} min, peak memory {peak:.2f} GB\n", flush=True)


def start_child(cmd, cwd):
    """cmd is run_free's own command, ["python3", "-m", module, ...]: the same module and arguments, in a new process."""
    return subprocess.run([sys.executable, "-u", "-W", "ignore", "-m", "bench.rehearse_phase5", "--one", *cmd[2:]], cwd=cwd)


def files(folder):
    """Every file under a folder with its size and time, to show that nothing was written there."""
    return sorted((os.path.join(d, f), os.stat(os.path.join(d, f)).st_size, os.stat(os.path.join(d, f)).st_mtime_ns)
                  for d, _, names in os.walk(folder) for f in names)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--one"]:
        return one(argv[1], argv[2:])
    if argv:
        raise SystemExit("usage: python3 -m bench.rehearse_phase5")
    before, start = files(REAL_OUT), time.time()
    use_rehearsal_values()
    os.makedirs(OUT, exist_ok=True)
    phase5.run_free(start=start_child)
    print(f"all runs ended after {(time.time() - start) / 60:.0f} min\n")
    free = [r for r in phase5.runs() if not phase5.METHODS[r[0]][2]]
    for m, sheet, seed in free:
        state, r, _ = phase5.status(m, sheet, seed)
        s = (r or {}).get("summary") or {}
        print(f"{sheet:20s} {m:7s} {state:15s} {s.get('verdict')} ({s.get('stopped_by')}), {(r or {}).get('used')} sims, "
              f"stamp: {'yes' if s.get('stamp') else 'NO'}")
    print(f"table: {len(phase5.table())} rows in {OUT}")
    print("lock released:", not os.path.exists(os.path.join(OUT, ".running")))
    print("results/phase5/ untouched:", files(REAL_OUT) == before, flush=True)
    for args in (["list"], ["run-free", "--dry-run"]):           # the real runner, in its own process, nothing replaced
        print("\n$ python3 -m bench.phase5", *args, flush=True)
        subprocess.run([sys.executable, "-m", "bench.phase5", *args], cwd=phase5.ROOT)


if __name__ == "__main__":
    sys.exit(main())
