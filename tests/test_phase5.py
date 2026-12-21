"""Tests for bench/phase5.py: run list, lock, stamp, run-free and the results table (no ngspice, no paid calls)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from agent import run as agent_run
from bench import phase5 as p5


def fake_run(base, method, sheet, seed, name="20261221_000000", sims=100, used=None, usd=0.0, summary=True, **s):
    """A run folder as a method leaves it."""
    folder = os.path.join(base, p5.METHODS[method][0], f"{sheet}_seed{seed}_{name}")
    os.makedirs(folder)
    used = sims if used is None else used
    with open(os.path.join(folder, "log.jsonl"), "w") as f:
        f.write(json.dumps({"event": "start"}) + "\n")
        if used:
            f.write(json.dumps({"event": "tool", "sims": used}) + "\n")
        if usd:
            f.write(json.dumps({"event": "reply", "spent_usd": usd}) + "\n")
    if summary:
        out = {"verdict": "NOT FOUND", "stopped_by": "simulation cap", "sims": sims, "usd": usd, "full_checks": 0,
               "wall_s": 600.0, "first_pass": None, "best_power_after_sims": {}, "final_test": None,
               "stamp": {"commit": "c1", "clean_tree": True}, "report_columns": {"designs": []}, **s}
        with open(os.path.join(folder, "summary.json"), "w") as f:
            json.dump(out, f)
    return folder


def passing(power, first=60, best=None, **k):
    return dict(verdict="PASS", specs={"power_uW": {"worst": power}}, first_pass={"sims": first},
                best_power_after_sims=best or {"200": power, "400": power, "600": power, "830": power},
                report_columns={"designs": [{"margins": {"swing_V": {"margin_pct": 2.2}, "gbw_MHz": {"margin_pct": 3.3},
                                                         "gain_dB": {"margin_pct": 9.0}},
                                             "gain_freq_MHz": {"worst": 24.5}, "settling_ns": {"worst": 35.3}}]}, **k)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = self.tmp.name
        self.patch = mock.patch.object(p5, "OUT", self.base)
        self.patch.start()
        self.frozen = mock.patch.object(p5, "FROZEN_COMMITS", [("c1", "freeze")])
        self.frozen.start()

    def tearDown(self):
        self.frozen.stop()
        self.patch.stop()
        self.tmp.cleanup()


class TestRunList(Base):
    def test_69_runs_in_protocol_order(self):
        r = p5.runs()
        self.assertEqual(len(r), 69)
        count = lambda m: sum(x[0] == m for x in r)
        self.assertEqual([count(m) for m in ("agent", "nosurrogate", "script", "random", "hand")], [20, 5, 20, 20, 4])
        self.assertEqual(sum(p5.METHODS[m][2] for m, _, _ in r), 25)                 # paid
        self.assertEqual([x[1] for x in r], sorted((x[1] for x in r), key=p5.SHEETS.index))  # sheet by sheet
        self.assertEqual(r[:5], [("hand", "easy", 51), ("agent", "easy", 51), ("script", "easy", 51),
                                 ("random", "easy", 51), ("agent", "easy", 52)])
        self.assertTrue(all(s == "medium" for m, s, _ in r if m == "nosurrogate"))

    def test_commands(self):
        self.assertEqual(p5.command("agent", "medium", 51), "python3 -m agent.run --sheet medium --seed 51 --paid --continue --benchmark")
        self.assertIn("--no-surrogate", p5.command("nosurrogate", "medium", 52))
        self.assertIn("--fake", p5.command("script", "easy", 53))
        self.assertNotIn("--paid", " ".join(p5.command(m, "easy", 51) for m in ("script", "random", "hand")))

    def test_status_and_the_repeat_rule(self):
        self.assertEqual(p5.status("random", "easy", 51)[0], "missing")
        fake_run(self.base, "random", "easy", 51, name="a", sims=0, summary=False)      # crashed before simulating
        self.assertEqual(p5.status("random", "easy", 51)[0], "repeat allowed")
        fake_run(self.base, "random", "easy", 51, name="b", sims=5, summary=False)      # crashed after simulating: counts
        st, r, void = p5.status("random", "easy", 51)
        self.assertEqual((st, r["used"], len(void)), ("done", 5, 1))
        fake_run(self.base, "agent", "easy", 51, name="a", sims=0, usd=0.01, summary=False)  # paid, $0.01: counts
        self.assertEqual(p5.status("agent", "easy", 51)[0], "done")
        fake_run(self.base, "agent", "easy", 51, name="b")
        self.assertEqual(p5.status("agent", "easy", 51)[0], "more than one counted run")

    def test_list_prints_paid_commands_only(self):
        lines = []
        free, paid = p5.show_list(out=lines.append)
        self.assertEqual((len(free), len(paid)), (44, 25))
        self.assertTrue(all("--paid" in c for c in paid))
        self.assertIn(p5.command("agent", "easy", 51), "\n".join(lines))


class TestLock(Base):
    def test_a_second_run_is_refused_and_the_lock_released(self):
        with p5.lock("first"):
            self.assertEqual(p5.holder()["what"], "first")
            with self.assertRaises(SystemExit) as e, mock.patch("sys.stderr"):
                with p5.lock("second"):
                    pass
            self.assertEqual(e.exception.code, p5.LOCK_BUSY)
        self.assertIsNone(p5.holder())

    def test_a_dead_holders_lock_is_cleared(self):
        dead = subprocess.Popen([sys.executable, "-c", "pass"])
        dead.wait()
        with open(os.path.join(self.base, ".running"), "w") as f:
            json.dump({"pid": dead.pid, "what": "crashed run"}, f)
        with p5.lock("new"):
            self.assertEqual(p5.holder()["what"], "new")

    def test_the_lock_is_released_after_a_crash(self):
        with self.assertRaises(ZeroDivisionError):
            with p5.lock("crash"):
                1 / 0
        self.assertFalse(os.path.exists(os.path.join(self.base, ".running")))


class TestRunFree(Base):
    def test_every_free_run_in_order_paid_skipped(self):
        cmds = p5.run_free(dry_run=True, out=lambda x: None)
        self.assertEqual(len(cmds), 44)
        self.assertFalse(any("--paid" in c for c in cmds))
        self.assertEqual(cmds[:4], [p5.command("hand", "easy", 51), p5.command("script", "easy", 51),
                                    p5.command("random", "easy", 51), p5.command("script", "easy", 52)])
        fake_run(self.base, "script", "easy", 51)
        self.assertNotIn(p5.command("script", "easy", 51), p5.run_free(dry_run=True, out=lambda x: None))

    def test_waits_for_the_lock_and_retries_a_void_run_once(self):
        started, waits = [], []

        def start(cmd, cwd):
            started.append(" ".join(cmd))
            m = {"bench.handgmid": "hand", "bench.random12": "random"}.get(cmd[2], "script")
            sheet, seed = cmd[cmd.index("--sheet") + 1], int(cmd[cmd.index("--seed") + 1])
            void = len(started) <= 2                       # the first command ends with 0 sims twice
            fake_run(self.base, m, sheet, seed, name=str(len(started)), sims=0 if void else 10, summary=not void)
            return subprocess.CompletedProcess(cmd, 0)

        busy = iter([{"what": "paid agent"}, {"what": "paid agent"}] + [None] * 1000)
        with mock.patch.object(p5, "holder", lambda: next(busy)):
            done = p5.run_free(start=start, wait=waits.append, out=lambda x: None)
        self.assertEqual(waits, [60])                      # waited while the paid run held the lock
        self.assertEqual(started[:2], [p5.command("hand", "easy", 51)] * 2)   # one retry, then it moves on
        self.assertEqual(started[2], p5.command("script", "easy", 51))
        self.assertEqual(len(done), 45)
        self.assertEqual(p5.status("hand", "easy", 51)[0], "repeat allowed")

    def test_a_refused_start_is_tried_again(self):
        calls = []

        def start(cmd, cwd):
            calls.append(cmd)
            if len(calls) == 1:
                return subprocess.CompletedProcess(cmd, p5.LOCK_BUSY)
            fake_run(self.base, "hand", "easy", 51, name=str(len(calls)))
            raise KeyboardInterrupt
        with mock.patch.object(p5, "holder", lambda: None), self.assertRaises(KeyboardInterrupt):
            p5.run_free(start=start, wait=lambda s: None, out=lambda x: None)
        self.assertEqual(len(calls), 2)


class TestTable(Base):
    def test_rows_marks_summary_and_comparisons(self):
        powers = {51: 80.0, 52: 90.0, 53: None, 54: 70.0, 55: 100.0}
        for seed, pw in powers.items():
            fake_run(self.base, "agent", "medium", seed, sims=400, used=325, usd=0.29,
                     **(passing(pw, best={"200": 120.0, "400": pw, "600": pw, "830": pw}) if pw else {}))
            fake_run(self.base, "random", "medium", seed, sims=870, used=830, **(passing(85.0) if seed in (51, 52) else {}))
        fake_run(self.base, "hand", "medium", 51, sims=85, used=45)
        rows = p5.table(dest=self.base)
        a51 = next(r for r in rows if r["method"] == "agent" and r["seed"] == 51)
        self.assertEqual((a51["best_1"], a51["best_2"], a51["best_3"], a51["best_4"]),
                         ("120.0", "80.0 (final)", "80.0 (final)", "80.0 (final)"))
        self.assertEqual((a51["sims_used"], a51["sims_to_first_pass"], a51["tightest_margins"], a51["usd"]),
                         (325, 60, "swing_V 2.2%, gbw_MHz 3.3%", 0.29))
        self.assertEqual(a51["offline"], p5.OFFLINE)
        r51 = next(r for r in rows if r["method"] == "random search (12 knobs)" and r["seed"] == 51)
        self.assertEqual((r51["best_4"], r51["offline"]), ("85.0", ""))
        s = p5.summarise(rows, "medium", "agent")
        self.assertEqual((s["passes"], s["of"], s["median"], s["range"]), (4, 5, 85.0, (70.0, 100.0)))
        s = p5.summarise(rows, "medium", "random search (12 knobs)")
        self.assertEqual((s["passes"], s["median"], s["range"]), (2, None, (85.0, 85.0)))   # no median below 3
        self.assertEqual(p5.compare(rows, "medium", "random search (12 knobs)"), (3, 1, 5))   # 51, 54, 55 against 52
        self.assertEqual(p5.compare(rows, "medium", "textbook gm/ID recipe"), (4, 0, 5))
        with open(os.path.join(self.base, "table.md")) as f:
            md = f.read()
        self.assertIn("agent lower in 3 of 5 seeds, random search (12 knobs) lower in 1 of 5 seeds in this benchmark", md)
        self.assertIn("none (fewer than 3 PASS)", md)
        self.assertIn("| 4 of 5 | 85.0 | 70.0 - 100.0 |", md)
        self.assertIn("best after 830", md)
        with open(os.path.join(self.base, "table.csv")) as f:
            self.assertEqual(len(f.readlines()), 12)

    def test_easy_marks_and_notes(self):
        fake_run(self.base, "script", "easy", 51, sims=30, used=23,
                 **passing(54.2, best={"15": 60.0, "30": 54.2, "45": 54.2, "54": 54.2},
                           stamp={"commit": "c0", "clean_tree": False}))
        fake_run(self.base, "random", "easy", 51, name="a", sims=0, summary=False)
        fake_run(self.base, "random", "easy", 51, name="b", sims=12, summary=False)
        with mock.patch.object(p5, "FROZEN_COMMITS", [("c0", "freeze"), ("c1", "pre-check crash")]):
            rows = p5.table(dest=self.base)
        s = next(r for r in rows if r["method"] == "surrogate script")
        self.assertEqual((s["best_1"], s["best_2"], s["best_4"]), ("60.0", "54.2 (final)", "54.2 (final)"))
        self.assertIn("before the fix: pre-check crash", s["note"])
        self.assertIn("uncommitted changes", s["note"])
        r = next(r for r in rows if r["method"] == "random search (12 knobs)")
        self.assertEqual((r["verdict"], r["sims_used"]), ("ERROR", 12))
        self.assertIn("no summary", r["note"])
        self.assertIn("repeats easy_seed51_a", r["note"])
        with open(os.path.join(self.base, "table.md")) as f:
            self.assertIn("best after 54", f.read())

    def test_not_a_frozen_commit(self):
        fake_run(self.base, "script", "easy", 51, stamp={"commit": "zz", "clean_tree": True})
        with mock.patch.object(p5, "FROZEN_COMMITS", []):
            self.assertIn("not a frozen commit", p5.collect()[0]["note"])


class TestStamp(unittest.TestCase):
    def test_stamp(self):
        s = p5.stamp(prompt_sha="abc")
        self.assertEqual(len(s["commit"]), 40)
        self.assertEqual(s["surrogate_sha256"], "fc3aca23cf3583c7612e7b855e2d04f20e7645bf34f1a77bdeb5a7e4064c9cd3")
        self.assertEqual((s["prompt_sha256"], s["caps"]["full_checks"], s["caps"]["usd"]), ("abc", 10, 2.0))
        self.assertIn(s["clean_tree"], (True, False))


class TestAgentBenchmarkFlag(unittest.TestCase):
    def test_refuses_what_the_protocol_does_not_allow(self):
        bad = [["--fake", "--seed", "51", "--benchmark"],                                    # no --continue
               ["--fake", "--continue", "--seed", "61", "--benchmark"],                      # not a benchmark seed
               ["--paid", "--continue", "--seed", "51", "--model", "claude-haiku-5-5", "--benchmark"],
               ["--fake", "--continue", "--seed", "51", "--sheet", "hard", "--benchmark"]]
        for argv in bad:
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                agent_run.parse(argv)
        a = agent_run.parse(["--fake", "--continue", "--seed", "51", "--benchmark"])
        self.assertTrue(a.benchmark)
        self.assertFalse(agent_run.parse(["--fake", "--seed", "61"]).benchmark)

    def test_benchmark_runs_go_to_phase5_under_the_lock(self):
        seen = {}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(p5, "OUT", d), \
                mock.patch.object(agent_run, "_main", lambda a, out: seen.update(out=out, lock=p5.holder())):
            agent_run.main(["--fake", "--continue", "--seed", "52", "--benchmark"])
            self.assertEqual(seen["out"], os.path.join(d, "script"))
            self.assertIn("seed 52 surrogate script", seen["lock"]["what"])
            agent_run.main(["--fake", "--continue", "--seed", "52", "--no-surrogate", "--benchmark"])
            self.assertEqual(seen["out"], os.path.join(d, "agent_nosurrogate"))
            agent_run.main(["--fake", "--continue", "--seed", "61"])
            self.assertEqual((seen["out"], seen["lock"]), (agent_run.OUT, None))   # not a benchmark run: unchanged


if __name__ == "__main__":
    unittest.main()
