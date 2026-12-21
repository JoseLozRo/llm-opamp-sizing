"""Tests for bench/rehearse_phase5.py (no ngspice, no surrogate)."""
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from agent import run as agent_run
from bench import handgmid, phase5, random12
from bench import rehearse_phase5 as rh


class TestRehearsal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        # use_rehearsal_values changes module values: put them back after each test
        self.patches = [mock.patch.object(phase5, "OUT", phase5.OUT), mock.patch.object(phase5, "SEEDS", phase5.SEEDS),
                        mock.patch.object(phase5, "HAND_SEED", phase5.HAND_SEED), mock.patch.object(random12, "OUT", random12.OUT),
                        mock.patch.object(handgmid, "OUT", handgmid.OUT), mock.patch.object(rh, "OUT", self.tmp.name)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_12_free_runs_with_seed_71_each_in_its_own_process(self):
        rh.use_rehearsal_values()
        cmds = phase5.run_free(dry_run=True, out=lambda x: None)
        self.assertEqual(len(cmds), 12)
        self.assertTrue(all("--seed 71" in c and "--paid" not in c for c in cmds))
        self.assertEqual(sum("--benchmark" in c for c in cmds), 4)
        with mock.patch.object(subprocess, "run") as run:
            rh.start_child(cmds[1].split(), "/x")
        self.assertEqual(run.call_args[0][0][3:], ["ignore", "-m", "bench.rehearse_phase5", "--one", "agent.run",
                                                   "--sheet", "easy", "--seed", "71", "--fake", "--continue", "--benchmark"])

    def test_the_child_goes_through_benchmark_with_the_replaced_values(self):
        seen = {}
        with mock.patch.object(agent_run, "_main", lambda a, out: seen.update(b=a.benchmark, out=out, lock=phase5.holder())), \
                mock.patch("builtins.print"):
            rh.main(["--one", "agent.run", "--sheet", "easy", "--seed", "71", "--fake", "--continue", "--benchmark"])
        self.assertTrue(seen["b"])
        self.assertEqual(seen["out"], os.path.join(self.tmp.name, "script"))
        self.assertIn("seed 71", seen["lock"]["what"])
        for mod, folder in ((random12, "random12"), (handgmid, "handgmid")):
            with mock.patch.object(mod, "_main", lambda a: seen.update(out=mod.OUT, lock=phase5.holder())), mock.patch("builtins.print"):
                rh.main(["--one", "bench." + folder, "--sheet", "easy", "--seed", "71"])
            self.assertEqual(seen["out"], os.path.join(self.tmp.name, folder))
            self.assertIn("seed 71", seen["lock"]["what"])           # the lock is in the rehearsal folder too

    def test_paid_is_refused(self):
        with mock.patch.object(agent_run, "main") as m, self.assertRaises(SystemExit):
            rh.main(["--one", "agent.run", "--sheet", "easy", "--seed", "71", "--paid", "--continue", "--benchmark"])
        m.assert_not_called()


if __name__ == "__main__":
    unittest.main()
