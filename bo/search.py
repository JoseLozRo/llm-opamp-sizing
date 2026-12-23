"""
The SCBO search (PLAN_BO.md section 6). Every design goes through the agent's Session: the budget, the screen, the
refusals and the pre-check are its rules, the same as for random search. Nothing here gives a verdict.
"""
import time

from agent import config as cfg
from agent.suggest import tidy
from agent.tools import ToolError
from bench.random12 import MAX_ERRORS, draw
from bo import config as bc
from bo.data import Data


class Region:
    """The trust region's size and its two counters."""

    def __init__(self):
        self.restart()

    def restart(self):
        self.size, self.successes, self.failures = bc.SIZE_START, 0, 0

    def update(self, success):
        """Count one design. Returns True if the region fell below the minimum size: time to restart."""
        self.successes, self.failures = (self.successes + 1, 0) if success else (0, self.failures + 1)
        if self.successes == bc.SUCCESSES:
            self.size, self.successes = min(2 * self.size, bc.SIZE_MAX), 0
        elif self.failures == bc.FAILURES:
            self.size, self.failures = self.size / 2, 0
        return self.size < bc.SIZE_MIN


class Search:
    def __init__(self, session, rng, proposer, clock=time.time, deadline=None, log=lambda e: None):
        self.s, self.rng, self.proposer, self.clock, self.log = session, rng, proposer, clock, log
        self.deadline = clock() + cfg.MAX_TIME_S if deadline is None else deadline
        self.data, self.region = Data(session.sheet, session.screened), Region()
        self.n_start = bc.N_START if session.screened else bc.N_START_EASY
        self.to_start = self.n_start                     # starting designs still to simulate
        self.group = []                                  # design ids since the last full checks
        self.errors = self.redrawn = self.restarts = 0
        session.redrawn = 0

    def run(self):
        """Simulate until a cap. Returns why it stopped."""
        s = self.s
        while True:
            if self.time_up():
                return "time cap"
            if s.sims_left() < len(s.hard):
                return "simulation cap"
            if s.screened and s.full_checks >= s.full_check_limit():
                return "no full checks left"             # no further design could become a PASS
            centre = None if self.to_start > 0 else self.data.centre()
            if centre is None:                           # starting, or no valid design yet: no models
                self.step(self.random_design())
            else:
                design, note = self.proposer.propose(self.data, self.region.size, list(s.ids))
                self.log({"event": "bo", "centre": centre.id, "size": self.region.size, **note})
                if self.time_up():
                    return "time cap"
                self.step(design or self.random_design(), centre)
            if self.errors >= MAX_ERRORS:
                return f"error: {MAX_ERRORS} tool errors in a row"

    def time_up(self):
        return self.deadline - self.clock() < cfg.CLOSING_S

    def random_design(self):
        """The next untried design of random search's stream."""
        while True:
            d, r = draw(self.rng)
            self.redrawn += r
            self.s.redrawn = self.redrawn
            if tuple(tidy(d).values()) not in self.s.ids:
                return d

    def simulate(self, design, conditions):
        s = self.s
        try:
            out = s.simulate({**design, "conditions": conditions})
            self.errors = 0
        except ToolError as e:
            out, self.errors = {"error": str(e)}, self.errors + 1
        self.log({"event": "tool", "tool": "simulate", "input": design, "result": out, "sims": s.sims})
        for p in s.passes:                               # the same fields as random search's PASS list
            if "usd" not in p:
                p.update(usd=0.0, minutes=round((cfg.MAX_TIME_S - (self.deadline - self.clock())) / 60, 2))
        return out.get("design_id")

    def step(self, design, centre=None):
        """One new design at the screening conditions. centre: the one it was chosen around, None if drawn at random."""
        s = self.s
        i = self.simulate(design, [])
        if i is None:
            return
        d = s.designs[i]
        row = self.data.add(i, d["sizes"], [d["results"][c] for c in s.hard])
        self.to_start = max(self.to_start - 1, 0)
        if centre is not None and self.region.update(self.data.success(row, centre)):
            self.restart()
        if s.screened:
            self.group.append(i)
            if self.group_ends():
                self.full_checks()

    def restart(self):
        self.restarts += 1
        self.log({"event": "restart", "n": self.restarts, "sims": self.s.sims})
        self.data.restart()
        self.region.restart()
        self.proposer.restart()
        self.to_start = self.n_start

    # ---- full checks, by group
    def waiting(self):
        return [i for i in self.group if self.s.screen_ok(i) and not self.s.designs[i]["full"]]

    def group_ends(self):
        """After GROUP designs; earlier if another design would leave no room for a full check that is waiting."""
        s = self.s
        no_room_after = s.sims_left() - len(s.hard) < len(s.every) - len(s.hard)
        return len(self.group) >= bc.GROUP or (no_room_after and bool(self.waiting()))

    def full_checks(self):
        """Check the group's designs that pass the screen, cheapest first, each asked for once. Limits move after
        the last one; the region's size and counters are not touched."""
        s, failed, broken = self.s, set(), []
        todo, self.group = sorted(self.waiting(), key=s.power), []
        for i in todo:
            if self.time_up():
                break
            self.simulate(s.designs[i]["sizes"], list(s.every))
            d = s.designs[i]
            if d["full"]:                                # False after a refusal: nothing is learned from it
                failed |= self.data.full_check(i, [d["results"][c] for c in s.every])
                broken += [i] * self.data.row(i).broken      # as Data judges it: a missing value counts too
        moved = self.data.move(failed)
        if moved or broken:
            self.proposer.stale = True                   # earlier designs' values changed: refit before the next choice
            self.log({"event": "limits", "moved": moved, "broken": broken, "sims": s.sims})


def search(session, rng, proposer, clock=time.time, deadline=None, log=lambda e: None):
    """Returns (why it stopped, the Search). A PASS found before a crash or Ctrl-C is never lost."""
    run = Search(session, rng, proposer, clock, deadline, log)
    try:
        return run.run(), run
    except (Exception, KeyboardInterrupt) as e:
        if not session.passes:
            raise
        why = "stopped by the user" if isinstance(e, KeyboardInterrupt) else f"error: {type(e).__name__}"
        log({"event": "crash", "detail": why})
        return why, run
