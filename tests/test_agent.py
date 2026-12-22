"""Guardrails of the agent, with a fake LLM, fake simulations and a fake surrogate.
No key, no anthropic package, no network.

Run:   python3 -m unittest -v tests.test_agent
"""
import json
import os
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from agent import config as cfg
from agent import llm, suggest
from agent.fake import ScriptedLLM
from agent import run as run_module
from agent.run import SYSTEM, finish, first_message, nudge, parse, report_columns, result_text, run, system_prompt
from agent.tools import KNOBS, Session, ToolError, schemas
from spec.check_spec import load_spec

KNOB = dict(gmid_in=17.0, L_in=0.6, gmid_mir=14.0, L_mir=0.3, gmid_tail=17.0, L_tail=1.3, gmid_6=12.0, L_6=0.4,
            Itail=18.0, ratio=3.0, Cc=2.0, Rz=8.0)
GOOD = {"gain_dB": 70.0, "gbw_MHz": 30.0, "pm_deg": 70.0, "slew_V_per_us": 20.0, "swing_V": 1.3, "cmrr_dB": 65.0,
        "psrr_dB": 60.0, "power_uW": 200.0}
EVERY, HARD = suggest.sheet_conditions("medium")


class FakeSim:
    """ngspice stand-in: GOOD values, changed by self.change(sizes, condition number)."""

    def __init__(self, change=lambda s, c: {}):
        self.change, self.ran = change, []

    def __call__(self, sizes, conds, analyses=None):
        out = []
        for c in conds:
            i = suggest.GRID.index(c)
            self.ran.append(i)
            out.append({"sizes": dict(sizes), "cond": c, "status": "ok", "reason": "", "warnings": "", "sat_ok": True,
                        **GOOD, **self.change(sizes, i)})
        return out


class FakeSuggester:
    def __init__(self, optimistic=1.0):
        self.n, self.learned, self.top, self.n_final = 0, 0, optimistic, 5

    def update(self, results):
        self.learned += len(results)
        return len(results)

    def suggest(self, n, tried, best, low, high, beat=None):
        self.beat, self.centres = beat, best
        out = []
        for _ in range(n):
            self.n += 1
            out.append({"sizes": {**KNOB, "Rz": round(0.1 * self.n, 4)}, "score": 0.1,
                        "worst": {k: (v, 0.1, 0) for k, v in GOOD.items()}})
            if beat:
                out[-1].update(pessimistic_power=beat - 5, beats_best_pass=True)
        return out

    def optimistic(self, n, tried, best):
        self.tried = list(tried)
        self.final = [{"sizes": {**KNOB, "Cc": round(0.5 + 0.5 * j, 2), "Itail": 45.0}, "score": self.top} for j in range(self.n_final)]
        return (self.top, []) if self.top > 0 else (self.top, self.final)


def session(change=lambda s, c: {}, sheet="medium", time_left=3600.0, optimistic=1.0, budget=None):
    sim = FakeSim(change)
    return Session(sheet, FakeSuggester(optimistic), lambda: time_left, simulate=sim, budget=budget), sim


def call(**change):
    return {**KNOB, "conditions": [], **change}


BAD_GAIN = lambda s, c: {"gain_dB": 50.0}


class Script:
    """An LLM that plays a fixed list of replies: text, or a list of (tool, arguments)."""

    def __init__(self, *steps, tokens=1000, output=100, fail_at=None, stop=None, silent=()):
        self.silent = silent                                     # numbers of the replies without a reason
        self.steps, self.tokens, self.output, self.fail_at, self.stop = list(steps), tokens, output, fail_at, stop
        self.sent, self.n = [], 0

    def count(self, system, tools, messages):
        return self.tokens

    def send(self, system, tools, messages, timeout):
        self.n += 1
        self.sent.append(json.dumps(messages))
        if self.fail_at == self.n:
            raise ConnectionError("secret detail")
        step = self.steps.pop(0) if self.steps else "I stop."
        content = [{"type": "text", "text": step if isinstance(step, str) else "reason"}]
        if self.n in self.silent:
            content = []
        if not isinstance(step, str):
            content += [{"type": "tool_use", "id": f"t{self.n}_{j}", "name": n, "input": a} for j, (n, a) in enumerate(step)]
        return llm.Reply(content, self.stop or ("end_turn" if isinstance(step, str) else "tool_use"),
                         {"input": 0, "cache_write": self.tokens, "cache_read": 0, "output": self.output})


class TestNumbersOnly(unittest.TestCase):
    def test_every_tool_argument_is_a_number(self):
        def leaf_types(s):
            if s["type"] == "object":
                return {t for p in s["properties"].values() for t in leaf_types(p)}
            return leaf_types(s["items"]) if s["type"] == "array" else {s["type"]}
        self.assertEqual({t["name"] for t in schemas()}, {"simulate", "check_spec", "surrogate_suggest", "get_history"})
        for t in schemas():
            self.assertLessEqual(leaf_types(t["input_schema"]), {"number", "integer"}, t["name"])
            self.assertFalse(t["input_schema"]["additionalProperties"])

    def test_bad_arguments_run_nothing(self):
        s, sim = session()
        for bad in (call(Cc="2"), call(Cc=True), call(Cc=float("nan")), call(Cc=5.1), call(Rz=-1), call(conditions="all"),
                    call(conditions=[45]), call(conditions=[0.5]), call(conditions=["; rm"]), call(cmd=1),
                    {k: v for k, v in call().items() if k != "Cc"}, [], call(gmid_in=24.0, L_in=2.0, Itail=50.0)):
            with self.assertRaises(ToolError, msg=str(bad)):
                s.call("simulate", bad)
        for name, bad in (("check_spec", {"design_id": 1}), ("surrogate_suggest", {"n": 9}), ("surrogate_suggest", {"n": 2, "low": [1]}),
                          ("surrogate_suggest", {"n": 2, "low": [99.0] * 12}), ("get_history", {"n": 0}), ("bash", {})):
            with self.assertRaises(ToolError, msg=name):
                s.call(name, bad)
        self.assertEqual((sim.ran, s.sims, s.rounds, len(s.designs)), ([], 0, 0, 0))


class TestScreenAndBudget(unittest.TestCase):
    def test_other_conditions_run_only_after_the_screen(self):
        s, sim = session(BAD_GAIN)
        r = s.call("simulate", call(conditions=EVERY))
        self.assertEqual((sim.ran, s.sims, s.full_checks), (HARD, 5, 0))
        self.assertFalse(r["passes_screen"])
        self.assertIn("not run", r["note"])

    def test_screen_uses_62p5_for_simulated_pm_only(self):
        for pm, ok in ((62.4, False), (62.6, True)):
            s, _ = session(lambda d, c: {"pm_deg": pm})
            self.assertEqual(s.call("simulate", call())["passes_screen"], ok)
        s, _ = session(lambda d, c: {"cmrr_dB": 60.1, "psrr_dB": 50.1, "pm_deg": 70 if c in HARD else 60.1})
        self.assertEqual(s.call("simulate", call(conditions=EVERY))["verdict"], "PASS")   # 45 judged at the sheet's limits

    def test_known_results_are_free(self):
        s, sim = session(BAD_GAIN)
        s.call("simulate", call())
        self.assertEqual(s.call("simulate", call())["ran"], 0)
        self.assertEqual((len(sim.ran), s.sims, len(s.designs)), (5, 5, 1))

    def test_at_most_8_full_checks(self):
        s, _ = session(lambda d, c: {} if c in HARD else {"gain_dB": 50.0})
        for j in range(9):
            r = s.call("simulate", call(Rz=j + 1.0, conditions=EVERY))
        self.assertEqual(s.full_checks, 8)
        self.assertIn("no full checks left", r["note"])
        self.assertEqual(s.sims, 8 * 45 + 5)

    def test_one_extra_condition_counts_as_a_full_check(self):
        s, _ = session()
        s.call("simulate", call(conditions=[0]))
        s.call("simulate", call(conditions=[1]))
        self.assertEqual((s.full_checks, s.sims), (1, 7))

    def test_simulation_cap_keeps_70_for_the_program(self):
        s, sim = session(BAD_GAIN)
        n = 0
        with self.assertRaises(ToolError):
            while True:
                n += 1
                s.call("simulate", call(Rz=round(n * 0.05, 2)))
        self.assertEqual((s.sims, len(sim.ran), len(s.designs)), (830, 830, 166))
        out = finish(s, "simulation cap")
        self.assertEqual((out["conditions"], s.sims, len(sim.ran)), (45, 870, 870))
        self.assertEqual(out["verdict"], "NOT FOUND")

    def test_ten_rounds_and_every_result_is_learned(self):
        s, _ = session(BAD_GAIN)
        s.call("simulate", call())
        for _ in range(10):
            s.call("surrogate_suggest", {"n": 1})
        self.assertEqual(s.suggester.learned, 5)
        with self.assertRaises(ToolError):
            s.call("surrogate_suggest", {"n": 1})

    def test_no_round_in_the_last_10_minutes(self):
        s, _ = session(time_left=599)
        with self.assertRaises(ToolError):
            s.call("surrogate_suggest", {"n": 1})
        self.assertEqual(s.rounds, 0)


class TestVerdict(unittest.TestCase):
    def go(self, script, s, **kw):
        meter = llm.CostMeter(cfg.MODEL, **kw)
        why, replies, _ = run(script, s, meter)
        return finish(s, why), meter, why

    def test_pass_only_from_45_real_simulations(self):
        s, sim = session()
        out, _, why = self.go(Script([("simulate", call(conditions=EVERY))]), s)
        self.assertEqual((out["verdict"], why, out["conditions"], len(set(sim.ran)), out["sims_at_pass"]), ("PASS", "pass", 45, 45, 45))

    def test_claiming_a_pass_is_not_a_pass(self):
        s, _ = session(lambda d, c: {} if c in HARD else {"gain_dB": 50.0})
        out, _, _ = self.go(Script([("simulate", call())], *["PASS! All 45 conditions are met."] * 3), s)
        self.assertEqual(out["verdict"], "NOT FOUND")
        self.assertEqual(out["blocking"]["spec"], "gain_dB")

    def test_one_failing_condition_of_45_is_not_a_pass(self):
        for change in ({"power_uW": 300.1}, {"status": "bad_op", "reason": "x"}, {"psrr_dB": float("nan")}):
            s, _ = session(lambda d, c: change if c == 44 else {})
            out, _, _ = self.go(Script([("simulate", call(conditions=EVERY))]), s)
            self.assertEqual(out["verdict"], "NOT FOUND", change)

    def test_stopping_early_is_still_not_found(self):
        """Gate attempt 1: one simulated design, one round, then three replies without a tool."""
        s, _ = session(BAD_GAIN, optimistic=-0.8)
        out, _, why = self.go(Script([("surrogate_suggest", {"n": 1})], [("simulate", call())], *["It can't be met."] * 3), s)
        self.assertEqual((out["verdict"], why), ("NOT FOUND", "the agent stopped"))

    def test_the_scripted_stand_in_is_called_the_script_when_it_stops(self):
        s, _ = session(BAD_GAIN, optimistic=0.5)
        script = Script(*["done"] * 3)
        script.who = "the script"
        _, _, why = self.go(script, s)
        self.assertEqual(why, "the script stopped")
        self.assertEqual(ScriptedLLM.who, "the script")
        self.assertFalse(hasattr(llm.ClaudeLLM, "who"))                      # the real agent keeps "the agent stopped"

    def test_the_rule_and_the_usage_reach_the_agent(self):
        s, _ = session(BAD_GAIN)
        for part in ("at least 20 different designs", "at least 5 surrogate rounds count", "at least 2 new designs", "Near-copies"):
            self.assertIn(part, SYSTEM)
        self.assertNotIn("@", SYSTEM)
        self.assertIn("20 different designs and 5 surrogate rounds that count", first_message(s))
        self.assertIn("70 more simulations are kept for the program: 45 for the closing report, 25 for its final test", first_message(s))
        want = {"different_designs": "1 of 20", "counted_rounds": "0 of 5", "enough": False}
        self.assertEqual(s.call("simulate", call())["cannot_meet_evidence"], want)
        self.assertEqual(s.call("get_history", {"n": 1})["cannot_meet_evidence"], want)
        self.assertEqual(s.call("surrogate_suggest", {"n": 1})["cannot_meet_evidence"], {**want, "counted_rounds": "1 of 5"})
        script = Script([("simulate", call())], "It can't be met.")
        run(script, s, llm.CostMeter(cfg.MODEL))
        self.assertIn("if you stop now the verdict is NOT FOUND", json.loads(script.sent[2])[-1]["content"])

    def test_nothing_simulated(self):
        s, _ = session()
        self.assertEqual(self.go(Script(), s)[0]["verdict"], "NOT FOUND")

    def test_cut_off_reply_runs_no_tool(self):
        s, sim = session()
        s2_, _, why = self.go(Script([("simulate", call(conditions=EVERY))], stop="max_tokens", output=6000), s)
        self.assertEqual(s.full_checks, 0)
        self.assertEqual(why, "cost cap")

    def test_time_cap(self):
        s, _ = session()
        clock = iter(range(0, 10 ** 6, 400))
        why, _, _ = run(Script(*[[("get_history", {"n": 1})]] * 99), s, llm.CostMeter(cfg.MODEL), clock=lambda: next(clock), deadline=3600)
        self.assertEqual(why, "time cap")


class TestCost(unittest.TestCase):
    def test_cap_is_checked_before_every_call_and_never_passed(self):
        s, _ = session(BAD_GAIN)
        script = Script(*[[("get_history", {"n": 1})]] * 999, tokens=20000, output=cfg.MAX_TOKENS)   # every call at its worst
        meter = llm.CostMeter(cfg.MODEL)
        why, _, _ = run(script, s, meter)
        self.assertEqual(why, "cost cap")
        self.assertLessEqual(meter.spent, 1.0)
        self.assertGreater(meter.spent, 0.85)
        self.assertEqual(len(meter.calls), script.n)

    def test_prices(self):
        m = llm.CostMeter("claude-sonnet-5-5")
        self.assertAlmostEqual(m.cost({"input": 1e6, "cache_write": 1e6, "cache_read": 1e6, "output": 1e6}), 2 + 2.5 + 0.1 + 10)
        self.assertAlmostEqual(m.worst(20000), (20000 * 1.05 * 2.5 + 6000 * 10) / 1e6)
        with self.assertRaises(ValueError):
            llm.CostMeter("some-other-model")
        with self.assertRaises(llm.CostCap):
            llm.CostMeter("claude-haiku-5-5").check(99_000)          # would cross 100,000 with the 5% slack

    def test_a_failed_call_stops_the_run_and_counts_at_its_worst(self):
        s, _ = session(BAD_GAIN)
        script, meter, log = Script([("simulate", call())], fail_at=2), llm.CostMeter(cfg.MODEL), []
        why, _, _ = run(script, s, meter, log=log.append)
        self.assertEqual(script.n, 2)                                # no retry
        self.assertTrue(why.startswith("error"))
        self.assertNotIn("secret detail", json.dumps(log) + why)
        self.assertAlmostEqual(meter.calls[-1]["usd"], meter.worst(1000))
        self.assertEqual(finish(s, why)["verdict"], "ERROR")


class TestKeyAndTerminal(unittest.TestCase):
    ENV = {"ANTHROPIC_API_KEY": "sk-test-not-real"}

    def test_refuses_inside_claude_code_or_without_key(self):
        for env in ({**self.ENV, "CLAUDECODE": "1"}, {**self.ENV, "CLAUDE_CODE_ENTRYPOINT": "cli"}, {}):
            with mock.patch.dict(os.environ, env, clear=True), self.assertRaises(SystemExit) as e:
                llm.ClaudeLLM()
            self.assertNotIn("sk-test", str(e.exception))

    def test_model_flag(self):
        self.assertEqual(parse(["--paid"]).model, "claude-sonnet-5-5")
        self.assertEqual(parse(["--paid", "--model", "claude-haiku-5-5"]).model, "claude-haiku-5-5")
        self.assertEqual(set(cfg.PRICES), {"claude-sonnet-5-5", "claude-haiku-5-5"})
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            parse(["--paid", "--model", "claude-opus-5-5"])

    def test_the_chosen_model_is_called_priced_and_recorded(self):
        made = []
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(run_module, "OUT", out), \
                mock.patch.object(run_module, "check_paid_allowed"), \
                mock.patch.object(run_module, "ClaudeLLM", lambda m: made.append(m) or Script([("simulate", call())])), \
                mock.patch.object(run_module, "Session", lambda *a, **k: session()[0]), \
                mock.patch.object(run_module, "Suggester"), mock.patch("builtins.print"), \
                mock.patch("sys.argv", ["run", "--paid", "--model", "claude-haiku-5-5"]):
            run_module.main()
            folder = os.path.join(out, os.listdir(out)[0])
            s = json.load(open(os.path.join(folder, "summary.json")))
            first = json.loads(open(os.path.join(folder, "log.jsonl")).readline())
        self.assertEqual((made, s["model"], first["model"]), (["claude-haiku-5-5"],) + ("claude-haiku-5-5",) * 2)
        c = s["calls"][0]
        self.assertAlmostEqual(c["usd"], (c["input"] * 0.10 + c["cache_write"] * 0.125 + c["cache_read"] * 0.01 + c["output"] * 0.50) / 1e6)
        self.assertAlmostEqual(s["usd"], sum(x["usd"] for x in s["calls"]))

    def test_request_settings(self):
        made, sent = {}, []
        block = types.SimpleNamespace(model_dump=lambda mode: {"type": "text", "text": "hi"})
        usage = types.SimpleNamespace(input_tokens=1, cache_creation_input_tokens=None, cache_read_input_tokens=3, output_tokens=4)
        messages = types.SimpleNamespace(
            count_tokens=lambda **k: types.SimpleNamespace(input_tokens=7),
            create=lambda **k: sent.append(k) or types.SimpleNamespace(content=[block], stop_reason="end_turn", usage=usage))
        stub = types.SimpleNamespace(Anthropic=lambda **k: made.update(k) or types.SimpleNamespace(messages=messages))
        with mock.patch.dict(os.environ, self.ENV, clear=True), mock.patch.dict("sys.modules", anthropic=stub):
            c = llm.ClaudeLLM()
            self.assertNotIn("ANTHROPIC_API_KEY", os.environ)        # ngspice never sees it
        self.assertEqual(made["max_retries"], 0)
        self.assertEqual(c.count("s", [], []), 7)
        r = c.send("s", schemas(), [], 30.0)
        self.assertEqual(r.usage, {"input": 1, "cache_write": 0, "cache_read": 3, "output": 4})
        self.assertIs(r.raw[0], block)                               # goes back unchanged
        k = sent[0]
        self.assertEqual((k["model"], k["tool_choice"], k["max_tokens"], k["cache_control"]),
                         (cfg.MODEL, {"type": "auto"}, cfg.MAX_TOKENS, {"type": "ephemeral"}))


class TestConversation(unittest.TestCase):
    def test_append_only_and_every_call_answered(self):
        s, _ = session(BAD_GAIN)
        script = Script([("simulate", call()), ("simulate", call(Cc=9.0))], [("get_history", {"n": 1})])
        run(script, s, llm.CostMeter(cfg.MODEL))
        for a, b in zip(script.sent, script.sent[1:]):
            self.assertTrue(b.startswith(a[:-1]))                    # earlier text never changes: caching keeps working
        last = json.loads(script.sent[1])[-1]["content"]
        self.assertEqual([(b["tool_use_id"], b["is_error"]) for b in last], [("t1_0", False), ("t1_1", True)])

    def test_calls_without_a_reason_run_with_one_reminder(self):
        s, sim = session(BAD_GAIN)
        log = []
        script = Script([("simulate", call()), ("simulate", call(Rz=1.0))], [("simulate", call(Rz=2.0))], silent=(1,))
        _, _, missing = run(script, s, llm.CostMeter(cfg.MODEL), log=log.append)
        self.assertEqual((missing, len(sim.ran)), (1, 15))       # everything ran, nothing was sent twice
        first, second = json.loads(script.sent[1])[-1]["content"]
        self.assertFalse(first["is_error"] or second["is_error"])
        self.assertNotIn("reminder", json.loads(first["content"]))
        self.assertIn("Reason:", json.loads(second["content"])["reminder"])
        self.assertNotIn("reminder", script.sent[2].split('"t2_0"')[-1])           # a reply with a reason gets none
        self.assertEqual([e["reason"] for e in log if e["event"] == "reply"][:2], ["no reason given", "reason"])
        s, sim = session(BAD_GAIN)                               # also when the call itself is wrong
        script = Script([("simulate", call(Cc=99))], silent=(1,))
        run(script, s, llm.CostMeter(cfg.MODEL))
        block = json.loads(script.sent[1])[-1]["content"][0]
        self.assertTrue(block["is_error"])
        self.assertEqual(set(json.loads(block["content"])), {"error", "reminder"})

    def test_prompt_facts(self):
        s, _ = session()
        for going in (False, True):
            s.keep_going = going
            text = system_prompt(s)
            self.assertIn("Low gmid_in raises VGS1 and can push M5 out of saturation", text)
            self.assertNotIn("High gmid_in lowers VGS1", text)
            self.assertIn("usually 3-16% above Itail x (2 + ratio) x VDD", text)
            self.assertNotIn("calls are not run", text)

    def test_prompt_states_the_real_numbers(self):
        s, _ = session()
        text = first_message(s)
        self.assertIn("Screening conditions: " + ", ".join(map(str, HARD)), text)
        self.assertIn("pm_deg >62.5", text)
        self.assertIn('"simulations": 830', text)

    def test_scripted_llm_finishes_a_run(self):
        s, _ = session(lambda d, c: {} if d["Rz"] >= 0.5 else {"gain_dB": 60.0})
        why, _, _ = run(ScriptedLLM(), s, llm.CostMeter(cfg.MODEL))
        self.assertEqual((why, finish(s, why)["verdict"]), ("pass", "PASS"))


def spread(n):
    """n buildable designs, each at least 0.05 from the others."""
    return [{**KNOB, "Rz": 0.8 * (j % 15), "Itail": 18.0 if j < 15 else 24.0} for j in range(n)]


class TestCannotMeet(unittest.TestCase):
    """PLAN_PHASE4.md 7: 20 different designs, 5 rounds that count, then the program's final test."""

    def evidence(self, designs=20, rounds=5, change=BAD_GAIN, top=-0.2, sheet="medium", budget=None, uses_surrogate=True):
        """A session after `designs` designs with `rounds` rounds spread evenly between them."""
        sim = FakeSim(change)
        s = Session(sheet, FakeSuggester(top), lambda: 3600.0, simulate=sim, budget=budget, uses_surrogate=uses_surrogate)
        for j, k in enumerate(spread(designs)):
            if rounds and j % (designs // rounds) == 0 and s.rounds < rounds:
                s.call("surrogate_suggest", {"n": 1})
            s.call("simulate", {**k, "conditions": []})
        return s, sim

    def test_20_designs_and_5_counted_rounds_are_both_needed(self):
        for designs, rounds, want in ((20, 5, "CANNOT MEET"), (19, 5, "NOT FOUND"), (20, 4, "NOT FOUND")):
            s, _ = self.evidence(designs, rounds)
            out = finish(s, "the agent stopped")
            self.assertEqual((out["verdict"], len(s.different), s.counted_rounds), (want, designs, rounds))
            self.assertEqual(out["final_test"] is None, want == "NOT FOUND")

    def test_simulations_alone_are_no_evidence(self):
        s, _ = self.evidence(19, 5)
        s.sims = 830                                                     # the old rule asked for 450
        s.budget = {**s.budget, "sims": 2000}
        self.assertEqual(finish(s, "simulation cap")["verdict"], "NOT FOUND")

    def test_near_copies_do_not_count(self):
        s, _ = session(BAD_GAIN)
        self.assertNotIn("not_counted_as_evidence", s.call("simulate", call()))
        out = s.call("simulate", call(Cc=2.002))                         # 0.1% more Cc
        self.assertEqual((len(s.designs), len(s.different)), (2, 1))
        self.assertIn("too close", out["not_counted_as_evidence"])
        s.call("simulate", call(Rz=8.7))                                 # 0.7/15 = 0.047
        self.assertEqual(len(s.different), 1)
        s.call("simulate", call(Rz=8.8))                                 # 0.8/15 = 0.053
        self.assertEqual(len(s.different), 2)
        self.assertNotIn("not_counted_as_evidence", s.call("simulate", call()))      # asked again: still counted once
        self.assertEqual(len(s.different), 2)

    def test_a_design_that_could_not_be_measured_does_not_count_but_a_broken_one_does(self):
        for status, n in (("bad_op", 1), ("fail", 0)):
            s, _ = session(lambda d, c: {"status": status, "reason": "x"} if c == HARD[0] else {})
            s.call("simulate", call())
            self.assertEqual(len(s.different), n, status)

    def test_a_round_counts_only_after_2_new_designs(self):
        s, _ = session(BAD_GAIN)
        seen, designs = [], iter(spread(8))
        for new in (0, 0, 1, 1, 2, 3):
            for _ in range(new):
                s.call("simulate", {**next(designs), "conditions": []})
            s.call("surrogate_suggest", {"n": 1})
            seen.append(s.counted_rounds)
        self.assertEqual(seen, [1, 1, 1, 1, 2, 3])                       # 1 + 1 is not 2 since the previous round
        s.call("simulate", call(Rz=13.0))
        s.call("simulate", call(Rz=13.1))                                # a near-copy is not a new design
        s.call("surrogate_suggest", {"n": 1})
        self.assertEqual((s.counted_rounds, s.rounds), (3, 7))

    def test_methods_without_a_surrogate_need_no_rounds(self):
        s, _ = self.evidence(20, 0, uses_surrogate=False)
        self.assertEqual(s.evidence(), {"different_designs": "20 of 20", "enough": True})
        out = finish(s, "simulation cap")
        self.assertEqual((out["verdict"], len(out["final_test"]["designs"])), ("CANNOT MEET", 5))
        s, _ = self.evidence(20, 0)                                      # the same run by a surrogate method
        self.assertEqual(finish(s, "simulation cap")["verdict"], "NOT FOUND")

    def test_an_optimistic_candidate_means_not_found(self):
        s, _ = self.evidence(top=0.1)
        out = finish(s, "the agent stopped")
        self.assertEqual((out["verdict"], out["final_test"]["designs"], out["final_test"]["sims"]), ("NOT FOUND", [], 0))

    def test_all_5_must_fail(self):
        final = lambda d: d["Itail"] == 45.0                             # the designs of the final test
        one = lambda d: final(d) and d["Cc"] == 1.5
        cases = {                                                        # change of the one design -> result, verdict
            "fails": ({"gain_dB": 50.0}, "all failed", "CANNOT MEET"),
            "bad_op": ({"status": "bad_op", "reason": "M6 cannot"}, "all failed", "CANNOT MEET"),
            "fail": ({"status": "fail", "reason": "timeout"}, "a design could not be measured", "NOT FOUND"),
            "meets": ({}, "a design meets the limits", "NOT FOUND"),
            "pm 61": ({"pm_deg": 61.0}, "a design meets the limits", "NOT FOUND"),      # no extra PM margin here
            "pm 60": ({"pm_deg": 60.0}, "all failed", "CANNOT MEET"),
        }
        for name, (change, result, verdict) in cases.items():
            s, _ = self.evidence(change=lambda d, c: change if one(d) else BAD_GAIN(d, c))
            out = finish(s, "the agent stopped")
            t = out["final_test"]
            self.assertEqual((t["result"], out["verdict"], t["sims"], len(t["designs"])), (result, verdict, 25, 5), name)
            json.dumps(out, allow_nan=False)
        good = [d for d in t["designs"] if d["outcome"] == "meets the limits"]
        self.assertEqual(good, [])

    def test_a_design_that_meets_the_limits_is_reported_with_the_note_and_is_no_pass(self):
        ok = lambda d, c: {} if d["Itail"] == 45.0 and d["Cc"] == 1.5 else {"gain_dB": 50.0}
        for sheet, budget in (("medium", None), ("easy", None)):
            s, _ = self.evidence(change=ok, sheet=sheet, budget=budget)
            out = finish(s, "the agent stopped")
            (good,) = [d for d in out["final_test"]["designs"] if d["outcome"] == "meets the limits"]
            self.assertEqual((out["verdict"], good["knobs"]["Cc"]), ("NOT FOUND", 1.5))
            self.assertIn("not a PASS of this run", good["note"])
            self.assertEqual(good["specs"]["gain_dB"]["worst"], 70.0)
            self.assertIsNone(s.passed)
            self.assertNotEqual(out["knobs"], good["knobs"])
            rep = report_columns(s, out["best_design"], settle=lambda k, conds: [30.0] * len(conds))
            self.assertEqual((rep["pass_designs"], len(rep["designs"])), (0, 1))

    def test_too_few_new_designs_is_not_found(self):
        s, _ = self.evidence()
        s.suggester.n_final = 4
        out = finish(s, "the agent stopped")
        self.assertEqual((out["verdict"], out["final_test"]["sims"]), ("NOT FOUND", 0))

    def test_the_final_test_fits_in_the_budget(self):
        s, sim = self.evidence()
        for j in range(400):                                             # the method spends all it can
            if s.sims_left() < 5:
                break
            s.call("simulate", call(Cc=round(0.6 + 0.005 * j, 3), Itail=30.0))
        self.assertEqual(s.sims, 830)
        out = finish(s, "simulation cap")
        self.assertEqual((out["verdict"], s.sims, len(sim.ran)), ("CANNOT MEET", 895, 895))
        self.assertEqual(len(s.suggester.tried), len(s.designs))         # told about every simulated design
        s, sim = self.evidence(sheet="easy")
        self.assertEqual((s.sims_left(), s.reserve), (60 - 6 - 20, 6))
        self.assertEqual((finish(s, "the agent stopped")["verdict"], s.sims), ("CANNOT MEET", 25))

    def test_texts_and_verdict_agree(self):
        for designs, rounds in ((0, 0), (19, 5), (20, 4), (20, 5)):
            s, _ = self.evidence(designs, rounds) if designs else session(BAD_GAIN)
            enough, text = s.evidence()["enough"], nudge(s)
            self.assertIn(f"{designs} of 20 different designs, {rounds} of 5 surrogate rounds that count", text)
            self.assertEqual(("the verdict is NOT FOUND" in text, "to end the run" in text), (not enough, enough))
            s.suggester.top = -0.2
            self.assertEqual(finish(s, "the agent stopped")["verdict"], "CANNOT MEET" if enough else "NOT FOUND")

    def test_replay_of_gate_attempt_2_under_the_new_rule(self):
        """The recorded verdicts stay CANNOT MEET; under the new rule the same calls give NOT FOUND."""
        root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results/phase4/agent")
        for name, designs, counted in (("impossible_gbw_seed6_paid_20261219_160712", 1, 1),
                                       ("impossible_conflict_seed6_paid_20261219_161128", 2, 1)):
            with open(os.path.join(root, name, "summary.json")) as f:
                self.assertEqual(json.load(f)["verdict"], "CANNOT MEET")
            sheet = name.split("_seed")[0]
            s = Session(sheet, FakeSuggester(-0.7), lambda: 3600.0, simulate=FakeSim(lambda d, c: {"power_uW": 400.0}))
            with open(os.path.join(root, name, "log.jsonl")) as f:
                for e in map(json.loads, f):
                    if e["event"] == "tool":
                        s.call(e["tool"], e["input"])
            self.assertEqual((s.rounds, len(s.different), s.counted_rounds), (5, designs, counted))
            self.assertEqual(finish(s, "the agent stopped")["verdict"], "NOT FOUND")


def by_rz(extra=0.0):
    """Power = 100 uW + 10 x Rz at the screening conditions, and `extra` more elsewhere. Every other spec passes."""
    return lambda d, c: {"power_uW": 100.0 + 10 * d["Rz"] + (0 if c in HARD else extra)}


class TestContinue(unittest.TestCase):
    """PLAN_PHASE4.md 7.3: the run goes on after its first PASS, to lower the worst-case power."""

    def going(self, change=None, sheet="medium", **kw):
        s, sim = session(change or by_rz(), sheet=sheet, **kw)
        s.keep_going = True
        return s, sim

    def go(self, s, *steps, **kw):
        meter = llm.CostMeter(cfg.MODEL)
        script = Script(*steps, **kw)
        why, _, _ = run(script, s, meter)
        return finish(s, why), why, script

    full = staticmethod(lambda **k: [("simulate", call(conditions=EVERY, **k))])

    def test_without_the_option_the_first_pass_ends_the_run(self):
        s, sim = session(by_rz())
        out, why, script = self.go(s, self.full(Rz=8.0), self.full(Rz=1.0))
        self.assertEqual((why, script.n, s.sims, out["knobs"]["Rz"]), ("pass", 1, 45, 8.0))
        for k in ("goal", "passes", "best_power_after_sims"):
            self.assertNotIn(k, out)
        self.assertEqual(system_prompt(s), SYSTEM)
        self.assertFalse(parse(["--fake"]).keep_going)

    def test_the_lowest_power_pass_is_reported_not_the_first_or_last(self):
        s, _ = self.going(by_rz(extra=8.0))
        out, why, _ = self.go(s, self.full(Rz=8.0), self.full(Rz=2.0), self.full(Rz=2.5))      # 2.5: 125 < 128, but 133 in the end
        self.assertEqual((len(out["passes"]), out["full_check_use"]["refused"]["pre_check_power_too_high"]), (2, 1))
        with mock.patch.object(cfg, "PRECHECK", ()):                      # a worse PASS can still slip through elsewhere
            s, _ = self.going(by_rz(extra=8.0))
            out, why, _ = self.go(s, self.full(Rz=8.0), self.full(Rz=2.0), self.full(Rz=2.5))
        self.assertEqual((out["verdict"], why, out["knobs"]["Rz"]), ("PASS", "the agent stopped", 2.0))
        self.assertEqual([(p["power_uW"], p["sims"], p["best_so_far"]) for p in out["passes"]],
                         [(188.0, 45, True), (128.0, 90, True), (133.0, 135, False)])
        self.assertEqual((out["first_pass"]["sims"], out["sims_at_pass"]), (45, 45))
        self.assertEqual(out["best_power_after_sims"], {"200": 128.0, "400": 128.0, "600": 128.0, "830": 128.0})
        self.assertTrue(all(p["usd"] > 0 and p["minutes"] >= 0 for p in out["passes"]))
        self.assertLess(out["passes"][0]["usd"], out["passes"][1]["usd"])
        json.dumps(out, allow_nan=False)

    def test_progress_marks_show_only_what_was_known_then(self):
        s, _ = self.going()
        steps = [self.full(Rz=8.0)] + [[("simulate", call(Rz=9.0 + 0.01 * j))] for j in range(40)] + [self.full(Rz=1.0)]
        out, _, _ = self.go(s, *steps, tokens=10, output=1)
        self.assertEqual(out["best_power_after_sims"], {"200": 180.0, "400": 110.0, "600": 110.0, "830": 110.0})
        s, _ = self.going(lambda d, c: {"gain_dB": 50.0})
        out, _, _ = self.go(s, [("simulate", call())])
        self.assertEqual((out["verdict"], out["passes"], out["first_pass"], out["best_power_after_sims"]["830"]), ("NOT FOUND", [], None, None))

    def test_a_hopeless_full_check_is_refused_and_free(self):
        s, sim = self.going()
        s.simulate(call(Rz=2.0, conditions=EVERY))
        for rz in (2.1, 3.0):
            out = s.simulate(call(Rz=rz, conditions=EVERY))
            self.assertIn("not below the best PASS", out["note"])
        self.assertEqual((s.full_checks, s.sims, out["ran"]), (1, 45 + 10, 5))
        self.assertEqual(s.refused["cannot_beat_the_best_pass"], 2)
        self.assertEqual(out["best_pass"], {"design_id": 1, "worst_power_uW": 120.0})
        s.simulate(call(Rz=1.9, conditions=EVERY))
        self.assertEqual((s.full_checks, s.best_pass()["design_id"]), (2, 4))
        s, _ = session(by_rz())                                           # without the option nothing is refused
        for rz in (2.0, 3.0):
            s.simulate(call(Rz=rz, conditions=EVERY))
        self.assertEqual((s.full_checks, s.refused["cannot_beat_the_best_pass"]), (2, 0))

    def test_the_pre_check_refuses_before_a_full_check_is_used(self):
        PRE = [suggest.GRID.index(dict(corner=c, temp=t, vdd=v)) for c, t, v in cfg.PRECHECK]
        self.assertEqual(PRE, [35, 38])
        high = lambda d, c: {"power_uW": 100.0 + 10 * d["Rz"] + (8 if c == 38 else 0)}       # highest at one pre-check condition
        s, sim = self.going(high)
        first = s.simulate(call(Rz=2.0, conditions=EVERY))
        self.assertEqual((first["ran"], s.precheck_sims), (45, 0))        # no PASS to beat yet: no pre-check
        n = len(sim.ran)
        out = s.simulate(call(Rz=2.0 + 0.5 - 0.6, conditions=EVERY))      # 119 + 8 = 127 < 128: goes on
        self.assertEqual((out["verdict"], out["ran"], sim.ran[n + 5:n + 7], s.full_checks), ("PASS", 45, PRE, 2))
        s, sim = self.going(high)
        s.simulate(call(Rz=2.0, conditions=EVERY))
        s.simulate(call(Rz=1.5, conditions=EVERY))                        # best PASS 123
        out = s.simulate(call(Rz=1.7, conditions=EVERY))                  # screening 117 < 123, pre-check 125 >= 123
        self.assertIn("pre-check", out["note"])
        self.assertEqual((out["ran"], s.sims, s.full_checks, s.refused["pre_check_power_too_high"], s.precheck_sims), (7, 97, 2, 1, 4))
        again = s.simulate(call(Rz=1.7, conditions=EVERY))                # asked again: free, still refused
        self.assertEqual((again["ran"], s.sims, s.full_checks), (0, 97, 2))

    def test_the_pre_check_is_not_run_when_the_full_check_is_impossible(self):
        s, sim = self.going()
        for j in range(10):
            s.simulate(call(Rz=round(12 - j, 1), conditions=EVERY))
        n = s.sims
        s.simulate(call(Rz=1.0, conditions=EVERY))                        # no full checks left
        self.assertEqual(s.sims, n + 5)
        s, sim = self.going()
        s.simulate(call(Rz=8.0, conditions=EVERY))
        s.budget = {**s.budget, "sims": s.sims + s.reserve + 5 + 39}      # one simulation too few for the 40
        out = s.simulate(call(Rz=1.0, conditions=EVERY))
        self.assertEqual((out["ran"], s.full_checks), (5, 1))
        s, sim = session(by_rz(extra=8.0))                                # without --continue there is no pre-check
        for rz in (2.0, 1.5):
            s.simulate(call(Rz=rz, conditions=EVERY))
        self.assertEqual((s.full_checks, s.precheck_sims), (2, 0))

    def test_caps_hold_after_a_pass(self):
        s, sim = self.going()
        self.assertEqual((s.left()["full_checks"], session()[0].left()["full_checks"]), (10, 8))      # 10 with --continue only
        for j in range(12):
            out = s.simulate(call(Rz=round(12 - j, 1), conditions=EVERY))
        self.assertEqual((s.full_checks, len(s.passes), s.refused["no_full_checks_left"]), (10, 10, 2))
        self.assertEqual(out["left"]["full_checks"], 0)
        self.assertIn("no full checks left", out["note"])
        with self.assertRaises(ToolError):
            for j in range(400):
                s.simulate(call(Rz=round(13 + 0.005 * j, 3)))
        self.assertEqual((s.sims, len(sim.ran)), (830, 830))              # the 70 reserved ones stay reserved
        out = finish(s, "simulation cap")
        self.assertEqual((out["verdict"], s.sims, out["full_check_use"]["used"]), ("PASS", 830, 10))
        s, _ = self.going()
        s.simulate(call(conditions=EVERY))
        for _ in range(10):
            s.suggest({"n": 1})
        with self.assertRaises(ToolError):
            s.suggest({"n": 1})
        s, _ = self.going()
        why, _, _ = run(Script(self.full()), s, llm.CostMeter(cfg.MODEL), clock=lambda: 9e3 if s.passes else 0.0, deadline=3600.0)
        self.assertEqual((why, finish(s, why)["verdict"]), ("time cap", "PASS"))
        s, _ = self.going()
        out, why, _ = self.go(s, self.full(), self.full(Rz=1.0), tokens=200_000)
        self.assertEqual((why, out["verdict"]), ("cost cap", "PASS"))

    def test_a_failed_full_check_is_counted(self):
        s, _ = self.going(lambda d, c: {**by_rz()(d, c), **({"gain_dB": 60.0} if d["Rz"] == 1.0 and c == 44 else {})})
        out, _, _ = self.go(s, self.full(Rz=2.0), self.full(Rz=1.0))
        self.assertEqual((out["full_check_use"]["used"], out["full_check_use"]["failed"], out["knobs"]["Rz"]), (2, 1, 2.0))

    def test_a_crash_after_a_pass_keeps_the_pass(self):
        for e, want in ((RuntimeError("secret detail"), "error: RuntimeError"), (KeyboardInterrupt(), "stopped by the user")):
            s, _ = self.going()
            s.suggester.suggest = mock.Mock(side_effect=e)
            out, why, _ = self.go(s, self.full(), [("surrogate_suggest", {"n": 1})])
            self.assertEqual((why, out["verdict"], out["stopped_by"]), (want, "PASS", want))
            for broken in (self.going(BAD_GAIN)[0], session()[0]):        # no PASS to save: as before
                broken.suggester.suggest = mock.Mock(side_effect=e)
                with self.assertRaises(type(e)):
                    self.go(broken, [("surrogate_suggest", {"n": 1})])
        s, _ = self.going()                                               # the API fails after the PASS
        out, why, _ = self.go(s, self.full(), fail_at=2)
        self.assertTrue(why.startswith("error"))
        self.assertEqual(out["verdict"], "PASS")

    def test_the_agent_is_told_the_goal(self):
        s, _ = self.going()
        text = system_prompt(s)
        self.assertIn("A PASS does not end the run", text)
        self.assertNotIn("The run ends by itself", text)
        self.assertIn("$2.00 for your own tokens", first_message(s))
        self.assertIn("$1.00 for your own tokens", first_message(session()[0]))
        _, _, script = self.go(s, self.full(Rz=3.0), "I stop.")
        self.assertIn("Best PASS so far: design 1, worst-case power 130.0 uW", json.loads(script.sent[2])[-1]["content"])
        self.assertNotIn("NOT FOUND", script.sent[2].split("Best PASS so far")[1])

    def test_suggestions_get_the_power_to_beat_and_the_cheapest_passes(self):
        s, _ = self.going()
        s.suggest({"n": 1})
        self.assertIsNone(s.suggester.beat)
        for rz in (5.0, 4.0, 3.0, 2.0):
            s.simulate(call(Rz=rz, conditions=EVERY))
        out = s.suggest({"n": 2})
        self.assertEqual((s.suggester.beat, [d["Rz"] for d in s.suggester.centres]), (120.0, [2.0, 3.0, 4.0]))
        self.assertEqual(out["limits_used"]["power_uW"], 120.0)
        self.assertEqual((out["candidates"][0]["pessimistic_power_uW"], out["candidates"][0]["predicted_to_beat_best_pass"]), (115.0, True))

    def test_the_script_uses_8_per_round_and_checks_the_cheapest_first(self):
        s, _ = self.going()
        why, _, _ = run(ScriptedLLM(per_round=cfg.SCRIPT_PER_ROUND, cheap_first=True), s, llm.CostMeter(cfg.MODEL, cap=float("inf")))
        self.assertEqual(why, "the script stopped")
        self.assertEqual((cfg.SCRIPT_PER_ROUND, s.rounds, len(s.designs)), (8, 10, 80))
        self.assertEqual((len(s.passes), s.full_checks), (1, 1))          # the cheapest first: the others can't beat it
        self.assertEqual(ScriptedLLM().per_round, 4)                      # the Phase 4 setting, still the default

    def test_the_free_script_is_not_stopped_by_money(self):
        for args, capped in ((["--fake", "--continue"], None), (["--fake"], 1.0), (["--paid"], 1.0),
                             (["--paid", "--continue"], 2.0)):
            s, caps = session(by_rz())[0], []
            def fake_run(llm_, session_, meter, **k):
                caps.append(meter.cap)
                session_.simulate(call(conditions=EVERY))
                return "the agent stopped", 1, 0
            with tempfile.TemporaryDirectory() as d, mock.patch.object(run_module, "OUT", d), \
                    mock.patch.object(run_module, "check_paid_allowed"), mock.patch.object(run_module, "ClaudeLLM"), \
                    mock.patch.object(run_module, "Suggester"), mock.patch.object(run_module, "Session", lambda *a, **k: s), \
                    mock.patch.object(run_module, "run", fake_run), mock.patch("builtins.print"), \
                    mock.patch.object(run_module, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)), \
                    mock.patch("sys.argv", ["run", *args]):
                run_module.main()
                (folder,) = os.listdir(d)
                self.assertEqual("_continue_" in folder, "--continue" in args)
                with open(os.path.join(d, folder, "summary.json")) as f:
                    got = json.load(f)
            self.assertEqual(caps, [capped or float("inf")])
            self.assertEqual("passes" in got, "--continue" in args)
            if args == ["--fake", "--continue"]:
                self.assertEqual((got["usd"], got["passes"][0]["usd"], got["first_pass"]["usd"]), (0.0, 0.0, 0.0))

    def test_a_paid_run_stops_at_1_dollar_or_2_with_continue(self):
        """The whole program with --paid, with and without --continue, and an LLM that never stops calling tools."""
        self.assertEqual((cfg.MAX_COST_USD, cfg.MAX_COST_CONTINUE_USD), (1.00, 2.00))
        for args in (["--paid", "--continue"], ["--paid"], ["--paid", "--model", "claude-haiku-5-5"],
                     ["--paid", "--continue", "--model", "claude-haiku-5-5"]):
            cap = 2.00 if "--continue" in args else 1.00
            s, sent = session(by_rz() if "--continue" in args else BAD_GAIN)[0], []
            class Endless(Script):
                def send(self, *a):
                    sent.append(1)
                    self.steps = [[("simulate", call(conditions=EVERY))]]
                    return super().send(*a)
            paid = Endless(tokens=90_000 if "claude-haiku-5-5" in args else 20_000, output=3000)
            with tempfile.TemporaryDirectory() as d, mock.patch.object(run_module, "OUT", d), \
                    mock.patch.object(run_module, "check_paid_allowed"), mock.patch.object(run_module, "ClaudeLLM", lambda m: paid), \
                    mock.patch.object(run_module, "Suggester"), mock.patch.object(run_module, "Session", lambda *a, **k: s), \
                    mock.patch.object(run_module, "report_columns", lambda s, b: {"designs": []}), mock.patch("builtins.print"), \
                    mock.patch("sys.argv", ["run", *args]):
                run_module.main()
                with open(os.path.join(d, os.listdir(d)[0], "summary.json")) as f:
                    got = json.load(f)
            self.assertEqual(got["stopped_by"], "cost cap", args)
            self.assertLessEqual(got["usd"], cap)
            self.assertGreater(got["usd"], cap - 0.25)                          # it was the money that stopped it
            self.assertEqual(len(sent), len(got["calls"]))
            self.assertEqual(got["verdict"], "PASS" if "--continue" in args else "NOT FOUND")

    def test_the_report_shows_margins_next_to_the_columns(self):
        s, _ = self.going(lambda d, c: {**by_rz()(d, c), "swing_V": 1.206, "gain_freq_MHz": 19.0})
        out, _, _ = self.go(s, self.full(Rz=2.0), self.full(Rz=1.0))
        rep = report_columns(s, out["best_design"], settle=lambda k, conds: [31.5] * 45)
        self.assertEqual([d["knobs"]["Rz"] for d in rep["designs"]], [1.0, 2.0])
        d = rep["designs"][0]
        self.assertEqual(list(d["margins"])[0], "swing_V")                # tightest first
        self.assertEqual((d["margins"]["swing_V"]["margin_pct"], d["settling_ns"]["worst"], d["gain_freq_MHz"]["worst"]), (0.5, 31.5, 19.0))
        text = result_text(s, rep)
        for part in ("swing_V", "+0.5%", "31.5", "19.0", "power_uW"):
            self.assertIn(part, text)
        self.assertIn("no design", result_text(s, {"designs": []}))


class TestNoSurrogate(unittest.TestCase):
    """PLAN_PHASE4.md 7.7: the agent without the surrogate_suggest tool, medium sheet only."""

    def plain(self, change=None):
        s, sim = session(change or by_rz())
        s.uses_surrogate, s.keep_going = False, True
        return s, sim

    def test_the_tool_is_gone_everywhere(self):
        s, _ = self.plain()
        self.assertEqual([t["name"] for t in schemas(False)], ["simulate", "check_spec", "get_history"])
        self.assertEqual(len(schemas()), 4)
        with self.assertRaises(ToolError):
            s.call("surrogate_suggest", {"n": 1})
        self.assertNotIn("surrogate_rounds", s.left())
        script = Script([("surrogate_suggest", {"n": 1})], [("simulate", call(conditions=EVERY))])
        why, _, _ = run(script, s, llm.CostMeter(cfg.MODEL))
        self.assertEqual((why, s.rounds, len(s.passes)), ("the agent stopped", 0, 1))
        self.assertIn("unknown tool", json.loads(script.sent[1])[-1]["content"][0]["content"])
        self.assertNotIn("surrogate_suggest", json.dumps(schemas(False)))

    def test_the_prompt_has_no_surrogate_tool_but_keeps_everything_else(self):
        s, _ = self.plain()
        with_tool, _ = session()
        with_tool.keep_going = True
        for going in (True, False):
            s.keep_going = with_tool.keep_going = going
            text, full = system_prompt(s), system_prompt(with_tool)
            self.assertNotIn("surrogate_suggest", text)
            self.assertNotIn("surrogate rounds", text)
            self.assertIn("There is no surrogate tool", text)
            same = [l for l in full.splitlines() if "surrogate" not in l and "Predictions" not in l and "(1)" not in l]
            for line in same:                                     # nothing else was changed
                self.assertIn(line, text)
        self.assertNotIn("surrogate", first_message(s).split("Evidence needed")[1])
        self.assertNotIn("surrogate rounds", nudge(s))

    def test_cannot_meet_needs_20_designs_and_the_final_test_only(self):
        s, _ = TestCannotMeet().evidence(20, 0, uses_surrogate=False)
        s.keep_going = True
        self.assertEqual(finish(s, "the agent stopped")["verdict"], "CANNOT MEET")

    def test_the_option_is_medium_and_continue_only(self):
        self.assertTrue(parse(["--fake", "--continue", "--no-surrogate"]).no_surrogate)
        self.assertFalse(parse(["--fake", "--continue"]).no_surrogate)
        for bad in (["--fake", "--no-surrogate"], ["--fake", "--continue", "--no-surrogate", "--sheet", "easy"]):
            with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
                parse(bad)

    def test_the_whole_program_with_the_stand_in(self):
        s, caps, made = self.plain()[0], [], []
        def build(*a, **k):
            made.append(k)
            return s
        with tempfile.TemporaryDirectory() as d, mock.patch.object(run_module, "OUT", d), \
                mock.patch.object(run_module, "Suggester"), mock.patch.object(run_module, "Session", build), \
                mock.patch("builtins.print"), \
                mock.patch.object(run_module, "report_columns", lambda s, b: report_columns(s, b, settle=lambda k, c: [30.0] * 45)), \
                mock.patch("sys.argv", ["run", "--fake", "--continue", "--no-surrogate", "--seed", "61"]):
            run_module.main()
            (folder,) = os.listdir(d)
            with open(os.path.join(d, folder, "summary.json")) as f:
                got = json.load(f)
        self.assertEqual(made, [{"uses_surrogate": False}])
        self.assertIn("_continue_nosurrogate_", folder)
        self.assertEqual((got["method"], got["rounds"], got["verdict"]), ("agent without surrogate tool", 0, "PASS"))
        self.assertGreater(len(got["passes"]), 0)

    def test_the_stand_in_makes_its_own_designs(self):
        fake = ScriptedLLM(per_round=8, own=True, rounds=2)
        first = fake._next([{"role": "user", "content": "start"}])
        self.assertEqual((len(first), {n for n, _ in first}), (8, {"simulate"}))
        self.assertTrue(all(suggest.dv.reject_reason({k: a[k] for k in KNOBS}) is None for _, a in first))
        fake._next([{"role": "user", "content": "start"}])
        self.assertEqual(fake._next([{"role": "user", "content": "start"}]), [])     # its rounds are used up


class StubModel:
    """GPs that always predict GOOD; CMRR is set by the test."""

    def __init__(self, cmrr=65.0):
        val = {**GOOD, "cmrr_dB": cmrr}
        mk = lambda v: types.SimpleNamespace(predict=lambda X, return_std=False: (
            np.full(len(X), v), np.full(len(X), 0.5)) if return_std else np.full(len(X), v))
        self.gps = {k: mk(np.log10(v) if suggest.TARGETS[k] == "log" else v) for k, v in val.items()}

    def saturated(self, X):
        return np.ones(len(X))


class TestSuggester(unittest.TestCase):
    def test_predicted_limits_include_the_margins(self):
        s = suggest.Suggester("medium", StubModel(), n=200, n_second=50)
        self.assertEqual({l["key"]: l["limit"] for l in s.limits if l["key"] in ("pm_deg", "cmrr_dB", "psrr_dB")},
                         {"pm_deg": 62.5, "cmrr_dB": 64.2, "psrr_dB": 54.3})
        self.assertLess(suggest.Suggester("medium", StubModel(64.0), n=200, n_second=50).suggest(1)[0]["score"], 0)
        self.assertGreater(s.suggest(1)[0]["score"], 0)

    def test_the_optimistic_search_uses_the_plain_sheet_limits(self):
        s = suggest.Suggester("medium", StubModel(), n=200, n_second=50)
        seen = []
        real = s.margins
        s.margins = lambda d, c, limits, k_sd=0.0: seen.append((limits, k_sd, list(c))) or real(d, c, limits, k_sd)
        s.optimistic(5, pool_size=50)
        sheet = load_spec("medium")["limits"]
        self.assertEqual({l["key"]: l["limit"] for l in sheet}["pm_deg"], 60.0)
        self.assertTrue(seen and all((l, k, c) == (sheet, 2.0, HARD) for l, k, c in seen))

    def test_the_final_5_are_new_and_apart(self):
        s = suggest.Suggester("medium", StubModel(40.0), n=200, n_second=50)       # CMRR hopeless
        tried = [KNOB] + s._random(40, np.zeros(12), np.ones(12))
        top, out = s.optimistic(5, tried, tried[:3], pool_size=100)
        self.assertLess(top, 0)
        self.assertEqual(len(out), 5)
        U = suggest.dv.coords([p["sizes"] for p in out] + tried)
        d = np.linalg.norm(U[:5, None] - U[None], axis=2)
        d[np.arange(5), np.arange(5)] = 9
        self.assertGreaterEqual(d.min(), 0.05)
        for p in out:
            self.assertIsNone(suggest.dv.reject_reason(p["sizes"]))

    def test_after_a_pass_the_lowest_pessimistic_power_comes_first(self):
        class Power:
            """Mean power falls with Itail; the sd is large for small Cc, so the order by mean is different."""
            def predict(self, X, return_std=False):
                d = s.rows
                mu = np.log10(60 + 3 * d["Itail"])
                return (mu, np.where(d["Cc"] < 1.0, 0.3, 0.01)) if return_std else mu
        s = suggest.Suggester("medium", StubModel(), n=300, n_second=100)
        s.model.gps["power_uW"] = Power()
        real = suggest.rows_of
        def rows_of(designs, conds):
            s.rows = {k: np.repeat([x[k] for x in designs], len(conds)) for k in KNOBS}
            return real(designs, conds)
        with mock.patch.object(suggest, "rows_of", rows_of):
            out = s.suggest(8, tried=[KNOB], best=[KNOB], beat=150.0)
            p = [x["pessimistic_power"] for x in out]
            self.assertEqual(p, sorted(p))
            for x in out:
                d = x["sizes"]
                self.assertTrue(x["beats_best_pass"] and x["score"] >= 0)
                self.assertAlmostEqual(x["pessimistic_power"], (60 + 3 * d["Itail"]) * 10 ** (0.3 if d["Cc"] < 1 else 0.01), places=3)
            self.assertFalse(any(x["beats_best_pass"] for x in s.suggest(3, best=[KNOB], beat=40.0)))      # nothing can
            s.model.gps["cmrr_dB"] = StubModel(62.0).gps["cmrr_dB"]       # above the sheet, below the limit with margin
            self.assertFalse(any(x["beats_best_pass"] for x in s.suggest(3, best=[KNOB], beat=150.0)))

    def test_candidates_are_buildable_distinct_and_inside_the_bounds(self):
        s = suggest.Suggester("medium", StubModel(), n=300, n_second=100)
        lo, hi = {**{k: suggest.BOX[k][0] for k in KNOBS}, "Itail": 10.0}, {**{k: suggest.BOX[k][1] for k in KNOBS}, "Itail": 20.0}
        out = s.suggest(8, tried=[KNOB], best=[KNOB], low=lo, high=hi)
        self.assertEqual(len(out), 8)
        U = suggest.dv.coords([KNOB] + [p["sizes"] for p in out])
        d = np.linalg.norm(U[:, None] - U[None], axis=2)[np.triu_indices(9, 1)]
        self.assertGreaterEqual(d.min(), suggest.MIN_DIST)
        for p in out:
            self.assertTrue(10 <= p["sizes"]["Itail"] <= 20)
            self.assertIsNone(suggest.dv.reject_reason(p["sizes"]))
            self.assertEqual(p["sizes"], suggest.tidy(p["sizes"]))


class TestReportColumns(unittest.TestCase):
    """Gain x frequency and settling time: measured after the verdict, seen by no method."""
    GF = staticmethod(lambda s, c: {"gain_freq_MHz": 25.0 - 0.1 * c})

    def passed(self, change=None):
        s, sim = session(change or self.GF)
        s.simulate(call(conditions=EVERY))
        return s, finish(s, "pass")

    def test_worst_is_lowest_gain_freq_and_highest_settling(self):
        s, out = self.passed()
        rep = report_columns(s, out["best_design"], settle=lambda k, conds: [30.0 + (i == 7) for i, _ in enumerate(conds)])
        d = rep["designs"][0]
        self.assertEqual(d["gain_freq_MHz"], {"worst": 20.6, "at": 44, "measured": "45 of 45"})
        self.assertEqual(d["settling_ns"], {"worst": 31.0, "at": 7, "measured": "45 of 45"})
        self.assertEqual((rep["pass_designs"], rep["report_sims"], d["reported"], d["verdict"]), (1, 45, True, "PASS"))

    def test_a_missing_condition_is_never_hidden(self):
        s, out = self.passed(lambda s, c: {"gain_freq_MHz": np.nan if c == 3 else 25.0})
        d = report_columns(s, out["best_design"], settle=lambda k, conds: [np.nan] + [30.0] * 44)["designs"][0]
        for k in ("gain_freq_MHz", "settling_ns"):
            self.assertEqual(d[k], {"worst": None, "at": None, "measured": "44 of 45"})

    def test_verdict_and_counters_do_not_depend_on_settling(self):
        def crash(k, conds):
            raise OSError("ngspice is gone")
        for settle in (lambda k, conds: [30.0] * len(conds), lambda k, conds: [np.nan] * len(conds), crash):
            s, out = self.passed()
            before = (json.dumps(out), s.sims, s.full_checks, json.dumps(s.report(1)["verdict"]), s.left())
            rep = report_columns(s, out["best_design"], settle=settle)
            self.assertEqual(before, (json.dumps(out), s.sims, s.full_checks, json.dumps(s.report(1)["verdict"]), s.left()))
            json.dumps(rep, allow_nan=False)
        self.assertEqual((rep["designs"][0]["settling_error"], rep["designs"][0]["settling_ns"]["measured"]), ("OSError", "0 of 45"))

    def test_every_pass_at_most_8_lowest_power_first_and_the_reported_one(self):
        s, _ = session(lambda k, c: {"power_uW": 100.0 + 10 * k["Rz"]}, sheet="easy")
        for rz in (9, 8, 7, 6, 5, 4, 3, 2, 1, 0):
            s.simulate(call(Rz=float(rz), conditions=s.every))
        rep = report_columns(s, 1, settle=lambda k, conds: [30.0])
        self.assertEqual([d["knobs"]["Rz"] for d in rep["designs"]], [9, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual((rep["pass_designs"], rep["report_sims"]), (10, 8))

    def test_without_a_pass_only_the_reported_design_marked_as_failing(self):
        s, _ = session(BAD_GAIN)
        s.simulate(call())
        out = finish(s, "the agent stopped")
        rep = report_columns(s, out["best_design"], settle=lambda k, conds: [30.0] * 45)
        self.assertEqual([(d["verdict"], d["reported"]) for d in rep["designs"]], [("FAIL", True)])
        s, _ = session()                                                # nothing simulated
        self.assertEqual(report_columns(s, None, settle=None)["designs"], [])

    def run_main(self, d, columns):
        """A whole run of the program with fake simulations; columns replaces report_columns. -> summary"""
        s, _ = session(self.GF)
        with mock.patch.object(run_module, "OUT", d), mock.patch.object(run_module, "Suggester", lambda *a, **k: None), \
             mock.patch.object(run_module, "Session", lambda *a, **k: s), mock.patch("builtins.print"), \
             mock.patch.object(run_module, "report_columns", columns), mock.patch("sys.argv", ["run", "--fake", "--seed", "3"]):
            run_module.main()

    def test_ctrl_c_while_settling_keeps_the_summary(self):
        real = report_columns
        for stop in (KeyboardInterrupt, RuntimeError):
            with tempfile.TemporaryDirectory() as d:
                def stopped(s, best):
                    def settle(k, conds):
                        raise KeyboardInterrupt
                    if stop is KeyboardInterrupt:
                        return real(s, best, settle=settle)              # Ctrl-C inside the measurement
                    raise stop("unexpected")
                with self.assertRaises(stop):
                    self.run_main(d, stopped)
                (folder,) = os.listdir(d)
                self.assertEqual(sorted(os.listdir(os.path.join(d, folder))), ["log.jsonl", "summary.json"])
                with open(os.path.join(d, folder, "summary.json")) as f:
                    got = json.load(f)
                self.assertEqual((got["verdict"], got["conditions"], got["seed"], got["report_columns"]), ("PASS", 45, 3, "pending"))

    def test_the_summary_is_completed_and_nothing_else_changes(self):
        seen = {}
        with tempfile.TemporaryDirectory() as d:
            def columns(s, best):
                (folder,) = os.listdir(d)
                with open(os.path.join(d, folder, "summary.json")) as f:
                    seen.update(json.load(f))                            # what is on disk while settling runs
                return report_columns(s, best, settle=lambda k, conds: [30.0] * len(conds))
            self.run_main(d, columns)
            (folder,) = os.listdir(d)
            with open(os.path.join(d, folder, "summary.json")) as f:
                got = json.load(f)
        self.assertEqual(seen.pop("report_columns"), "pending")
        self.assertEqual(got.pop("report_columns")["designs"][0]["settling_ns"]["worst"], 30.0)
        self.assertEqual(seen, got)

    def test_ctrl_c_while_writing_leaves_the_old_summary(self):
        with tempfile.TemporaryDirectory() as d:
            run_module.write_summary(d, {"report_columns": "pending"})
            with mock.patch.object(run_module.json, "dump", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                run_module.write_summary(d, {"report_columns": {}})
            with open(os.path.join(d, "summary.json")) as f:
                self.assertEqual(json.load(f), {"report_columns": "pending"})

    def test_no_method_sees_them(self):
        s, _ = session(lambda k, c: {**self.GF(k, c), "gain_dB": 50.0})
        s.simulate(call(conditions=EVERY))
        replies = [s.simulate(call(Rz=1.0, conditions=EVERY)), s.check({"design_id": 1}), s.suggest({"n": 2}), s.history({"n": 5})]
        seen = json.dumps(replies) + SYSTEM + first_message(s) + json.dumps(schemas())
        for word in ("gain_freq", "settl"):
            self.assertNotIn(word, seen.lower())


if __name__ == "__main__":
    unittest.main()
