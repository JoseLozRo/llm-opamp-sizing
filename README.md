# Can an LLM size an op-amp?

I wanted to explore how AI works and how to apply it to my studies in analog design. So I built an agent: Claude Sonnet 5.5 (`claude-sonnet-5-5`), a large language model (LLM), picks the transistor sizes of an op-amp, a circuit simulator (ngspice) tests them, and Claude uses the results to choose the next sizes. Then I compared it with other ways of doing the same job.

The circuit is a two-stage op-amp in SKY130, an open 130 nm chip process. The goal is to meet every spec with as little power as possible.

## Results

On the main spec sheet, called medium, a design has to meet 8 specs: gain, bandwidth, phase margin, slew rate, output swing, CMRR, PSRR and power. It has to meet them at all 45 combinations of 5 process corners, 3 temperatures and 3 supply voltages. Only then does it count as a PASS. Power is always the worst of the 45.

| Method | PASS | Median power (uW) | Average simulations | Offline simulations used |
|---|---|---|---|---|
| Bayesian optimization (SCBO), added later | 5 of 5 | 81.1 | 830 | none |
| Surrogate script (no LLM) | 5 of 5 | 90.9 | 793 | 14,860 + 1,350 |
| Agent (Claude + surrogate) | 5 of 5 | 92.6 | 285 | 14,860 + 1,350 |
| Agent without the surrogate | 5 of 5 | 96.9 | 356 | none |
| Random search | 0 of 5 | - | 830 | none |
| Textbook gm/ID recipe | 0 of 1 | - | 45 | none |

One simulation is one ngspice run at one of the 45 conditions, and a run could use up to 830. The surrogate is a model I trained on earlier simulations, so it can guess a result without running ngspice. "Offline simulations" is what that cost once, before any run: 14,860 for the model and 1,350 to check it. The recipe has no randomness, so it ran once.

"None" means the method got no surrogate data or predictions while it searched. If a run ends without a PASS but with enough evidence, my program makes a final test with the surrogate, to choose between NOT FOUND and CANNOT MEET. It can never give a PASS. On medium this only happened after the 5 random search runs had ended.

There are also two other kinds of sheet. I only ran the agent without the surrogate on medium, so it has no easy results. The easy sheet has 4 specs at a single condition. There the script had the lowest median, 51.9 uW, followed by Bayesian optimization at 56.8, the agent with the surrogate at 60.8 and random search at 174.0, which is the median of its 4 passing runs out of 5. The recipe's single run gave 111.9 uW. On this easy sheet, the script ended lower than Bayesian optimization in 3 of 5 seeds.

The two impossible sheets ask for things this circuit can't do, such as 200 MHz with less than 50 uW, to see if a method admits it. For the bandwidth sheet, the usual hand formula needs about 190 uW to reach 200 MHz, even with the smallest capacitor allowed. A large resistor can stretch the measured bandwidth, but even counting that, the circuit falls about 4 times short. The other sheet asks for a slew rate of 40 V/us with less than 40 uW, but moving the 2 pF load that fast takes 80 uA in the output stage all the time, which is already about 137 uW at the lowest supply. Both calculations are in [DETAILS.md](DETAILS.md#hand-calculations-for-the-two-impossible-sheets). No method claimed a PASS. The agent with the surrogate, the script, random search and Bayesian optimization all ended with CANNOT MEET in 5 of 5 runs on both sheets. The recipe ended with NOT FOUND, which means it didn't gather enough evidence to say more.

## What the medium runs show

![Best power so far against simulations used on the medium sheet](analysis/medium_power.png)

Random search and the textbook recipe aren't in the chart, because they had no PASS on medium.

Both agents lead early. After 200 simulations the agent with the surrogate has a median of 114.0 uW, but it had help from the offline simulations. The agent without the surrogate used none, and its median is 138.5 uW. Bayesian optimization, a method that learns from each simulation which design to try next, has no PASS yet at that point, so both agents lead it in 5 of 5 seeds.

Bayesian optimization ends lowest. Its final power was lower in 4 of 5 seeds against the agent with the surrogate, against the agent without it, and against the script.

Both agents, with and without the surrogate, stopped by themselves after 220 to 395 simulations, even though their instructions said that unused budget has no value. So the final numbers compare runs of different lengths.

I was surprised that a simple script with my trained surrogate could keep up with a well-known model like Claude. It ended slightly lower in power than the agent with the surrogate, but it used almost 3 times as many simulations. Both used the same offline simulations.

I was OK with Bayesian optimization beating my agent on power, since my end goal is to make a model in PyTorch, and that inspired me to do it. The Bayesian optimization here already runs on PyTorch, through a library called BoTorch.

## How it works

```mermaid
flowchart LR
    S[Spec sheet] --> A[Agent: Claude]
    A <-->|asks for ideas| M[Surrogate: quick predictions]
    A -->|sizes to try| N[ngspice: real simulation]
    N --> C[Checker: compares with every spec]
    C -->|misses, or could use less power| A
    C -->|meets all specs at all 45 conditions| P[PASS]
```

The diagram shows the agent with the surrogate. The agent without it works the same way, but can't ask for ideas. Either one chooses 12 numbers, such as currents, transistor lengths, a capacitor and a resistor. Each design first runs at the 5 hardest conditions, and only the ones that survive run at the other 40. After a PASS, both agents keep going and try to lower the power. From then on, a design gets 2 extra power checks before the full check, at the 2 conditions outside those 5 where power is usually highest. If it can't beat the best PASS there, the full check is skipped.

The surrogate only suggests. Neither agent can declare a PASS: a separate program reads the ngspice results and writes the verdict.

## How I kept it fair

I locked the code before the first benchmark run. Every run stored a fingerprint of the shared simulator, checker and benchmark code, and it is the same in all 89 runs: 69 from the first benchmark and 20 from Bayesian optimization. Bayesian optimization has its own code on top of that, with its own lock. Every method used the same simulator, checker and simulation limits. The methods with randomness used the same 5 seeds, 51 to 55. A seed fixes the random choices in my own code, but not Claude's answers, so an agent run can't be repeated exactly. For each method, 5 seeds means 5 separate tries.

Bayesian optimization is the exception, because I added it after the first lock. Its main settings were locked on December 22, when I had already seen some results of the other methods. Its last bug fix, its own lock and its final runs came after I had seen all 69 of the other runs. I didn't pick any setting because of a result, but I had seen some of them, so it wasn't a blind test.

Three more things to know. The 5 hardest conditions and the 2 extra power checks were picked using 5,085 of the stored simulations, and every method benefits from that, even the ones marked "none" in the table. The allowed ranges for the 12 numbers were also widened after an early batch of simulations, and every method uses the same ranges. And the textbook recipe was written by Claude Code, which had already seen results of this circuit. I approved it before it was ever simulated.

## What went wrong and what I learned

**The slew error.** What frustrated me most was the slew error that caused me to redo thousands of simulations. Slew rate is how fast the output can move. My testbench took the steepest point of the step, and a large resistor in the circuit can make the output jump at the start, so some designs looked faster than they were. I changed it to the average slope over the middle of the step, and 11,845 simulations had to be measured again. In the training data, the number of results above the 10 V/us limit fell from 2,954 to 2,263.

**The agent that gave up too early.** In an early test, the agent with the surrogate said that two impossible sheets could not be met after simulating only 1 design on one and 2 on the other. It was the right answer with very little evidence. The rule became stricter before the benchmark: at least 20 different designs, and then a final test where the program tries 5 more by itself. In the benchmark, the agent with the surrogate tried 20 to 23 designs on each impossible sheet.

**The designs that should have passed.** After the benchmark I checked how often the surrogate was wrong about its own suggestions. This was exploratory, meaning I hadn't planned it before the runs. Of 623 designs it predicted would pass, at least 21% failed in ngspice. It could be up to 57%, because another 220 passed every condition they ran at but never got the full check at all 45. The surrogate's errors got smaller during a run for most specs, but the share of wrong passes showed no clear trend. A likely reason is that its later suggestions sit very close to the limits, where a small error is enough to fail. That is why only ngspice decides a PASS here.

## Limits

This is one circuit, at schematic level only. There is no layout, so the extra resistance and capacitance of real wires are missing. 5 seeds are too few to say that one method is better in general, only what happened in these runs.

The bandwidth spec also has a weak spot. It is measured where the gain falls to 1, and a large resistor can stretch that number without making the amplifier faster. A stricter measurement is gain times frequency, taken where the gain is still 10. With it, 2 of the 20 medium PASS runs fall below 20 MHz: the agent with the surrogate on seed 55 (19.95 MHz) and Bayesian optimization on seed 51 (18.1 MHz).

## What I'd do differently

I'd be more ambitious: more circuits, my own trained model, and a real layout instead of stopping at the schematic.

## How to run it

The results are stored here, so you can rebuild the big table without a simulator:

```bash
python3 -m analysis.combined_table     # all 89 runs, only needs Python
python3 -m analysis.medium_chart       # the chart above, needs matplotlib
```

To run new designs you need ngspice, numpy, scipy, scikit-learn and the SKY130 models. [SETUP.md](SETUP.md) explains how to get the models. The surrogate's data and model file aren't stored here, so they have to be made again first, even for random search, because every run records the model file's fingerprint when it starts. The steps are in [PLAN_PHASE4.md](PLAN_PHASE4.md), section 4. I haven't tested that full rebuild from a fresh copy.

```bash
python3 -m bench.random12 --sheet easy --seed 1                  # random search, free
python3 -m agent.run --sheet medium --seed 1 --paid --continue   # the agent with the surrogate, needs the anthropic package and an API key
```

On medium, the 5 runs of the agent with the surrogate cost $0.19 to $0.31 each, and the 5 without it $0.26 to $0.43. The command for the scripted (no LLM) version is at the top of `agent/run.py`. Some result folders have "fake" in their name: [results/README.md](results/README.md) explains why, and that their simulations are real.

To read more: [all 89 runs](analysis/combined_table.md), [the surrogate check](analysis/surrogate_accuracy.md), [details of the earlier phases](DETAILS.md), and the plans for [the agent](PLAN_PHASE4.md) and [Bayesian optimization](PLAN_BO.md).

A note on rounding: the exact median of the agent with the surrogate on medium is 92.55158 uW, so I write 92.6. [results/phase5/table.md](results/phase5/table.md) shows 92.5 because it rounds twice.

A note on the history: before publishing, I removed some personal notes and home folder paths from the git history, which changed the commit IDs. The commit IDs in the run records are the original ones. [HISTORY.md](HISTORY.md) lists each one next to its new ID.

## Who wrote the code

The code was written with Claude Code. I decided what to build and what counted as a pass, approved the changes before they went in, and ran the benchmark myself. I also used other AI chats (Claude and Gemini) to review plans, code and results.
