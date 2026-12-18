"""Backward-compatible entry point. The testbench now lives in sim/ngspice_sim.py.

`simulate(X)` here is the old interface: rows of [W_in, L, Itail, W6, Cc] at tt/27C/1.8V
-> N x 4 array [gain_dB, log10_GBW, PM_deg, power_uW]. surrogate_sizing_ngspice.py uses it.
"""
from sim.ngspice_sim import simulate_legacy as simulate  # noqa: F401
