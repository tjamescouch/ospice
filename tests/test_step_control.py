"""Truncation-error step control in .tran (PLAN.md 2.1), on both engines."""
from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

import equations
import ospice

V, TD, EDGE, WIDTH, PERIOD, STOP = 5.0, 1e-6, 10e-9, 1e-6, 100e-6, 1e-3
R, C = 1e3, 100e-12


def tran_python(text: str) -> dict:
    r = ospice.simulate(text)["tran"]
    return dict(time=r["time"], out=r["traces"]["v(out)"], steps=r["steps"])


def tran_browser(text: str) -> dict:
    js = ("import {simulate} from './viewer/spice.mjs'; import fs from 'node:fs';"
          "const r = simulate(fs.readFileSync(0, 'utf8')).tran;"
          "process.stdout.write(JSON.stringify({time: Array.from(r.time), out: Array.from(r.traces['v(out)']), steps: r.steps}))")
    p = subprocess.run(["node", "--input-type=module", "-e", js], input=text, text=True, capture_output=True, cwd=str(ospice.HERE), check=True)
    r = json.loads(p.stdout)
    return dict(time=np.array(r["time"]), out=np.array(r["out"]), steps=r["steps"])


def exact(t: np.ndarray) -> np.ndarray:
    """RC response to the pulse train: a sum of responses to unit ramps, one per corner."""
    tau, y = R * C, np.zeros_like(t)
    for k in range(int(STOP / PERIOD) + 1):
        for at, slope in ((0.0, 1), (EDGE, -1), (EDGE + WIDTH, -1), (2 * EDGE + WIDTH, 1)):
            s = np.maximum(0.0, t - (TD + k * PERIOD + at))
            y += slope * V / EDGE * (s + tau * np.expm1(-s / tau))
    return y


def pulse_train(tstep: float, fixed: bool) -> str:
    return "\n".join(["* sparse pulse train into an RC", f"V1 in 0 PULSE(0 {V} {TD} {EDGE} {EDGE} {WIDTH} {PERIOD})", f"R1 in out {R}", f"C1 out 0 {C}",
                      *([".option step=fixed"] if fixed else []), f".tran {tstep} {STOP}", ".end"])


@pytest.mark.parametrize("engine", [tran_python, tran_browser])
def test_sparse_pulse_train_takes_a_quarter_of_the_steps_at_equal_accuracy(engine):
    def run(tstep, fixed):
        r = engine(pulse_train(tstep, fixed))
        return r["steps"], float(np.max(np.abs(r["out"] - exact(r["time"]))))

    steps, err = run(100e-9, False)
    fixed_steps, fixed_err = run(100e-9, True)
    print(f"adaptive {steps} steps, error {err:.2e} V; fixed {fixed_steps} steps, error {fixed_err:.2e} V")
    assert err < 1e-3 * V
    # Four times the steps, or more, and the fixed step is still the less accurate of the two.
    assert fixed_steps >= 4 * steps and fixed_err > err


def test_newton_stops_where_rounding_does(monkeypatch):
    """150 uF at a step of 40 ps is 7e6 S, which makes 2e-9 A of the rounding of 5 V: no iteration gets below that."""
    solves, evaluate, solve = [0], equations.Equations.evaluate, ospice.MNACircuit._solve
    monkeypatch.setattr(equations.Equations, "evaluate", lambda self, *a: solves.append(solves.pop() + 1) or evaluate(self, *a))
    monkeypatch.setattr(ospice.MNACircuit, "_solve", lambda self, *a: solves.append(0) or solve(self, *a))
    r = ospice.simulate("* a switched converter\nV1 a 0 28\nVc c 0 PULSE(0 5 0 10n 10n .95u 5u)\nS1 a s c 0 SM\n.model SM SW(RON=.05 ROFF=1MEG VT=2.5 VH=.1)\nD1 0 s DM\n.model DM D(IS=2e-6 N=1.05 RS=.015 CJO=300p)\n"
                        "L1 s o 22u\nC1 o e 150u IC=5\nR1 e 0 5m\nR2 o 0 1.667\n.tran 10n 20u 0 10n uic\n.end")["tran"]
    assert r["worst_kcl"] > 1e-9            # it does get into that
    assert max(solves) <= ospice.PREDICTED_ITERATIONS and np.mean(solves) < 10, (max(solves), np.mean(solves))
