"""The digital buck as difference equations, one step per clock. Shares no code with ospice, sel2rtl or owaveform.

The power stage is linear between switchings: an on-resistance while the gate is on, a constant drop while the diode
conducts, and nothing while the inductor is empty. Each clock multiplies [i_L, v_C] by a matrix.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import expm

VIN, L, C, ESR, RLOAD = 12.0, 22e-6, 47e-6, 10e-3, 3.3
R_ON = 1 / (2 * (12 - 1.5))         # KP (VSG - |VTO|)
V_D = 1.05 * 0.025864 * math.log(1.5 / 1e-7)      # the diode at 1.5 A
CLOCK, N = 1 / 25.6e6, 256


def _step(r_series: float, v_series: float, load: float):
    """x' = A x + b over one clock, exactly."""
    g = RLOAD / (RLOAD + ESR)       # v_out = g (v_C + ESR (i_L - load))
    a = np.array([[-(r_series + g * ESR) / L, -g / L], [g / C, -1 / (C * (RLOAD + ESR))]])
    b = np.array([(v_series + g * ESR * load) / L, -g * load / C])
    m = expm(np.block([[a, b[:, None]], [np.zeros((1, 3))]]) * CLOCK)
    return m[:2, :2].tolist(), m[:2, 2].tolist()


def run(periods: int, load_at: float) -> dict:
    """The output voltage at every clock, and the duty of every period."""
    g, i, v = RLOAD / (RLOAD + ESR), 0.0, 0.0
    steps = {(on, load): _step(R_ON if on else 0.0, VIN if on else -V_D, load) for on in (True, False) for load in (0.0, 1.0)}
    empty = math.exp(-CLOCK / (C * (RLOAD + ESR)))
    r = integ = last = duty = 0.0
    out, duties, clock = [], [], 0
    for period in range(periods):
        load = 1.0 if clock * CLOCK >= load_at else 0.0
        vout = g * (v + ESR * (i - load))
        if period:                  # the converter reads as the ramp restarts
            e = r - math.floor(min(max(vout, 0), 3.999) * 256) / 256
            duty = min(max(integ + 0.1 * e + 0.5 * (e - last), 0), 0.9)
            integ, last, r = min(max(integ + 0.03 * e, 0), 0.9), e, min(r + 0.03, 3.3)
        duties.append(duty)
        on_for = math.ceil(duty * N)
        for k in range(N):
            load = 1.0 if clock * CLOCK >= load_at else 0.0
            on = 1 <= k < 1 + on_for                 # the gate is a register: one clock late
            if on or i > 0:
                m, b = steps[on, load]
                i, v = m[0][0] * i + m[0][1] * v + b[0], m[1][0] * i + m[1][1] * v + b[1]
                if i < 0 and not on:
                    i = 0.0
            else:
                v = v * empty - load * RLOAD * (1 - empty)
            clock += 1
            out.append(g * (v + ESR * (i - load)))
    return {"v": np.array(out), "duty": np.array(duties)}
