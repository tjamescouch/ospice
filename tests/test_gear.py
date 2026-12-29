"""`.option method=gear` on stiff switching converters (PLAN.md 2.2), on both engines."""
from __future__ import annotations

import numpy as np
import pytest

import ngspice_oracle
import ospice
from test_ngspice import browser_engine, python_engine

# Both run in discontinuous conduction. When the diode stops, the inductor is left driving a node
# with no capacitance, and the trapezoidal rule flips its voltage from step to step forever.
COMMON = """.model SWN NMOS(VTO=2 KP=5)
.model DX D(IS=1e-9 N=1.05)
.options method={method}
.op
.tran 50e-9 100e-6
.end
"""
CONVERTERS = {
    "boost": """* boost converter, 5 V in
Vin in 0 DC 5
Vg g 0 PULSE(0 10 1e-6 20e-9 20e-9 3e-6 10e-6)
L1 in sw 10e-6
M1 sw g 0 0 SWN W=1 L=1
D1 sw out DX
C1 out 0 4.7e-6
R1 out 0 100
""" + COMMON,
    "flyback": """* flyback converter with an RCD clamp, 24 V in
Vin in 0 DC 24
Vg g 0 PULSE(0 10 1e-6 20e-9 20e-9 3e-6 10e-6)
L1 in sw 40e-6
L2 0 sec 10e-6
K1 L1 L2 0.98
M1 sw g 0 0 SWN W=1 L=1
Dc sw cl DX
Cc cl 0 100e-9
Rc cl in 2e3
D1 sec out DX
C1 out 0 10e-6
R1 out 0 20
""" + COMMON,
}


def ringing(v: np.ndarray) -> float:
    """The largest zig-zag that lasts: smallest swing within five samples in a row that alternate."""
    d = np.diff(v)
    swing = np.minimum(np.abs(d[:-1]), np.abs(d[1:])) * (d[:-1] * d[1:] < 0)
    return float(np.max(np.min(np.lib.stride_tricks.sliding_window_view(swing, 4), axis=1)))


@pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])
@pytest.mark.parametrize("name", CONVERTERS)
def test_gear_stops_the_ringing_and_matches_ngspice(name, engine):
    _, trap = engine(CONVERTERS[name].format(method="trap"))["tran"]
    deck = CONVERTERS[name].format(method="gear")
    t, gear = engine(deck)["tran"]
    ref = ngspice_oracle.run(deck, vt=ospice.VT_NOM)["tran"]
    print(f"{name}: v(sw) rings {ringing(trap['v(sw)']):.3g} V under trap, {ringing(gear['v(sw)']):.3g} V under gear")
    assert ringing(trap["v(sw)"]) > 1.0             # otherwise the deck shows nothing
    assert ringing(gear["v(sw)"]) < 1e-3
    for k in ("v(out)", "i(l1)"):
        r = np.interp(t, ref["time"], ref[k])
        assert np.max(np.abs(gear[k] - r)) < 5e-3 * np.max(np.abs(r)), k
