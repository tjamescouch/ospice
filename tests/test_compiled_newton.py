"""Long transients solve each step in one compiled call: it has to do what the loop does, for every device."""
import numpy as np
import ospice
import pytest

DEVICES = {
    "diode": "V1 a 0 SIN(0 5 1k)\nR1 a b 100\nD1 b c DX\nR2 c 0 1k\nC1 c 0 1u\n.model DX D(IS=1e-14 RS=1 CJO=20p TT=5n BV=30)",
    "bjt": "VCC vcc 0 12\nV1 in 0 SIN(0.7 0.02 1k)\nRC vcc c 4.7k\nQ1 c in e QX\nRE e 0 100\nC1 c 0 1n\n.model QX NPN(BF=150 VAF=80 CJE=10p CJC=5p TF=0.4n CJS=2p)",
    "mosfet": "VDD vdd 0 5\nV1 in 0 PULSE(0 5 0 50u 50u 200u 500u)\nRD vdd d 10k\nM1 d in 0 0 MX W=20u L=2u AD=100p AS=100p\nC1 d 0 1n\n"
              ".model MX NMOS(LEVEL=1 VTO=1 KP=50u TOX=40n CJ=3e-4 CGSO=2e-10 CGDO=2e-10)",
    "jfet": "VDD vdd 0 12\nV1 in 0 SIN(-1 0.5 1k)\nRD vdd d 2k\nJ1 d in 0 JX\nC1 d 0 10n\n.model JX NJF(VTO=-3 BETA=1m LAMBDA=0.01 CGS=5p CGD=2p)",
    "coils and a switch": "V1 a 0 SIN(0 5 1k)\nRS a p 1\nL1 p 0 1m\nL2 b 0 4m\nK1 L1 L2 0.99\nD1 b c DX\nS1 c d c 0 SX\nR1 d 0 100\nC1 c 0 1u\nR2 c 0 10k\n"
                          ".model DX D(IS=1e-14)\n.model SX SW(VT=3 VH=0.5 RON=1 ROFF=1meg)",
}


@pytest.mark.parametrize("what", DEVICES)
def test_compiled_steps_match_the_loop(what, monkeypatch):
    deck = f"* {what}\n{DEVICES[what]}\n.tran 10u 2m\n.end\n"
    calls, compiled = [], ospice.equations.Equations.newton

    def counted(*a):
        calls.append(compiled(*a))
        return calls[-1]

    monkeypatch.setattr(ospice.equations.Equations, "newton", counted)
    monkeypatch.setattr(ospice, "COMPILE_AFTER", float("inf"))
    loop = ospice.simulate(deck)["tran"]
    assert not calls
    monkeypatch.setattr(ospice, "COMPILE_AFTER", 0)
    ours = ospice.simulate(deck)["tran"]
    assert sum(c is not None for c in calls) > 0.5 * ours["steps"]
    assert ours["worst_kcl"] < 1e-9
    for name, v in loop["traces"].items():
        assert np.max(np.abs(ours["traces"][name] - v)) <= 1e-6 * np.max(np.abs(v)) + 1e-9, name
