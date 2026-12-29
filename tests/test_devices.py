"""What a real deck says beyond the fuzz corpus's circuits, one deck for each thing, in both engines against ngspice.

The limits and the comparison are tests/corpus/corpus.py's. Each of these was once answered wrongly without a word,
or not at all.
"""
from __future__ import annotations

import pathlib
import re
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "corpus"))
import corpus

BJT = "VCC vcc 0 10\nVIN in 0 DC 1.5 AC 1\nRB in b 5k\nRC vcc c 1k\nRE e 0 220\n"
MOS = "VDD vdd 0 5\nVIN in 0 PULSE(0 5 1n 1n 1n 20n 50n)\nRG in g 1k\nRD vdd d 5k\n"
DECKS = {
    "diode area, multiplier": "V1 a 0 5\nR1 a b 1k\nD1 b c DM 3\nD2 c 0 DM M=2\nR2 c 0 100k\n.model DM D(IS=1e-14 N=1.1 RS=5)\n.op\n.dc V1 -2 5 0.5",
    "diode knee and recombination": "V1 a 0 PULSE(0.2 1 1n 2n 2n 5n 20n)\nR1 a b 10\nD1 b 0 DM\n.model DM D(IS=1e-12 IKF=5m ISR=1e-9 NR=2 RS=0.5 TT=5n CJO=5p)\n.dc V1 0.1 3 0.1\n.tran 1n 20n",
    "diode temperature": "V1 a 0 5\nR1 a b 1k\nD1 b 0 DM\nD2 b c DM DTEMP=20\nR2 c 0 1k\n.model DM D(IS=1e-14 EG=1.05 XTI=2.5 CJO=10p)\n.temp 60\n.op\n.dc V1 0 5 0.5",
    "nominal temperature": "V1 a 0 5\nR1 a b 1k TC1=1m TC2=5u\nD1 b 0 DM\n.model DM D(IS=1e-14)\n.options temp=70 tnom=40\n.op",
    "bjt area and temperature": BJT + "Q1 c b e QN 2\n.model QN NPN(IS=1e-15 BF=120 VAF=80 IKF=20m ISE=1e-13 RB=100 RC=5 RE=1 CJE=2p CJC=1p TF=0.2n XTB=1.5)\n.temp 75\n.op\n.ac dec 5 1k 1g",
    "bjt transit time and split CJC": BJT + "Q1 c b e QN\n.model QN NPN(IS=1e-15 BF=120 RB=200 CJE=2p CJC=2p XCJC=0.4 TF=0.3n XTF=3 VTF=4 ITF=10m)\n.op\n.ac dec 5 1k 1g",
    "bjt substrate": BJT + "Q1 c b e 0 QN\n.model QN NPN(IS=1e-15 BF=120 CJS=4p VJS=0.7 MJS=0.4)\n.op\n.ac dec 5 1meg 1g",
    "mosfet bulk diodes": "V1 a 0 SIN(0 3 1meg)\nR1 a d 1k\nM1 d 0 0 0 NM W=20u L=1u AD=100p AS=100p PD=50u PS=50u\n.model NM NMOS(VTO=0.7 KP=100u CJ=2e-4 CJSW=1e-9 PB=0.9 MJSW=0.33)\n.tran 10n 2u",
    "mosfet oxide": MOS + "M1 d g 0 0 NM W=20u L=2u\n.model NM NMOS(TOX=40n NSUB=1e16 UO=500 LD=0.1u CGSO=2e-10 CGDO=2e-10 CGBO=1e-10 LAMBDA=0.01)\n.tran 0.2n 60n",
    "mosfet M, RSH, temperature": "VDD vdd 0 5\nVG g 0 3\nRD vdd d 1k\nM1 d g s 0 NM W=10u L=1u M=3 NRD=2 NRS=2\nRS s 0 100\n.model NM NMOS(VTO=0.8 KP=60u GAMMA=0.4 PHI=0.65 RSH=20 LAMBDA=0.02)\n.temp 90\n.op\n.dc VG 0 5 0.25",
    "jfet area and resistances": "VDD vdd 0 12\nVG g 0 -0.5\nRD vdd d 1k\nJ1 d g 0 JN 2\n.model JN NJF(VTO=-2 BETA=1m LAMBDA=0.01 RD=10 RS=10)\n.temp 50\n.op\n.dc VG -2 0.5 0.25",
    "expression sources": "V1 a 0 1\nR1 a 0 1k\nB1 b 0 V=min(max(3*v(a)-1, -2), 2)+tanh(v(a))\nR2 b 0 1k\nB2 0 c I=1m*v(a,b)^2+i(V1)\nR3 c 0 1k\n.op\n.dc V1 -2 2 0.23",
    "voltage switch": "V1 a 0 10\nVC k 0 PULSE(0 5 1.01u 1.03u 1.03u 5u 12.11u)\nS1 a b k 0 SW1\nR1 b 0 1k\nC1 b 0 10n\n.model SW1 SW(VT=2.5 VH=0.5 RON=1k ROFF=10meg)\n.tran 50n 24u",
    "current switch": "V1 a 0 10\nI1 0 k PULSE(0 5m 1.01u 1.03u 1.03u 5u 12.11u)\nVS k 0 0\nW1 a b VS SW1\nR1 b 0 1k\nC1 b 0 10n\n.model SW1 CSW(IT=2m IH=0.5m RON=1k ROFF=10meg)\n.tran 50n 24u",
    "one switch flips another at once": "V1 a 0 10\nVC k 0 PULSE(0 5 1.01u 1.03u 1.03u 5u 12.11u)\nS1 a b k 0 SW1\nR1 b s 1k\nVS s 0 0\nW1 a c VS SW2\nR2 c 0 1k\nC2 c 0 10n\n"
        ".model SW1 SW(VT=2.5 VH=0.5 RON=10 ROFF=10meg)\n.model SW2 CSW(IT=2m IH=1m RON=1k ROFF=10meg)\n.tran 50n 24u",
    "start from initial conditions": "V1 a 0 5\nR1 a b 1k\nC1 b 0 1n IC=2\nL1 b c 10u IC=1m\nR2 c 0 1k\n.tran 20n 5u UIC",
    "nodeset picks the state": "VDD vdd 0 5\nR1 vdd a 10k\nR2 vdd b 10k\nM1 a b 0 0 NM W=10u L=1u\nM2 b a 0 0 NM W=10u L=1u\n.model NM NMOS(VTO=1 KP=100u)\n.nodeset v(a)=5 v(b)=0\n.op",
    "off junction holds its voltage": "V1 a b SIN(0 10 1k)\nD1 a p DM\nD2 b p DM\nD3 0 a DM\nD4 0 b DM\nC1 p 0 10u\nR1 p 0 1k\n.model DM D(IS=1e-12 CJO=20p)\n.tran 20u 3m",
}


@pytest.mark.parametrize("what", DECKS)
def test_against_ngspice(what):
    deck = f"* {what}\n{DECKS[what]}\n.end\n"
    for engine, r in corpus.judge(deck).items():
        assert r["status"] == "ok", (engine, r["status"], r["detail"], r["ratio"])


@pytest.mark.parametrize("card,says", [
    ("D1 a 0 DM\n.model DM D(TRS=1m)", "TRS"), ("Q1 a a 0 QM\n.model QM NPN(RB=100 RBM=10)", "RBM"), ("M1 a a 0 0 MM\n.model MM NMOS(LEVEL=3)", "LEVEL"),
    ("D1 a 0 NOPE", "nope"), ("B1 b 0 V=v(nowhere)\nR2 b 0 1", "nowhere")])
def test_what_is_not_modelled_is_refused_by_name(card, says):
    deck = f"* refused\nV1 a 0 1\n{card}\n.op\n.end\n"
    for name, command in corpus.ENGINES.items():
        status, detail, _ = corpus.engine(command, deck)
        assert status == "refused" and re.search(says, detail, flags=re.I), (name, status, detail)
