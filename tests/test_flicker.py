"""1/f noise from KF and AF (PLAN.md 3.3) against ngspice, to 1e-6 at every frequency."""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

import ngspice_oracle
import ospice
from test_ngspice import browser_engine, python_engine, worst

both = pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])

TAIL = "\n.op\n.noise v(out) Vin dec 5 1 1e7\n.end"
MOS = """* mosfet
Vdd vdd 0 {s}5
Vin g 0 DC {s}1.6 AC 1
Rd vdd out 5k
Rs s 0 200
M1 out g s 0 m W=30u L=2u
.model m {kind}(VTO={s}0.7 KP=1e-4 LAMBDA=0.02 GAMMA=0.5 KF=1e-24 AF={af} {nlev})"""
DECKS = {
    "diode": "* diode\nVin in 0 DC 1.5 AC 1\nR1 in out 1k\nD1 out 0 d\n.model d D(IS=1e-14 KF=1e-14 AF=1.1)",
    "npn": "* npn\nVcc vcc 0 9\nVin in 0 DC 1.2 AC 1\nRs in b 5k\nRc vcc out 2k\nRe e 0 300\nQ1 out b e q\n.model q NPN(IS=1e-15 BF=150 VAF=60 RB=100 KF=2e-14 AF=1.2)",
    "pnp": "* pnp\nVcc vcc 0 -9\nVin in 0 DC -1.2 AC 1\nRs in b 5k\nRc vcc out 2k\nRe e 0 300\nQ1 out b e q\n.model q PNP(IS=1e-15 BF=150 VAF=60 RB=100 KF=2e-14 AF=0.9)",
    "njf": "* njf\nVdd vdd 0 9\nVin g 0 DC 0 AC 1\nRd vdd out 2k\nRs s 0 500\nJ1 out g s j\n.model j NJF(VTO=-2 BETA=5e-4 LAMBDA=0.01 KF=1e-15 AF=1.1)",
    "nmos, default": MOS.format(s="", kind="NMOS", af=1.1, nlev=""),
    "pmos, default": MOS.format(s="-", kind="PMOS", af=0.9, nlev=""),
    **{f"nmos, NLEV={k}": MOS.format(s="", kind="NMOS", af=1.1, nlev=f"NLEV={k}") for k in range(4)},
    "nmos, NLEV=3 in the linear region": MOS.format(s="", kind="NMOS", af=1.1, nlev="NLEV=3").replace("DC 1.6", "DC 4").replace("KF=1e-24", "KF=1e-22"),
}


@both
@pytest.mark.parametrize("name", DECKS)
def test_flicker_noise_matches_ngspice(name, engine):
    deck = DECKS[name] + TAIL
    ours = engine(deck)
    ratio, where = worst(ours, ngspice_oracle.run(deck, vt=ospice.VT_NOM))[0]
    assert ratio < 1.0, where
    # KF must matter here, or the comparison above proves nothing.
    quiet = engine(re.sub(r"KF=\S+", "", deck))["noise"][1]["onoise"]
    assert ours["noise"][1]["onoise"][0] > 1.5 * quiet[0]


@both
def test_ekv_flicker_follows_its_formula(engine):
    """ngspice has no LEVEL=44, so this one is checked against KF gm^2 / (Cox W L f^AF) directly."""
    deck = """* ekv
Vd vdd 0 2
Vin g 0 DC 0.55 AC 1
Rd vdd out 10
M1 out g 0 0 m W=30u L=2u
.model m NMOS(LEVEL=44 VTO=0.5 KP=1e-4 LAMBDA=0 COX=2e-3 {kf})""" + TAIL
    f, on = (r := engine(deck.format(kf="KF=1e-20 AF=1.2"))["noise"])[0], np.asarray(r[1]["onoise"])
    quiet = np.asarray(engine(deck.format(kf=""))["noise"][1]["onoise"])
    gm = quiet[0] / np.asarray(engine(deck.format(kf=""))["noise"][1]["inoise"])[0] / 10.0
    want = 10.0 * gm * math.sqrt(1e-20 / (2e-3 * 30e-6 * 2e-6)) * np.asarray(f) ** -0.6
    low = np.asarray(f) < 1e3
    assert np.max(np.abs(np.sqrt(on**2 - quiet**2) / want - 1.0)[low]) < 1e-4
