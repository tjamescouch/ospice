"""Gummel-Poon BJT (PLAN.md 3.2) against ngspice, at the same limits as the fuzz corpus."""
from __future__ import annotations

import numpy as np
import pytest

import ngspice_oracle
import ospice
from test_ngspice import browser_engine, python_engine, worst

both = pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])


def model(r: np.random.Generator, kind: str) -> str:
    log = lambda a, b: float(np.exp(r.uniform(np.log(a), np.log(b))))
    p = dict(IS=log(1e-16, 1e-14), BF=r.uniform(50, 300), BR=r.uniform(1, 5), NF=r.uniform(0.98, 1.05), NR=r.uniform(0.98, 1.05),
             VAF=r.uniform(30, 150), VAR=r.uniform(5, 40), IKF=log(3e-4, 3e-2), IKR=log(1e-4, 1e-2),
             ISE=log(1e-15, 1e-13), NE=r.uniform(1.4, 2.0), ISC=log(1e-15, 1e-13), NC=r.uniform(1.4, 2.0),
             RB=log(10, 500), RC=log(1, 50), RE=log(0.2, 5),
             CJE=log(3e-13, 3e-12), VJE=r.uniform(0.6, 0.9), MJE=r.uniform(0.3, 0.5),
             CJC=log(1e-13, 1e-12), VJC=r.uniform(0.6, 0.9), MJC=r.uniform(0.3, 0.5), TF=log(1e-11, 3e-10), TR=log(1e-10, 3e-9))
    return f".model qm {kind}({' '.join(f'{k}={v:.6g}' for k, v in p.items())})"


def amplifier(seed: int, tran: bool) -> str:
    r = np.random.default_rng(seed)
    s, kind = (1, "NPN") if seed % 2 else (-1, "PNP")
    # Apart, because the oracle loosens ngspice's tolerances for .tran, by about as much as the .dc limit.
    analyses = ".tran 2e-8 2e-6" if tran else f""".dc Vin 0 {s * 4} {s * 0.1}
.ac dec 5 1e3 1e9
.noise v(out) Vin dec 5 1e3 1e9"""
    return f"""* two-stage amplifier {seed}
Vcc vcc 0 {s * 9}
Vin in 0 DC {s * 1.6} AC 1 SIN({s * 1.6} 0.2 1MEG)
Rs in b {r.uniform(500, 5000):.5g}
Rc vcc c {r.uniform(300, 3000):.5g}
Re e 0 {r.uniform(100, 600):.5g}
Q1 c b e qm
Q2 vcc c out qm
Rl out 0 {r.uniform(500, 3000):.5g}
Cl out 0 20p
{model(r, kind)}
.op
{analyses}
.end"""


@both
@pytest.mark.parametrize("tran", [False, True], ids=["static", "tran"])
@pytest.mark.parametrize("seed", range(12))
def test_amplifier_matches_ngspice(seed, tran, engine):
    deck = amplifier(seed, tran)
    ratio, where = worst(engine(deck), ngspice_oracle.run(deck, vt=ospice.VT_NOM))[0]
    assert ratio < 1.0, where


REGIONS = {  # collector voltage, base sweep and emitter for a transistor driven straight from sources
    "forward, into high-level injection": "Vc c 0 3\nVb b 0 0.4\n.dc Vb 0.3 1.1 0.02",
    "saturation": "Vc c 0 0.1\nVb b 0 0.8\n.dc Vc 0 2 0.05",
    "inverse, into high-level injection": "Vc c 0 -3\nVb b 0 -2.6\n.dc Vb -2.7 -2 0.02",
}


@both
@pytest.mark.parametrize("region", REGIONS)
def test_every_region_matches_ngspice(region, engine):
    deck = f"* {region}\n{REGIONS[region]}\nQ1 c b 0 qm\n{model(np.random.default_rng(11), 'NPN')}\n.op\n.end"
    ratio, where = worst(engine(deck), ngspice_oracle.run(deck, vt=ospice.VT_NOM))[0]
    assert ratio < 1.0, where


@both
def test_the_new_parameters_change_the_answer(engine):
    """Guards against a parameter that is parsed and then ignored, as all of these used to be."""
    base = "* sens\nVc c 0 {vc}\nVb b 0 {vb}\nQ1 c b 0 qm\n.model qm NPN(IS=1e-15 BF=100 BR=2 {p})\n.op\n.end"
    def i(vc, vb, p=""):
        v = engine(base.format(vc=vc, vb=vb, p=p))["op"][1]
        return np.array([v["i(vc)"][0], v["i(vb)"][0]])
    forward, saturated, inverse, weak_inverse = (1.0, 0.8), (0.1, 0.8), (-1.0, -0.2), (-1.0, -0.5)
    for bias, params in ((forward, ("IKF=1m", "NF=1.05", "ISE=1e-13", "VAR=10", "RB=200", "RE=2")), (saturated, ("RC=50",)),
                         (inverse, ("IKR=1m", "NR=1.05")), (weak_inverse, ("ISC=1e-13",))):
        for p in params:
            assert np.max(np.abs(i(*bias, p) / i(*bias) - 1.0)) > 1e-3, p


@both
def test_a_junction_above_35_thermal_voltages_is_still_exponential(engine):
    """Every junction used to go linear above 0.9 V, which gave a fraction of the true current."""
    deck = """* 0.95 V on small junctions
Vb b 0 0.95
Vc c 0 2
Q1 c b 0 qm
D1 b 0 dm
.model qm NPN(IS=1e-17 BF=100)
.model dm D(IS=1e-17)
.op
.end"""
    ratio, where = worst(engine(deck), ngspice_oracle.run(deck, vt=ospice.VT_NOM))[0]
    assert ratio < 1.0, where


@both
def test_internal_nodes_stay_out_of_the_results(engine):
    for tran in (False, True):
        for kind, (_, traces) in engine(amplifier(1, tran)).items():
            assert not [k for k in traces if "#" in k], kind
