"""The EKV-style MOSFET (LEVEL=44) and the Level-1 body effect (PLAN.md 3.1)."""
from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "corpus"))
import corpus
import ngspice_oracle
import ospice
from test_ngspice import browser_engine, python_engine, worst

ENGINES = {"python": python_engine, "browser": browser_engine}
both = pytest.mark.parametrize("engine", ENGINES)

VT, PHI, GAM, KP, COX = 0.5, 0.7, 0.4, 2e-4, 3.45e-3
W, L = 10e-6, 1e-6
NMOS = f".model mn NMOS(LEVEL=44 VTO={VT} PHI={PHI} GAMMA={GAM} KP={KP} LAMBDA=0.05 ETA=0.02 UCRIT=4e6 COX={COX})"
ARGS_Q = (VT, PHI, GAM, 0.02, COX * W * L, ospice.VT_NOM)


def slope_factor(vg: np.ndarray) -> np.ndarray:
    """n = dV_G / dV_P of the EKV equations with the bulk at the source."""
    return 1.0 + 0.5 * GAM / (np.sqrt(vg - VT + PHI + GAM * math.sqrt(PHI) + 0.25 * GAM**2) - 0.5 * GAM)


@both
def test_subthreshold_slope_is_n_times_60_mv_per_decade(engine):
    # gmin adds 1e-12 A across the drain junction, so the device is wide enough to swamp it.
    r = ENGINES[engine](f"* slope\nVd d 0 1\nVg g 0 0\nM1 d g 0 0 mn W=10m L=1u\n{NMOS}\n.op\n.dc Vg 0.1 0.25 0.01\n.end")["dc"]
    vg, i = np.asarray(r[0]), -np.asarray(r[1]["i(vd)"])
    mid = 0.5 * (vg[1:] + vg[:-1])
    mv_per_decade = 1e3 * np.diff(vg) / np.diff(np.log10(i))
    at_300k = mv_per_decade * 300.0 / ospice.TEMP_K
    n60 = slope_factor(mid) * 1e3 * math.log(10) * ospice.BOLTZMANN_K * 300.0 / ospice.Q_ELEM
    assert np.all(np.abs(at_300k / n60 - 1.0) < 0.02), (at_300k, n60)


@both
def test_strong_inversion_is_the_square_law_ngspice_computes(engine):
    """Without body effect, DIBL or velocity saturation the EKV current must reach the Level-1 limit."""
    deck = "* sat\nVd d 0 5\nVg g 0 2\nM1 d g 0 0 {m} W=10u L=1u\n.model mn44 NMOS(LEVEL=44 VTO=0.5 KP=2e-4 GAMMA=0)\n.model mn1 NMOS(LEVEL=1 VTO=0.5 KP=2e-4)\n.op\n.dc Vg 1.5 3 0.25\n.end"
    ours = ENGINES[engine](deck.format(m="mn44"))["dc"][1]["i(vd)"]
    ref = ngspice_oracle.run(deck.format(m="mn1"), vt=ospice.VT_NOM)["dc"]
    assert np.max(np.abs(np.asarray(ours) / ref["i(vd)"] - 1.0)) < 2e-3


@both
@pytest.mark.parametrize("card", [".options temp=-40", ".options temp=85", ".temp 150", ".options temp=60 tnom=40"])
@pytest.mark.parametrize("kind,sign", [("NMOS", ""), ("PMOS", "-")])
def test_strong_inversion_has_level_1s_temperature(engine, card, kind, sign):
    """Threshold, surface potential and mobility move as ngspice moves them for level 1: the current falls by a fifth from 27 to 85 C."""
    deck = (f"* hot\nVd d 0 {sign}5\nVg g 0 {sign}2\nM1 d g 0 0 m W=10u L=1u\n.model m {kind}(LEVEL={{level}} VTO={sign}0.5 KP=2e-4 GAMMA=0 PHI=0.7)\n"
            f"{card}\n.op\n.dc Vg {sign}1.5 {sign}3 {sign}0.25\n.end\n")
    ours = ENGINES[engine](deck.format(level=44))["dc"][1]["i(vd)"]
    ref = corpus.oracle(deck.format(level=1), 8)["dc"]["i(vd)"]
    assert np.max(np.abs(np.asarray(ours) / ref - 1.0)) < 2e-3


@both
@pytest.mark.parametrize("temp", [-40, 85, 150])
@pytest.mark.parametrize("kind,sign", [("NMOS", 1), ("PMOS", -1)])
def test_body_effect_has_level_1s_temperature(engine, temp, kind, sign):
    """With GAMMA the threshold also moves by GAMMA sqrt(PHI). What level 1 makes of the parameters at a temperature is read from
    ngspice's currents, and LEVEL=44 given those as they are has to agree with LEVEL=44 that scales them itself."""
    gamma, phi, vto, kp = 0.6, 0.7, 0.5, 2e-4

    def deck(level, vto, kp, phi, tnom, vsb):
        return (f"* body\nVd d 0 {sign * 5}\nVg g 0 {sign * 2}\nVb b 0 {-sign * vsb}\nM1 d g 0 b m W=10u L=1u\n.model m {kind}(LEVEL={level} VTO={sign * vto!r} KP={kp!r} GAMMA={gamma} PHI={phi!r})\n"
                f".options temp={temp} tnom={tnom}\n.op\n.dc Vg {sign * 1.5} {sign * 3} {sign * 0.25}\n.end\n")

    def threshold(vsb):          # level 1 in saturation: sqrt(-i(vd)) is a straight line in the gate voltage
        slope, at0 = np.polyfit(np.arange(1.5, 3.01, 0.25), np.sqrt(np.abs(corpus.oracle(deck(1, vto, kp, phi, 27, vsb), 8)["dc"]["i(vd)"])), 1)
        return -at0 / slope, 2 * slope ** 2 / 10

    (vth, hot_kp), (v1, _) = threshold(0), threshold(1)
    # v1 - vth = gamma (sqrt(p + 1) - sqrt(p)), so sqrt(p + 1) + sqrt(p) is its inverse
    rise = (v1 - vth) / gamma
    hot_phi = ((1 / rise - rise) / 2) ** 2
    assert abs(hot_phi / phi - 1) > 0.02 and abs(vth - vto) > 0.02          # they do move
    for vsb in (0, 1):
        ours, spelt = (np.asarray(ENGINES[engine](d)["dc"][1]["i(vd)"]) for d in (deck(44, vto, kp, phi, 27, vsb), deck(44, float(vth), float(hot_kp), float(hot_phi), temp, vsb)))
        assert np.max(np.abs(ours / spelt - 1)) < 1e-4          # 1e-5 is what reading them from the currents leaves


def test_sixteen_capacitances_are_the_derivatives_of_four_charges_that_sum_to_zero():
    fns, rng, h = ospice.device_fns(), np.random.default_rng(3), 1e-5
    cox = ARGS_Q[4]
    for v in rng.uniform(-3.0, 3.0, (60, 4)):
        qc = np.array(fns["ekv_charge"](*v, *ARGS_Q)) / cox
        assert abs(qc[:4].sum()) < 1e-13
        C = qc[4:].reshape(4, 4)
        q = lambda u: np.array(fns["ekv_charge"](*u, *ARGS_Q))[:4] / cox
        fd = np.stack([(q(v + h * e) - q(v - h * e)) / (2 * h) for e in np.eye(4)], axis=1)
        assert np.max(np.abs(C - fd)) < 1e-6
        assert np.max(np.abs(C.sum(axis=0))) < 1e-12, "columns: charge conservation"
        assert np.max(np.abs(C.sum(axis=1))) < 1e-12, "rows: only voltage differences matter"


def pump(cycles: int) -> str:
    """Two switches move charge from r through a to b; every path off those nodes is a capacitor."""
    return f"""* charge pump
Vck ck 0 PULSE(0 2 1n 1n 1n 8n 20n)
Vp1 p1 0 PULSE(4 0 0.5n 1n 1n 9n 20n)
Vp2 p2 0 PULSE(0 5 2n 1n 1n 6n 20n)
Cr r 0 1p
Cf a ck 0.1p
Co b 0 1p
M1 r p1 a 0 mn W=10u L=1u
M2 a p2 b 0 mn W=10u L=1u
{NMOS}
.ic v(r)=1.5 v(a)=1.5 v(b)=0.5
.op
.tran {cycles * 20 / 200}n {cycles * 20}n
.end"""


def island_charge(v: dict, k: int) -> float:
    fns = ospice.device_fns()
    r, a, b, ck, p1, p2 = (float(np.asarray(v[f"v({n})"])[k]) for n in ("r", "a", "b", "ck", "p1", "p2"))
    q = 1e-12 * r + 0.1e-12 * (a - ck) + 1e-12 * b
    for g, d, s in ((p1, r, a), (p2, a, b)):
        _, qd, qs, *_ = fns["ekv_charge"](g, d, s, 0.0, *ARGS_Q)
        q += qd + qs
    return q


@pytest.mark.parametrize("engine,cycles", [("browser", 1000), ("python", 25)])
def test_charge_pump_conserves_charge(engine, cycles):
    t, v = ENGINES[engine](pump(cycles))["tran"]
    b = np.asarray(v["v(b)"])
    assert abs(b[-1] - b[0]) > 0.05, "the pump should move charge"
    q0 = island_charge(v, 0)
    drift = max(abs(island_charge(v, k) - q0) for k in range(0, len(t), 20))
    assert drift < 1e-14, drift


def test_thermal_noise_is_nyquist_at_zero_bias_and_shot_noise_in_weak_inversion():
    deck = "* noise\nVd d 0 {vd}\nVg g 0 {vg}\nM1 d g 0 0 mn W=10u L=1u\n.model mn NMOS(LEVEL=44 VTO=0.5 KP=2e-4 GAMMA=0.4)\n.op\n.end"
    def bias(vd, vg):
        c = ospice.MNACircuit(ospice.parse_deck(deck.format(vd=vd, vg=vg)))
        el = next(e for e in c.deck.elements if e.kind == "M")
        x = c.solve_nr()[0]
        i, g = c._mos_channel(el, x)
        return i, g, c._mos_noise(el, x)[0]
    for vg in (0.2, 0.6, 2.0):
        _, g, s = bias(0.0, vg)
        assert s == pytest.approx(4 * ospice.BOLTZMANN_K * ospice.TEMP_K * g[1], rel=1e-3)
    i, _, s = bias(1.0, 0.1)
    assert s == pytest.approx(2 * ospice.Q_ELEM * i, rel=1e-2)


EKV_DECKS = {
    "cmos inverter": """* inv
Vdd vdd 0 1.8
Vin in 0 DC 0.85 AC 1 PULSE(0 1.8 1n 0.2n 0.2n 4n 10n)
M1 out in 0 0 mn W=2u L=0.2u
M2 out in vdd vdd mp W=5u L=0.2u
Cl out 0 20f
.model mn NMOS(LEVEL=44 VTO=0.45 KP=3e-4 GAMMA=0.4 PHI=0.8 LAMBDA=0.1 ETA=0.03 UCRIT=5e6 TOX=4n CGSO=2e-10 CGDO=2e-10)
.model mp PMOS(LEVEL=44 VTO=-0.45 KP=8e-5 GAMMA=0.5 PHI=0.8 LAMBDA=0.1 ETA=0.03 UCRIT=1.5e7 TOX=4n CGSO=2e-10 CGDO=2e-10)
.op
.dc Vin 0 1.8 0.05
.ac dec 5 1e6 1e11
.noise v(out) Vin dec 5 1e6 1e10
.tran 0.1n 20n
.end""",
    "source follower with body bias": """* follower
Vdd vdd 0 3
Vin in 0 DC 1.8 AC 1 SIN(1.8 0.5 100MEG)
Vb b 0 -1
M1 vdd in out b mn W=20u L=1u
Rs out 0 5k
Cs out 0 50f
.model mn NMOS(LEVEL=44 VTO=0.5 KP=2e-4 GAMMA=0.6 PHI=0.7 COX=3e-3)
.op
.dc Vb -2 0 0.25
.ac dec 5 1e6 1e10
.noise v(out) Vin dec 5 1e6 1e10
.tran 0.1n 20n
.end""",
}


@pytest.mark.parametrize("name", EKV_DECKS)
def test_both_engines_agree_on_ekv_decks(name):
    js, py = browser_engine(EKV_DECKS[name]), python_engine(EKV_DECKS[name])
    assert set(js) == set(py) == {"op", "dc", "ac", "noise", "tran"}
    for kind, (_, traces) in py.items():
        for k, ref in traces.items():
            scale = np.max(np.abs(ref)) + 1e-9 if kind == "tran" else np.abs(ref) + (0.0 if kind == "noise" else 1e-6)
            err = np.max(np.abs(np.asarray(js[kind][1][k]) - ref) / scale)
            assert err < (ospice.TRAN_RELTOL if kind == "tran" else 1e-6), (kind, k, err)


BODY_DECKS = {
    "NMOS, reverse and forward bulk bias": ("NMOS", 1.0, "Vb b 0 -1", ".dc Vb -3 0.3 0.1"),
    "PMOS, reverse and forward bulk bias": ("PMOS", -1.0, "Vb b 0 1", ".dc Vb 3 -0.3 -0.1"),
    "NMOS, drain and source exchanged": ("NMOS", 1.0, "Vb b 0 -1", ".dc Vd -2 2 0.1"),
}


@both
@pytest.mark.parametrize("name", BODY_DECKS)
def test_level_1_body_effect_matches_ngspice(name, engine):
    kind, s, bulk, dc = BODY_DECKS[name]
    exchanged = "exchanged" in name
    vb = "Vb b 0 -3" if exchanged else bulk
    deck = f"""* body effect
Vd d1 0 {2 * s}
Vg g1 0 DC {1.8 * s} AC 1 SIN({1.8 * s} {0.3 * s} 1MEG)
{vb}
Rd d1 d 5k
Rs s 0 1k
Cs s 0 20p
M1 d g1 s b mm W=20u L=2u
.model mm {kind}(LEVEL=1 VTO={0.6 * s} KP=1e-4 GAMMA=0.7 PHI=0.65 LAMBDA=0.03 IS=1e-30)
.op
{dc}
.ac dec 5 1e4 1e8
.tran 2e-8 3e-6
.end"""
    ratio, where = worst(ENGINES[engine](deck), ngspice_oracle.run(deck, vt=ospice.VT_NOM))[0]
    assert ratio < 1.0, where


@both
@pytest.mark.parametrize("where", ["top", "subckt"])
def test_three_node_mosfet_ties_its_bulk_to_its_source(engine, where):
    """No W or L on the line, so the model name is its last word. ngspice needs the bulk named."""
    def deck(m):
        body = f"R1 vdd d 10k\n{m}\nRs s 0 1k"
        body = body if where == "top" else f".subckt stage vdd g d s\n{body}\n.ends\nX1 vdd g d s stage"
        return f"* three nodes\nVdd vdd 0 5\nVg g 0 3\n{body}\n.model NM NMOS(LEVEL=1 VTO=1 KP=2e-4 GAMMA=0.5 PHI=0.7 LAMBDA=0.02)\n.op\n.end"
    ours = ENGINES[engine](deck("M1 d g s NM"))
    ref = ngspice_oracle.run(deck("M1 d g s s NM"), vt=ospice.VT_NOM)
    for v in ("v(d)", "v(s)"):
        assert ours["op"][1][v][0] == pytest.approx(ref["op"][v][0], rel=1e-6)


def test_browser_expansion_reads_the_shortest_line_of_every_element_as_written():
    """Expanding subcircuits rewrites each line; one that ends early must not gain an empty last word."""
    lines = ["R1 a 0 1k", "C1 a 0 1n", "L1 a 0 1u", "L2 b 0 1u", "K1 L1 L2 0.9", "V1 a 0", "I1 a 0", "D1 a 0", "J1 a b 0", "Q1 a b 0",
             "M1 a b 0 NM", "M2 a b 0 c NM", "E1 a 0 b 0 2", "G1 a 0 b 0 2", "F1 a 0 V1 2", "H1 a 0 V1 2"]
    js = "import {parseDeck} from './viewer/spice.mjs'; const d = parseDeck(process.argv[1]); console.log(JSON.stringify([d.topElements, d.elements]));"
    p = subprocess.run(["node", "--input-type=module", "-e", js, "\n".join(["* short", *lines, ".model NM NMOS", ".end"])], text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    written, expanded = json.loads(p.stdout)
    assert len(written) == len(lines) and expanded == written
