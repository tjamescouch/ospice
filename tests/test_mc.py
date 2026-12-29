""".mc (PLAN.md 4.2): WebGPU's 32-bit answer against the double-precision engine and against ngspice."""
from __future__ import annotations

import json
import os
import re
import subprocess

import numpy as np
import pytest

import chrome
import ngspice_oracle
import ospice

PRESETS = dict(re.findall(r"^  (\w+): `(.*?)`,?$", (ospice.HERE / "viewer" / "index.html").read_text(), flags=re.M | re.S))
TRIALS = 64

DECKS = {
    "bjt_amp": """* a gain that crosses 0 dB, terminals coupled by capacitors
VCC vcc 0 DC 12
VIN in 0 DC 0 AC 1
CIN in b 10u
R1 vcc b 47k
R2 b 0 10k
RC vcc c 4.7k
RE e 0 1k
CE e 0 100u
CL c 0 20p
Q1 c b e QN
.model QN NPN(IS=1e-14 BF=200 VAF=100 CJE=10p CJC=4p TF=0.3n)
.ac dec 10 100 10g
.mc 64 R*(5%) C*(10%) Q1.BF(40%) Q1.IS(20% gauss) target dc(v(c)) ac_db(v(c),1k)>38 ugf(v(c)) pm(v(c))
.end""",
    "opamp": PRESETS["opamp_mc"].replace(".mc 4096", ".mc 64"),
    "bjt_tran": PRESETS["bjt_amp"].replace(".tran 6u 2.0m", ".tran 6u 1m\n.mc 64 R*(5%) C*(5%) target tran(v(out),0.3m) tran(v(out),1m)"),
    "ekv_inverter": """* ekv
VDD vdd 0 DC 1.2
VIN in 0 PULSE(0 1.2 1n 50p 50p 2n 5n)
MN out in 0 0 N W=1u L=0.18u
MP out in vdd vdd P W=2.5u L=0.18u
CL out 0 10f
.model N NMOS(LEVEL=44 VTO=0.4 KP=300u GAMMA=0.4 PHI=0.8 LAMBDA=0.1 TOX=4n UCRIT=4meg ETA=0.02)
.model P PMOS(LEVEL=44 VTO=-0.42 KP=80u GAMMA=0.4 PHI=0.8 LAMBDA=0.1 TOX=4n)
.tran 20p 5n
.mc 64 M*.VTO(15m gauss) CL(20%) M*.L(5%) N.KP(10%) target tran(v(out),1.06n) tran(v(out),3.1n) tran(v(out),2n)
.end""",
    "jfet": """* jfet
VDD vdd 0 DC 15
VG in 0 SIN(0 0.1 10k) AC 1
RG in g 10k
J1 d g s JM
RD vdd d 2k
RS s 0 500
CS s 0 10u
.model JM NJF(VTO=-2 BETA=1m LAMBDA=0.02 CGS=5p CGD=3p IS=1e-14)
.ac dec 10 10 100meg
.tran 1u 200u
.mc 64 R*(5%) J1.VTO(0.2 gauss) J1.BETA(20%) target dc(v(d)) ac_db(v(d),1meg) tran(v(d),125u)
.end""",
    "zener_pnp": """* zener + pnp follower
VIN in 0 DC 15
R1 in z 1k
DZ 0 z DZM
Q1 0 z o QP
RE in o 2.2k
.model DZM D(IS=1e-14 BV=6.2 IBV=5m)
.model QP PNP(IS=1e-15 BF=80 VAF=50 IKF=0.1 ISE=1e-13)
.mc 64 R*(5%) DZM.BV(5%) QP.BF(50%) VIN(20%) target dc(v(z)) dc(v(o))>6
.end""",
    "ring_with_ic": """* ring
VDD vdd 0 DC 3
M1 b a 0 0 N W=2u L=1u
M2 b a vdd vdd P W=5u L=1u
M3 c b 0 0 N W=2u L=1u
M4 c b vdd vdd P W=5u L=1u
M5 a c 0 0 N W=2u L=1u
M6 a c vdd vdd P W=5u L=1u
C1 a 0 50f
C2 b 0 50f
C3 c 0 50f
.model N NMOS(VTO=0.7 KP=120u LAMBDA=0.02)
.model P PMOS(VTO=-0.8 KP=50u LAMBDA=0.03)
.ic v(a)=0 v(b)=3 v(c)=0
.tran 50p 10n
.mc 64 C*(3%) target tran(v(a),2n) tran(v(a),10n)
.end""",
    "coupled_converter": """* flyback-like
V1 in 0 PULSE(0 5 0 10n 10n 5u 20u)
R1 in a 2
L1 a 0 100u
L2 b 0 400u
K1 L1 L2 0.98
RSN b sn 470
CSN sn 0 1n
RP b 0 5k
D1 b out DM
C1 out 0 1u
RL out 0 200
E1 e 0 out 0 2
F1 0 f V1 3
RF f 0 10
G1 0 g out 0 1m
RGG g 0 1k
H1 h 0 V1 5
RH h 0 1k
.model DM D(IS=1e-9 N=1.5 CJO=50p BV=60)
.options method=gear
.tran 100n 40u
.mc 64 R*(5%) L*(5%) C1(10%) E1(3%) target tran(v(out),40u) tran(v(e),18u) tran(v(f),24u) tran(v(h),24u)
.end""",
}
DECKS |= {
    "hot_bjt": """* series and shared terminal resistance, transit-time rise, substrate, at 60 C
VCC vcc 0 DC 12
VIN in 0 DC 0 AC 1
CIN in b 10u
R1 vcc b 47k
R2 b 0 10k
RC vcc c 4.7k
RE e f 900
RF f 0 100
CE e f 100n
Q1 c b e 0 QN 2
Q2 0 c o QP
RO vcc o 4.7k
.model QN NPN(IS=1e-14 BF=200 VAF=100 CJE=10p CJC=4p TF=0.3n XTF=2 VTF=5 ITF=10m CJS=3p MJS=0.4 VJS=0.7 RB=100 RC=50 RE=5)
.model QP PNP(IS=1e-15 BF=60 VAF=50 CJE=2p CJC=2p CJS=2p TF=1n)
.temp 60
.ac dec 10 1k 1g
.mc 64 R*(5%) Q1.BF(40%) Q1.CJS(20%) target dc(v(c)) dc(v(o)) ac_db(v(o),1k) ac_db(v(o),20meg)
.end""",
    "diode_extras": """* series resistance, knee, recombination, area
VIN in 0 SIN(1 5 10k)
RS1 in a 50
D1 a out DM 2
RL out 0 1k
CL out 0 1u
.model DM D(IS=1e-12 N=1.2 RS=1.5 IKF=20m ISR=1e-9 CJO=20p TT=5n BV=40)
.temp 50
.tran 1u 200u
.mc 64 R*(5%) CL(10%) DM.IS(30%) target dc(v(a)) tran(v(out),30u) tran(v(out),200u)
.end""",
    "bulk_diodes": """* body diode conducting for half of the time, with bottom and sidewall charge
VIN in 0 SIN(0 3 1meg)
R1 in d 1k
M1 d 0 0 0 NM W=20u L=1u AD=100p AS=100p PD=50u PS=50u
M2 vdd in s vdd PM W=20u L=1u AD=100p AS=100p PD=50u PS=50u
R2 s 0 10k
VDD vdd 0 5
.model NM NMOS(VTO=0.7 KP=100u CJ=2e-4 CJSW=1e-9 PB=0.9 MJ=0.5 MJSW=0.33 CGBO=2e-10 CGSO=3e-10 CGDO=3e-10 RD=20)
.model PM PMOS(VTO=-0.8 KP=40u CJ=2e-4 CJSW=1e-9)
.tran 10n 2u
.mc 64 R*(5%) M*.VTO(20m gauss) target tran(v(d),0.75u) tran(v(d),1.25u) tran(v(s),1.8u)
.end""",
}

# How far 32 bits may be from double precision: dB and degrees as they are, a frequency relative,
# a voltage relative to the largest or to 1 V.
CLOSE = {"dc": 2e-5, "ac_db": 1e-3, "ac_phase": 1e-2, "pm": 1e-2, "ugf": 1e-4, "tran": 5e-3}

RECTIFIER = """* rectifier
V1 in 0 SIN(0 10 1k)
D1 in out DM
C1 out 0 {c1}
R1 out 0 {r1}
.model DM D(IS={dm_is} N=1.2 CJO=20p)
.tran 1e-5 3e-3
"""
STAGE = """* common emitter
VCC vcc 0 DC 12
VIN in 0 DC 0 AC 1
CIN in b 10u
R1 vcc b {r1}
R2 b 0 10k
RC vcc c {rc}
RE e 0 1k
CE e 0 {ce}
Q1 c b e QN
.model QN NPN(IS=1e-14 BF={q1_bf} VAF=100 CJE=10p CJC=4p TF=0.3n)
.op
.ac dec 10 1k 1meg
"""


def gpu(jobs: dict) -> dict:
    if not chrome.find():
        pytest.skip("no Chrome")
    out = chrome.run(jobs)
    if not out["adapter"]:
        # Where software WebGPU was asked for, not having it is a failure.
        assert not os.environ.get("OSPICE_SOFTWARE_GPU"), "Chrome has no WebGPU adapter"
        pytest.skip("no WebGPU")
    for name, r in out["results"].items():
        assert "error" not in r, (name, r["error"])
    return out["results"]


def node(code: str, text: str) -> dict:
    head = "import fs from 'node:fs'; import {parseDeck} from './viewer/spice.mjs'; import {Trials, monteCarlo} from './viewer/mc.mjs'; const text = fs.readFileSync(0, 'utf8');"
    p = subprocess.run(["node", "--input-type=module", "-e", f"{head} let out; try {{ {code} }} catch (e) {{ out = {{error: e.message}}; }} console.log(JSON.stringify(out));"],
                       input=text, text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def table(rows) -> np.ndarray:
    return np.array(rows, dtype=float)


def test_every_device_against_double_precision():
    jobs = {k: dict(text=t, compare=TRIALS) for k, t in DECKS.items()}
    kinds = {k: re.findall(r"(\w+)\(v\(", re.search(r"^\.mc.*(?:\n\+.*)*", t, flags=re.M)[0]) for k, t in DECKS.items()}
    for name, r in gpu(jobs).items():
        got, want, ok = table(r["got"]), table(r["want"]).T, np.array(r["flags"]) == 0
        assert ok.mean() > 0.9, (name, "gave up on", (~ok).sum())
        for kind, g, w in zip(kinds[name], got[:, ok], want[:, ok]):
            assert np.isfinite(w).all(), (name, kind)
            scale = 1.0 if kind in ("ac_db", "ac_phase", "pm") else np.abs(w).max() if kind == "ugf" else max(1.0, np.abs(w).max())
            assert np.abs(g - w).max() <= CLOSE[kind] * scale, (name, kind, np.abs(g - w).max(), scale)
            assert np.ptp(w) > 0, (name, kind, "does not depend on the draw")


def test_drawn_trials_against_ngspice():
    n = 6
    rect = RECTIFIER.format(c1="10u", r1="1k", dm_is="1e-12") + f".mc {n} R1(5%) C1(20%) DM.IS(30%) target tran(v(out),3m) tran(v(out),1.7m)\n.end"
    stage = STAGE.format(r1="47k", rc="4.7k", ce="100u", q1_bf="200") + f".mc {n} R1(5%) RC(5%) CE(10%) Q1.BF(40%) target dc(v(c)) ac_db(v(c),10k)\n.end"
    out = gpu({"rect": dict(text=rect, compare=n), "stage": dict(text=stage, compare=n)})
    for name, template in (("rect", RECTIFIER), ("stage", STAGE)):
        r = out[name]
        for m in range(n):
            deck = template.format(**{k.replace(".", "_"): repr(v[m]) for k, v in r["drawn"].items()}) + ".end"
            ng = ngspice_oracle.run(deck, vt=ospice.VT_NOM)
            got = table(r["got"])[:, m]
            if name == "rect":
                t, v = ng["tran"]["time"].real, ng["tran"]["v(out)"].real
                assert got == pytest.approx(np.interp([3e-3, 1.7e-3], t, v), abs=5e-3)
            else:
                f, v = ng["ac"]["frequency"].real, ng["ac"]["v(c)"]
                assert got[0] == pytest.approx(float(ng["op"]["v(c)"][0].real), abs=1e-3)
                assert got[1] == pytest.approx(float(np.interp(4.0, np.log10(f), 20 * np.log10(np.abs(v)))), abs=1e-2)


@pytest.mark.parametrize("card,why", [
    ("B1 x 0 V=2*v(a)\nRX x 0 1k", "expression source"), ("S1 a 0 a 0 SX\n.model SX SW(VT=9 RON=1 ROFF=1meg)", "switch"),
    ("Q1 a a 0 QX\n.model QX NPN(CJC=1p XCJC=0.5 RB=10)", "XCJC"), ("M1 a a 0 0 MX\n.model MX NMOS(TOX=20n)", "Meyer")])
def test_what_the_gpu_lacks_is_named_and_solved_in_double_precision(card, why):
    text = f"* beyond\nV1 in 0 1\nR1 in a 1k\n{card}\n.tran 1u 10u\n.mc 8 R1(5%) target tran(v(a),5u)\n.end"
    # A device that must not be touched: were it used, this would throw.
    r = node("out = await monteCarlo(parseDeck(text), {}); out.targets = out.targets.map(t => Array.from(t.got));", text)
    assert why in r.get("beyond", ""), r
    assert r["batch"] == 0 and np.isfinite(table(r["targets"])).all()


def test_batches_give_the_same_answers():
    text = DECKS["zener_pnp"]
    out = gpu({"one": dict(text=text, compare=TRIALS), "many": dict(text=text, compare=TRIALS, most=25)})
    assert (out["one"]["batch"], out["many"]["batch"]) == (TRIALS, 25)
    assert table(out["many"]["got"]) == pytest.approx(table(out["one"]["got"]), rel=1e-6)


def test_the_whole_run_reports_what_it_checked():
    # The transformer's rectifier is where a 32-bit pivot sometimes vanishes; such a trial is redone, not dropped.
    text = PRESETS["transformer"].replace(".end", ".mc 512 R*(5%) L*(5%) target tran(v(out),15u)>11.6\n.end")
    r = gpu({"x": dict(text=text, whole=True)})["x"]
    t = r["targets"][0]
    assert r["trials"] == 512 and r["compared"] == 8 and r["unsolved"] == 0
    assert np.isfinite(table(t["got"])).all()
    assert t["apart"] < 5e-3 * abs(t["nominal"])
    assert r["pass"] == t["pass"] == int((table(t["got"]) >= 11.6).sum())
    assert 0 < r["pass"] < 512


def test_draws():
    head = "* t\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\nR3 b 0 1k\n.op\n"
    code = "const t = new Trials(parseDeck(text)); out = t.parts.map(p => [p.label, Array.from(p.values)]);"
    a = node(code, head + ".mc 4000 R1(5%) R2(5% gauss) R3(20 gauss)\n+ seed=3 target dc(v(b))\n.end")
    b = node(code, head + ".mc 4000 R1(5%) R2(5% gauss) R3(20 gauss) seed=3 target dc(v(b))\n.end")
    c = node(code, head + ".mc 4000 R1(5%) R2(5% gauss) R3(20 gauss) seed=4 target dc(v(b))\n.end")
    assert a == b and a != c
    r1, r2, r3 = (np.array(v) for _, v in a)
    assert 950 <= r1.min() < 955 and 1045 < r1.max() <= 1050 and r1.std() == pytest.approx(50 / 3**0.5, rel=0.05)
    assert r2.mean() == pytest.approx(1000, abs=4) and r2.std() == pytest.approx(50, rel=0.05)
    assert r3.std() == pytest.approx(20, rel=0.05)
    assert abs(np.corrcoef(r1, r2)[0, 1]) < 0.05


def test_yield_of_a_divider_against_theory():
    # b = R2/(R1+R2) with R1 alone uniform within 10 %: above 0.49 V while R1 < 1040.8, 70.4 % of the draws.
    text = "* t\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n.op\n.mc 4000 R1(10%) target dc(v(b))>0.49\n.end"
    r = node("out = await monteCarlo(parseDeck(text), null);", text)
    assert r["trials"] == 4000 and r["pass"] / 4000 == pytest.approx(0.704, abs=0.025)


def test_one_model_or_one_device():
    text = """* t
V1 a 0 1
R1 a b 1k
R2 a c 1k
D1 b 0 DM
D2 c 0 DM
.model DM D(IS=1e-14)
.op
.mc 50 {part}(30%) target dc(v(b)) dc(v(c))
.end"""
    run = "const r = await monteCarlo(parseDeck(text), null); out = r.targets.map(t => Array.from(t.got));"
    b, c = np.array(node(run, text.format(part="DM.IS")))
    assert np.ptp(b) > 1e-3 and np.array_equal(b, c)
    b, c = np.array(node(run, text.format(part="D1.IS")))
    assert np.ptp(b) > 1e-3 and np.ptp(c) < 1e-9
    b, c = np.array(node(run, text.format(part="D*.IS")))
    assert np.ptp(b) > 1e-3 and np.ptp(c) > 1e-3 and not np.array_equal(b, c)


@pytest.mark.parametrize("card, says", [
    (".mc 100 R9(5%) target dc(v(b))", "no part"),
    (".mc 100 R1(5%) R*(5%) target dc(v(b))", "twice"),
    (".mc 100 R1(120%) target dc(v(b))", "below 100 %"),
    (".mc 100 R1(0%) target dc(v(b))", "above 0"),
    (".mc 100 R1(5%) target dc(v(b))=0.5", "< or >"),
    (".mc 100 R1(5%) hello target dc(v(b))", "cannot read"),
    (".mc 1e9 R1(5%) target dc(v(b))", "trials"),
    (".mc 100 D1.BF(5%) target dc(v(b))", "does not give"),
    (".mc 100 R1(5%) target dc(v(q))", ".mc: no node"),
    (".mc 100 R1(5%) target tran(v(b),1m)", ".mc tran"),
    (".mc 100 V2(5%) target dc(v(b))", "plain DC"),
])
def test_a_bad_card_says_what_is_wrong(card, says):
    text = f"* t\nV1 a 0 1\nV2 z 0 SIN(0 1 1k)\nR1 a b 1k\nR2 b 0 1k\nR3 z 0 1k\nD1 b 0 DM\n.model DM D(IS=1e-14)\n.op\n{card}\n.end"
    assert says in node("new Trials(parseDeck(text)); out = {};", text).get("error", "")
