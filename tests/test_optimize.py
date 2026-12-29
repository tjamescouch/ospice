""".optimize (PLAN.md 4.1) in both engines: gradients, two syntheses checked from outside, and honest failure."""
from __future__ import annotations

import json
import math
import re
import subprocess

import numpy as np
import pytest

import ngspice_oracle
import optimize
import ospice

PRESETS = dict(re.findall(r"^  (\w+): `(.*?)`,?$", (ospice.HERE / "viewer" / "index.html").read_text(), flags=re.M | re.S))


def node(**job) -> dict | list:
    p = subprocess.run(["node", "tests/run_optimize.mjs"], input=json.dumps(job), text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def python_optimize(text: str) -> dict:
    r = ospice.simulate(text)
    out = dict(optimize=r["optimize"])
    if "ac" in r:
        out |= dict(freq=r["ac"]["freq"], db=20.0 * np.log10(np.abs(r["ac"]["traces"]["v(out)"])))
    return out


def browser_optimize(text: str) -> dict:
    out = node(do="optimize", text=text)
    assert "error" not in out, out
    return out


def python_measure(text: str, u) -> tuple:
    deck = ospice.parse_deck(text)
    return optimize.Problem(deck, *deck.optimize).measure(np.asarray(u, float), grad=True, search=True)


def browser_measure(text: str, u) -> tuple:
    return tuple(node(do="measure", text=text, u=list(u)))


both = pytest.mark.parametrize("engine", [python_optimize, browser_optimize], ids=["python", "browser"])
measures = pytest.mark.parametrize("measure", [python_measure, browser_measure], ids=["python", "browser"])

MIXED = """* every kind of target, and every kind of part
Vdd vdd 0 {vdd}
Vin g 0 DC 1.4 AC 1 PULSE(1.4 1.5 1u 1u 1u 1m 2m)
Rd vdd out {rd}
Cl out 0 {cl}
Ll out o2 {ll}
Rl o2 0 40k
D1 out vdd dd
M1 out g 0 0 m W={w} L=2u
.model m NMOS(VTO=0.7 KP=1e-4 LAMBDA=0.02 CGDO=1e-9)
.model dd D(IS=1e-14 CJO=2p)
.ac dec 10 100 1g
.tran 0.2u 20u
.optimize Rd(1k..100k) Cl(1p..1n) Ll(1u..1) M1.W(2u..200u) Vdd(0..9)
+ target ac_db(v(out), 1meg)=0 ac_phase(v(out), 1meg)=100 ugf(v(out))=1meg pm(v(out))=60 dc(v(out))=2 tran(v(out), 5u)=2
.end"""
AT = dict(rd=8e3, cl=2e-11, ll=1e-3, w=2e-5, vdd=5.0)
U = [math.log(8e3), math.log(2e-11), math.log(1e-3), math.log(2e-5), 5.0 / 9.0]


@measures
def test_gradients_match_differences_of_whole_simulations(measure):
    text = MIXED.format(**AT)
    got, grad = map(np.array, measure(text, U))
    for k, h in enumerate([1e-4] * 5):
        step = np.eye(5)[k] * h
        diff = (np.array(measure(text, U + step)[0]) - np.array(measure(text, U - step)[0])) / (2 * h)
        size = np.max(np.abs(grad), axis=1)
        assert np.all(np.abs(grad[:, k] - diff) < 1e-5 * size + 1e-9), (k, grad[:, k], diff)


def test_both_engines_measure_the_same():
    (a, da), (b, db) = python_measure(MIXED.format(**AT), U), browser_measure(MIXED.format(**AT), U)
    assert np.allclose(a, b, rtol=1e-7, atol=0) and np.allclose(da, db, rtol=1e-5, atol=1e-7 * np.max(np.abs(da), axis=1, keepdims=True))


@both
def test_a_fourth_order_chebyshev_filter_is_synthesized(engine):
    """Six gains are asked for; the whole curve must then be the ideal one, 1 dB of ripple and all."""
    r = engine(PRESETS["cheby_opt"])
    assert r["optimize"]["met"], r["optimize"]
    x = np.asarray(r["freq"]) / 1e3
    t4 = 8 * x**4 - 8 * x**2 + 1
    e2 = 10**0.1 - 1
    ideal = -10 * np.log10((1 + e2 * t4**2) / (1 + e2))
    seen = x < 10                                    # beyond this the op-amps' finite gain shows
    assert np.max(np.abs(np.asarray(r["db"]) - ideal)[seen]) < 1e-3


@both
def test_op_amp_compensation_meets_its_margin_in_ngspice(engine):
    """The sized amplifier is measured by ngspice, which knows nothing of the optimizer."""
    text = PRESETS["opamp_opt"]
    before, r = margin(text), engine(text)["optimize"]
    assert r["met"], r
    assert before[1] < 45.0                          # it needed the compensation
    v = r["values"]
    f, pm, db = margin(text.replace("Rz y z 100\n", f"Rz y z {v['rz']:.9g}\n").replace("Cc z out 0.2p\n", f"Cc z out {v['cc']:.9g}\n"))
    assert abs(f / 1e7 - 1) < 2e-3 and abs(pm - 65) < 0.1 and db > 60, (f, pm, db)


def margin(text: str) -> tuple[float, float, float]:
    """ngspice's unity-gain frequency, phase margin and gain at 100 Hz."""
    deck = re.sub(r"^\.optimize.*\n(\+.*\n)*", "", text, flags=re.M).replace("dec 40 10 1g", "dec 200 10 1g")
    ac = ngspice_oracle.run(deck, vt=ospice.VT_NOM)["ac"]
    f, H = ac["frequency"].real, ac["v(out)"]
    ln, ph = np.log(np.abs(H)), np.degrees(np.unwrap(np.angle(H)))
    k = int(np.flatnonzero((ln[:-1] >= 0) & (ln[1:] < 0))[0])
    t = ln[k] / (ln[k] - ln[k + 1])
    return f[k] * (f[k + 1] / f[k]) ** t, 180 + ph[k] + t * (ph[k + 1] - ph[k]) - 180 * round(ph[0] / 180), 20 * ln[np.argmin(np.abs(f - 100))] / math.log(10)


@both
def test_bias_and_time_targets(engine):
    r = engine("""* a divider's voltage, and an RC's delay
V1 a 0 PULSE(0 1 0 1n 1n 1 2)
R1 a out 1k
C1 out 0 1n
V2 b 0 5
R2 b c 1k
R3 c 0 1k
.tran 1u 100u
.optimize C1(1n..1u) R3(10..100k) target tran(v(out), 50u)=0.5 dc(v(c))=3.3
.end""")["optimize"]
    assert r["met"], r
    assert abs(r["values"]["c1"] / (50e-6 / (1e3 * math.log(2))) - 1) < 5e-3
    assert abs(r["values"]["r3"] / (1e3 * 3.3 / 1.7) - 1) < 2e-3


@both
def test_an_impossible_target_is_reported_as_missed(engine):
    r = engine("""* a divider cannot amplify
V1 a 0 DC 1 AC 1
R1 a out 1k
R2 out 0 1k
.ac dec 1 1 10
.optimize R2(1..1meg) target ac_db(v(out), 1)=6 ac_db(v(out), 1)<10
.end""")["optimize"]
    assert not r["met"] and [t["met"] for t in r["targets"]] == [False, True]
    assert r["values"]["r2"] == pytest.approx(1e6)    # as close as the range allows


@pytest.mark.parametrize("line, why", [
    ("R1(1..2)", "needs parts and targets"),
    ("R1 target dc(v(out))=1", "cannot read 'R1'"),
    ("R1(2..1) target dc(v(out))=1", "is empty"),
    ("R9(1..2) target dc(v(out))=1", "no part 'r9'"),
    ("R1(1..2) target dc(v(nowhere))=1", "no node 'nowhere'"),
    ("R1(1..2) target gain(v(out))=1", "no target 'gain'"),
    ("R1(1..2) target ac_db(v(out))=1", "needs a frequency"),
    ("R1(1..2) target tran(v(out), 1)=1", "needs a .tran"),
    ("R1(1..2) target dc(v(out))=1 and more", "cannot read 'and more'"),
])
def test_a_bad_directive_says_what_is_wrong(line, why):
    text = f"* bad\nV1 a 0 1\nR1 a out 1k\nR2 out 0 1k\n.optimize {line}\n.end"
    with pytest.raises(ValueError, match=re.escape(why)):
        ospice.simulate(text)
    assert why in node(do="optimize", text=text)["error"]


def test_the_browser_minimiser_stops_at_its_bounds():
    x = node(do="bounded", text="")
    assert x[1:] == [-1, 1]
    assert abs(2 * (x[0] - 0.3) + 4 * (x[0] + 1) ** 3) < 1e-6      # the rest is a minimum along the edge


def test_writing_values_leaves_the_rest_of_the_netlist_alone():
    text = """R title line, not a resistor
* R1 in a comment
r1   in out  10k   ; keep me
C1 out 0
+ 1n $ and me
V1 in 0 DC 5 AC 1
V2 b 0 3.3
V3 c 0 AC 1
M1 out in 0 0 nch
+ W=10u L = 1u
E1 e 0 out 0 {gain}
.subckt amp a b
R1 a b 1k
R7 a b 1k
.ends
.optimize R1(1..2) target dc(v(out))=1
.end
R1 after the end"""
    lines = text.splitlines()
    lines[0] = "a title line"
    text = "\n".join(lines)
    r = node(do="edit", text=text, values={"r1": 4700, "c1": 2.2e-9, "v1": 1.5, "v2": 2.0, "v3": -1, "m1.w": 2.5e-5, "m1.l": 2e-6, "e1": 3e6, "r7": 5})
    want = text
    for a, b in (("10k ", "4.7k "), ("+ 1n", "+ 2.2n"), ("DC 5", "DC 1.5"), ("0 3.3", "0 2"), ("c 0 AC", "c 0 DC -1 AC"), ("W=10u", "W=25u"), ("L = 1u", "L = 2u"), ("{gain}", "3meg")):
        assert want.count(a) == 1
        want = want.replace(a, b)
    assert r == {"text": want, "missing": ["r7"]}
