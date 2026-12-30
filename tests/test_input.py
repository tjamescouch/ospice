"""Everything a deck says is either done, as ngspice does it, or refused by name with its line. Nothing is dropped.

The decks that run are held to ngspice in both engines by tests/corpus/corpus.py. Each case here was once ignored
without a word, or crashed.
"""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "corpus"))
import corpus
import models
import ospice

RC = "R1 a b 1k\nC1 b 0 100n\n"
DIODE = "V1 a 0 5\nR1 a b 1k TC1=2m\nD1 b 0 DM\nR2 b 0 10k\n.model DM D(IS=1e-14 RS=5)\n"
RUNS = {
    "EXP": f"V1 a 0 EXP(1 3 .5m .3m 2m .4m)\n{RC}.tran 2u 4m",
    "EXP that never falls": f"V1 a 0 EXP(1 3 .5m .3m 1)\n{RC}.op\n.tran 2u 4m",
    "SFFM": f"V1 a 0 SFFM(1 2 1k 3 300)\n{RC}.op\n.tran 5u 4m",
    "SFFM, delay and phases": f"V1 a 0 SFFM(1 2 1k 3 300 .3005m 30 60)\n{RC}.op\n.tran 1u 4m",
    "SFFM, an index too large": f"V1 a 0 SFFM(1 2 1k 30 300)\n{RC}.tran 5u 4m",
    "current source with EXP": f"I1 0 b EXP(0 1m .1m .2m 1m .1m)\nR1 b 0 1k\nC1 b 0 100n\n.tran 20u 3m",
    "SIN without a frequency": f"V1 a 0 SIN(1 2)\n{RC}.tran 20u 4m",
    "SINE, no brackets": f"V1 a 0 DC 1 SINE 1 2 500\n{RC}.op\n.tran 20u 4m",
    "PULSE with edges of no length": f"V1 a 0 PULSE(0 1 .5m 0 0 1m 3m)\n{RC}.tran 50u 6m",
    "PULSE without a width": f"V1 a 0 PULSE(0 1 .5m .3m .4m)\n{RC}.tran 20u 4m",
    "AC without a size": f"V1 a 0 AC\n{RC}.ac dec 5 10 100k",
    "one frequency": f"V1 a 0 AC 1\n{RC}.ac lin 1 1k 1k",
    "sweep a resistor": DIODE + ".dc R1 100 2k 100\n.temp 60",
    "sweep the temperature": DIODE + ".dc TEMP -40 125 15",
    "sweep the temperature downwards": DIODE + ".dc temp 125 -40 -15",
    "sweep a source at temperatures": DIODE + ".dc V1 0 5 .5 temp 0 100 50",
    "sweep a resistor at voltages": DIODE + ".dc R1 500 2k 500 V1 1 5 2",
    "sweep the temperature, then go on": DIODE + ".dc temp 0 100 25\n.op",
    "a title that looks like a part": None,
    "a negative resistor": "V1 a 0 SIN(1 1 1k) AC 1\nR1 a b 1k\nR2 b 0 -3k TC1=1m\nR3 b 0 9k M=-2\nC1 b 0 .1u\n.temp 60\n.op\n.dc V1 -1 1 .5\n.ac dec 5 10 100k\n.tran 10u 2m",
    "sweep a resistor through zero": "V1 a 0 1\nR1 a b 1k\nR2 b 0 5\n.op\n.dc R2 -3k 3k 1500",
    ".temp before .options temp": DIODE + ".temp 80\n.options temp=27\n.op",
    ".temp after .options temp": DIODE + ".options temp=27\n.temp 80\n.op",
    "gmin": "V1 a 0 -5\nR1 a b 10meg\nD1 b 0 DM\n.model DM D(IS=1e-15)\n.options gmin=1e-9\n.op",
    "names ngspice knows by two spellings": "V1 a 0 2\nR1 a b 1k\nQ1 b b 0 QM\n.model QM NPN(IS=1e-15 PE=.8 ME=.4 CJE=2p PC=.6 MC=.4 CJC=1p CSUB=1p PS=.6 MS=.4)\nM1 b b 0 0 MM\n.model MM NMOS(U0=500 TOX=50n VTO=.6)\n"
        "D1 b 0 DM\n.model DM D(CJ=1p IK=1m VB=4 IB=1m)\nV2 a c AC 1\nR2 c b 1k\n.op\n.ac dec 3 1meg 10g",
    "POLY": "V1 a 0 1\nV2 b 0 2\nE1 c 0 POLY(2) a 0 b 0 1 2 3 .5 .25 .125\nR1 c 0 1k\nG1 d 0 POLY(1) c 0 0 1m 2u\nR2 d 0 1k\n.op\n.dc V1 -1 1 .25",
    "POLY of currents": "V1 a 0 3\nR1 a 0 1k\nF1 b 0 POLY(1) V1 1m 2 100\nR2 b 0 1k\nH1 c 0 POLY(1) V1 .5 1k\nR3 c 0 1k\n.op\n.dc V1 -1 1 .25",
    "VALUE": "V1 a 0 1\nR9 a 0 1k\nE1 c 0 VALUE={v(a)*2+v(a)^2}\nR1 c 0 1k\nG1 d 0 VALUE = {1m*v(c,a)}\nR2 d 0 1k\n.op\n.dc V1 -1 1 .25",
    "noise into a current source": "I1 0 a 1m AC 1\nR1 a 0 1k\nR2 a b 1k\nC1 b 0 100n\nR3 b 0 2k\n.noise v(b) I1 dec 5 10 100k",
    "a plain value before DC": "V1 a 0 5 DC 6 AC 1\nR1 a 0 1k\nV2 b 0 DC 5 DC 6\nR2 b 0 1k\n.op",
    "x is no suffix": "V1 a 0 1x\nR1 a 0 2kx\n.op",
}

# Sources that ngspice's versions read differently, and the same waveform in words that they all agree on. ospice follows 47.
# 45 has SFFM's two frequencies the other way round, and keeps a PULSE without a width up.
FM = "B1 a 0 V={{time > {td} ? 1 + 2*sin(6.283185307179586*1000*(time-{td}) + {c} + {mdi}*sin(6.283185307179586*300*(time-{td}) + {m})) : 0}}"
SPELLED = {
    "SFFM": FM.format(td=0, c=0, m=0, mdi=3),
    "SFFM, delay and phases": FM.format(td=0.3005e-3, c=math.radians(60), m=math.radians(30), mdi=3),
    "SFFM, an index too large": FM.format(td=0, c=0, m=0, mdi=1000 / 300),
    "PULSE without a width": "V1 a 0 PWL(0 0 .5m 0 .8m 1 1.2m 0)",
}


@pytest.mark.parametrize("what", SPELLED)
def test_a_source_against_its_formula_in_ngspice(what):
    card, rest = RUNS[what].split("\n", 1)
    spelled = f"* {what}\n{SPELLED[what]}\n{rest}\n.end\n"
    ref = corpus.oracle(spelled, 32)
    corpus.settled(spelled, corpus.oracle(spelled, 8), ref)
    for at in ref.values():          # the source is a B1 there
        at.update({"i(v1)": at.pop("i(b1)")} if "i(b1)" in at else {})
    for command in corpus.ENGINES.values():
        status, detail, ours = corpus.engine(command, f"* {what}\n{card}\n{rest}\n.end\n")
        assert status == "ok", detail
        for kind in ref:
            ratio, detail = corpus.gaps(kind, *ours[kind], ref[kind])[0]
            assert ratio <= 1, (command[0], detail, ratio)


@pytest.mark.parametrize("what", [w for w in RUNS if w not in SPELLED])
def test_against_ngspice(what):
    deck = f"* {what}\n{RUNS[what]}\n.end\n" if RUNS[what] else "Voltage divider, V1 over R1 and R2\nV1 a 0 5\nR1 a b 1k\nR2 b 0 2k\n.op\n.end\n"
    for engine, r in corpus.judge(deck).items():
        assert r["status"] == "ok", (engine, r["status"], r["detail"], r["ratio"])


BASE = "V1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n"        # lines 2 to 4
REFUSED = [
    # card, what the message names. The card is line 5.
    *[(c, c.split()[0]) for c in (".pz a 0 b 0 vol pz", ".tf v(b) V1", ".four 1k v(b)", ".step param x 1 2 1", ".disto dec 5 1 10", ".nonsense", ".meas tran x max v(b)", ".control",
                                  ".lib x.lib", ".endl", ".save_all", ".dc", ".dc V1 0 1", ".ac dec 5 1", ".tran 1n", ".noise v(b) V1 dec 5", ".sens")],
    (".dc V1 0 1 0", ".dc"), (".dc nosuch 0 1 .1", "nosuch"), (".dc C9 0 1 .1", "c9"), (".dc V1 0 1 .1 R9 1 2 1", "r9"), (".dc V1 0 1 .1 R2", ".dc"), (".ac foo 5 1 10", "foo"),
    (".noise v(nowhere) V1 dec 5 1 10", "nowhere"), (".noise v(b) V9 dec 5 1 10", "v9"), (".noise v(a,b) V1 dec 5 1 10", "a,b"), (".sens v(nowhere)", "nowhere"),
    (".ic v(nowhere)=1", "nowhere"), (".nodeset v(nowhere)=1", "nowhere"), (".ic i(L1)=1", "i(L1)=1"), (".tran 1n 1u uic 0 0 0 5", "5"),
    (".options scale=1u", "scale"), (".options rshunt=1g", "rshunt"), (".options wibble", "wibble"), (".options method=euler", "euler"),
    *[(f"V2 c 0 {w}\nR3 c 0 1", n) for w, n in (("AM(1 2 100 1k)", "AM"), ("TRNOISE(1m 1n 0 0)", "TRNOISE"), ("TRRANDOM(1 1n)", "TRRANDOM"), ("PWL FILE=x.csv", "FILE"), ("PWL(0 0 1m 1) r=0", "r=0"),
                                                ("PWL(0 0 1m)", "PWL"), ("PWL(1m 0 0 1)", "PWL"), ("SFFM(1 2 1k)", "SFFM"), ("1 Rser=5", "Rser"), ("5 foo", "foo"), ("SIN(0 1 1k) PULSE(0 1)", "PULSE"), ("SIN(0 x 1k)", "x"), ("DC", "DC"))],
    ("K1 L1 L2 .9", "l1"), ("L1 b 0 1u\nK1 L1 L9 .9", "l9"), ("L1 b 0 1u\nL2 c 0 1u\nK1 L1 L2 .9 3", "3"), ("L1 b 0 1u\nL2 c 0 1u\nK1 L1 L2 1.5", "1.5"),
    ("E1 c 0 TABLE {v(a)}=(0,0) (1,1)\nR3 c 0 1", "TABLE"), ("E1 c 0 LAPLACE {v(a)} {1/s}\nR3 c 0 1", "LAPLACE"), ("E1 c 0 a 0 2 TC1=1\nR3 c 0 1", "TC1"), ("G1 c 0 a 0 2 M=2\nR3 c 0 1", "M=2"),
    ("F1 c 0 V1 2 M=2\nR3 c 0 1", "M=2"), ("E1 c 0 POLY(2) a 0 1 2\nR3 c 0 1", "POLY"), ("E1 c 0 POLY(1) a 0 2\nR3 c 0 1", "POLY"), (".ac dec 5 10 1", "rise"), (".ac dec 5 0 10", "above zero"), ("E1 c 0 a", "incomplete"), ("X1", "incomplete"), ("E1 c 0 VALUE=\nR3 c 0 1", "VALUE"),
    (".sens v(0)", "v(0)"), (".noise v(gnd) V1 dec 5 1 10", "v(0)"), ("R3 b 0 -9k\n.noise v(b) V1 dec 5 1 10", "negative resistor r3"), ("R3 b 0 1k ac=2k", "ac=2k"), ("R3 b 0 1k noisy=0", "noisy=0"), (".tran 1u 2u\n.tran 1u 4u", "second .tran"), (".dc V1 0 1 .1\n.dc V1 0 2 .1", "second .dc"), (".ac dec 5 1 10\n.ac dec 5 1 10", "second .ac"),
    (".noise v(b) V1 dec 5 1 10\n.noise v(a) V1 dec 5 1 10", "second .noise"), (".sens v(a)\n.sens v(b)", "second .sens"), (".end\nR3 b 0 1k", "after .end: R3"),
    ("R1 a 0 5", "r1"), ("D1 b 0 DM\n.model DM D(BFF=1)", "BFF"), ("Q1 b b 0 QM\n.model QM NPN(TBF1=1m)", "TBF1"), ("J1 b 0 0 JM\n.model JM NJF(VTOTC=1m)", "VTOTC"),
    ("M1 b b 0 0 MM\n.model MM NMOS(THETA=.1)", "THETA"), ("S1 b 0 a 0 SM\n.model SM SW(VON=1)", "VON"), ("D1 b 0 DM\n.model DM D(IS=1n junk)", "junk"),
]


@pytest.mark.parametrize("card,names", REFUSED)
def test_refused_by_name(card, names):
    for engine, command in corpus.ENGINES.items():
        status, detail, _ = corpus.engine(command, f"* refused\n{BASE}{card}\n.op\n.end\n")
        assert status == "refused" and names.lower() in detail.lower(), (engine, status, detail)


def test_a_negative_resistor_by_hand():
    """1 V over 1k and -3k: 1.5 V in between. A size near zero keeps its sign, and a circuit that has one still has its other results."""
    for name, command in corpus.ENGINES.items():
        status, detail, ours = corpus.engine(command, f"* by hand\nV1 a 0 1\nR1 a b 1k\nR2 b 0 -3k\nI1 0 c 1\nR3 c 0 -1e-20\n.op\n.sens v(b)\n.end\n")
        assert status == "ok", (name, detail)
        assert abs(ours["op"][1]["v(b)"][0] - 1.5) < 1e-9 and -1e-14 < ours["op"][1]["v(c)"][0] < 0, name


SINGULAR = {
    "a ladder": "V1 a 0 1\nR1 a b 1k\nR2 b c -3k\nR3 c 0 2k",
    "one node": "I1 0 b 1m\nR1 b 0 1.1k\nR2 b 0 2.2k\nR3 b 0 -733.3333333333334",
    "exactly zero": "V1 a 0 1\nR1 a b 1k\nR2 b 0 -1k",
    "beside a floating island": "V1 a 0 1\nR1 a b 1k\nR2 b c -3k\nR3 c 0 2k\nR4 d e 1u\nI1 d e 1m",
    "beside a diode": "V1 a 0 1\nR1 a b 1k\nR2 b c -3k\nR3 c 0 2k\nR4 a d 1k\nD1 d 0 DM\n.model DM D(IS=1e-14)",
    "through a source": "V1 a 0 1\nR1 a b 1k\nV2 b x 0\nR2 x c -3k\nR3 c 0 2k",
    "a controlled source": "V1 a 0 1\nR1 a b 1.1k\nR2 b 0 2.2k\nG1 b 0 b 0 -1.3636363636363637m",
}


@pytest.mark.parametrize("what", SINGULAR)
def test_singular_equations_are_refused(what):
    """Rounding leaves a pivot of 1e-19 S or so here, and 1e15 V as the answer, unless it is called what it is."""
    for card in (".op", ".tran 1u 10u uic"):
        for name, command in corpus.ENGINES.items():
            status, detail, _ = corpus.engine(command, f"* singular\n{SINGULAR[what]}\n{card}\n.end\n")
            assert status == "unsolved" and ("no single solution" in detail or "D1" in SINGULAR[what]), (name, card, status, detail)


HARD = {        # solvable, though a pivot of the matrix is all but lost in rounding
    "nearly singular": ("V1 a 0 1\nR1 a b 1k\nR2 b c -3k\nR3 c 0 2000.000002", {"v(b)": -499999999.0, "v(c)": 1000000001.0}, 1e-6),
    "an island that GMIN holds": ("V1 a 0 1\nR1 a 0 1k\nR2 d e 1m\nR3 e f 2m\nI1 0 d 1n", {"v(d)": 1e-9 / 3e-12, "v(f)": 1e-9 / 3e-12}, 1e-6),
    "an island of a B source": ("V1 a 0 1\nR1 a 0 1k\nB1 d e I=1e4*V(d,e)\nI1 e d 1", {"v(a)": 1.0}, 1e-9),
    "tiny and huge resistors": ("V1 a 0 1\nR1 a b 1u\nR2 b c 1e12\nR3 c 0 1e12\nR4 b 0 1", {"v(b)": 1.0, "v(c)": .5}, 2e-6),
    "an island with a unity gain, driven": ("V1 a 0 1\nR9 a 0 1k\nR0 c b 700meg\nR1 d b 150g\nR2 e d 4g\nR3 y b 1.5u\nR4 e b 10g\nE6 e y e b 1\nI1 c b 1u",
                                            {"v(b)": 141.55966412868645, "v(c)": -558.0497010805572, "v(e)": 137.68219626378703}, 1e-6),   # by exact fractions
    "a unity gain in an island": ("V1 a 0 1\nR0 c b 4e-5\nR1 d b 6e11\nR2 e d 1e8\nG5 0 a a c 10\nE6 e y e b 1\nR6 y b 7e-10", {"v(a)": 1.0, "i(v1)": 10.0}, 1e-9),
}


@pytest.mark.parametrize("what", HARD)
def test_equations_that_are_nearly_singular_are_solved(what):
    parts, answers, tol = HARD[what]
    for name, command in corpus.ENGINES.items():
        status, detail, ours = corpus.engine(command, f"* hard\n{parts}\n.op\n.end\n")
        if name == "python" and "unity gain" in what and status == "unsolved":
            assert "no single solution" not in detail             # LAPACK's rounding decides whether Newton gets there, on each machine anew
            continue
        assert status == "ok", (name, detail)
        for key, value in answers.items():
            assert abs(ours["op"][1][key][0] - value) <= tol * abs(value), (name, key, ours["op"][1][key][0], value)


@pytest.mark.parametrize("what", HARD)
def test_equations_with_a_solution_are_not_called_singular(what):
    """Whatever Newton makes of them, and wherever it stands."""
    circuit = ospice.MNACircuit(ospice.parse_deck(f"* hard\n{HARD[what][0]}\n.op\n.end\n"))
    for x in (1.0, -1e3, 1e9):
        assert not circuit.equations.singular(np.full(circuit.dim, x)), x


def test_a_transient_that_needs_no_operating_point():
    """-3k and 2k across a capacitor fed by 1k: no DC solution, but with uic the capacitor takes 1 mA and nothing takes it away."""
    for name, command in corpus.ENGINES.items():
        status, detail, ours = corpus.engine(command, "* integrator\nV1 a 0 1\nR1 a b 1k\nR2 b c -3k\nR3 c 0 2k\nC1 b 0 1u\n.tran 10u 1m uic\n.end\n")
        assert status == "ok", (name, detail)
        assert abs(ours["tran"][1]["v(b)"][-1] - 1.0) < 1e-3, name


def workbench(deck, get):
    code = f"import {{simulate}} from './viewer/spice.mjs'; const r = simulate({json.dumps(deck)}); console.log(JSON.stringify({get}));"
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", code], text=True, capture_output=True, check=True, cwd=str(ospice.HERE)).stdout)


def test_the_workbench_has_noise_without_a_voltage_source():
    """4 k T R from 10 Hz to 1 MHz: 4.071 uV of 1k at 27 C. There is no input to refer it to."""
    noise = workbench("* current\nI1 0 b 1m\nR1 b 0 1k\n.op\n.end\n", "r.autoNoise")
    assert abs(noise["integratedRmsV"] / math.sqrt(4 * 1.380649e-23 * 300.15 * 1e3 * (1e6 - 10)) - 1) < 1e-5 and noise["inoise"] is None


def test_the_workbench_shows_the_current_of_a_negative_resistor():
    """1.5 V across -3k is -0.5 mA. Read as 1e-15 ohm, as sizes near zero are, it would be 1.5e15 A."""
    devices = workbench("* devices\nV1 a 0 1\nR1 a b 1k\nR2 b 0 -3k\n.op\n.end\n", "r.op.devices")
    assert abs(devices["r2"]["i"] + .5e-3) < 1e-12 and abs(devices["r2"]["v"] - 1.5) < 1e-9 and abs(devices["r2"]["p"] + .75e-3) < 1e-12


def test_a_coil_across_a_source_needs_uic():
    """The current around the loop has no single value at DC, so no operating point is made up. It has one from a start at zero."""
    deck = "* loop\nV1 a 0 SIN(0 1 1k)\nL1 a 0 1m\nR1 a 0 1k\nV2 c 0 5\nR2 c b 1k\nR3 b 0 1k\n.tran 10u 1m%s\n.end\n"
    for name, command in corpus.ENGINES.items():
        status, detail, _ = corpus.engine(command, deck % "")
        assert status == "unsolved" and re.search(r"at i\((l1|v1)\):", detail), (name, detail)
        status, detail, ours = corpus.engine(command, deck % " uic")
        assert status == "ok" and max(abs(ours["tran"][1]["v(b)"][1:] - 2.5)) < 1e-9, (name, detail)


def test_a_refusal_gives_the_line():
    deck = "Title\n* comment\n\n.subckt CELL p\nR1 p 0 1k\nR2 p\n+ 0 2k wibble\n.ends\nV1 a 0 1\nX1 a CELL\n.op\n.end\n"
    for command in corpus.ENGINES.values():
        assert "line 6" in corpus.engine(command, deck)[1]
        assert "line 11" in corpus.engine(command, deck.replace(" wibble", "").replace(".op", ".wibble"))[1]


def test_what_is_only_about_output_or_effort_is_accepted():
    more = (".print dc v(b)\n.plot v(b)\n.save all\n.probe v(b)\n.width out=80\n.title Mine\n.options acct noacct list reltol=1e-4 abstol=1p itl1=200 post savecurrents\n"
            "D1 b 0 DM\n.model DM D(IS=1e-14 mfg=ACME Iave=1 Vpk=20 TRS1=0 BV_MAX=50)\n.op\n")
    for name, command in corpus.ENGINES.items():
        assert corpus.engine(command, f"* fine\n{BASE}{more}.end\n")[0] == "ok", name


def test_the_default_times_of_exp_are_steps_of_tran():
    """corpus.py gives ngspice a finer step, which would change them. ngspice-47: TD1 = TAU1 = TAU2 = tstep, TD2 = TD1 + tstep."""
    read = lambda spec: [corpus.engine(c, f"t\nV1 a 0 EXP({spec})\nR1 a 0 1\n.tran 10u 200u\n.end\n")[2]["tran"][1]["v(a)"] for c in corpus.ENGINES.values()]
    ref = corpus.ngspice_oracle.parse_raw(corpus.ngspice_oracle._batch("t\nV1 a 0 EXP(1 3)\nR1 a 0 1\n.tran 10u 200u 0 .01u\n.end\n", raw=True)[0])[0]["data"]
    for ours, spelt in zip(read("1 3"), read("1 3 10u 10u 20u 10u")):
        assert abs(ours - spelt).max() < 1e-12
        assert abs(ours - corpus.np.interp(corpus.np.arange(21) * 1e-5, ref["time"], ref["v(a)"])).max() < 1e-3


def test_both_engines_have_the_same_tables():
    js = subprocess.run(["node", "--input-type=module", "-e", f"import * as m from {json.dumps(str(ospice.HERE / 'viewer' / 'models.mjs'))}; "
                         "process.stdout.write(JSON.stringify([m.READ, m.REFUSED, m.ALIASES, m.NOTES, m.OPTIONS]))"], capture_output=True, text=True, check=True).stdout
    plain = lambda o: {k: plain(v) for k, v in o.items()} if isinstance(o, dict) else sorted(o) if isinstance(o, (set, frozenset, list)) else o
    assert [plain(o) for o in json.loads(js)] == [plain(o) for o in (models.READ, models.REFUSED, models.ALIASES, models.NOTES, models.OPTIONS)]


@pytest.mark.parametrize("device,kind", [("Diode", "d"), ("BJT", "q"), ("Mos1", "m"), ("JFET", "j"), ("Switch", "sw"), ("CSwitch", "csw")])
def test_every_model_parameter_of_ngspice_has_a_place(device, kind):
    """ngspice's own list: each name is read, another spelling of one that is read, refused, or a note that changes nothing."""
    log = corpus.ngspice_oracle._batch(f"t\nV1 a 0 1\nR1 a 0 1\n.control\ndevhelp {device}\n.endc\n.end\n", raw=False)[1]
    names = re.findall(r"^\s*\d+\s+(\S+)\s+(?:in|inout)\s", log.split("Model Parameters")[1].split("Instance Parameters")[0], flags=re.M)
    assert len(names) >= 5
    polarity = {"d", "npn", "pnp", "nmos", "pmos", "njf", "pjf", "sw", "csw"} - ({"d"} if kind == "q" else set())
    assert [n for n in names if n.lower() not in polarity | set(models.READ[kind]) | set(models.REFUSED[kind]) | set(models.ALIASES[kind]) | set(models.NOTES[kind])] == []


@pytest.mark.parametrize("circuit,names", [
    ("V1 a 0 1\nV2 a 0 2\nR1 a 0 1k", {"i(v1)", "i(v2)"}),                    # two sources fight: no current settles it
    ("V1 a 0 1\nV2 a 0 1\nR1 a 0 1k", {"i(v1)", "i(v2)"}),                    # they agree, but share the current in no particular way
    ("V1 a 0 1\nR1 a 0 1k\nL1 a c 1m\nL2 c a 1m\nR2 c 0 1k", {"i(l1)", "i(l2)"}),
    ("V1 a 0 1\nR1 a b 1k\nB1 b 0 I=v(b)>0.5?1m:-1m", {"v(b)"}),               # its current jumps past the answer
])
def test_a_circuit_without_an_answer_names_the_place(circuit, names):
    for engine, command in corpus.ENGINES.items():
        status, detail, _ = corpus.engine(command, f"* stuck\n{circuit}\n.op\n.end\n")
        assert status == "unsolved" and any(f"at {n}:" in detail for n in names), (engine, status, detail)
