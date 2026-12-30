"""The schematic editor (PLAN.md 5.1): the drawing against the netlist, and what each edit does to the text."""
from __future__ import annotations

import json
import pathlib
import re
import subprocess

import pytest

import chrome
import fuzz_decks
import ospice

PRESETS = dict(re.findall(r"^  (\w+): `(.*?)`,?$", (ospice.HERE / "viewer" / "index.html").read_text(), flags=re.M | re.S))


def node(**job):
    p = subprocess.run(["node", "tests/run_schematic.mjs"], input=json.dumps(job), text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def edit(text: str, *steps) -> str:
    out = node(do="edit", text=text, steps=steps)
    assert "error" not in out, out
    return out["text"]


SWITCHES = """* a switch with four pins, one worked by a current, and both kinds of expression source
V1 a 0 10
VC k 0 PULSE(0 5 1u 1u 1u 5u 12u)
S1 a b k 0 SW1
R1 b s 1k
VS s 0 0
W1 a c VS SW2
R2 c 0 1k
B1 d 0 V=v(b)*2
R3 d 0 1k
B2 0 e I=v(c)/1k
R4 e 0 1k
.model SW1 SW(VT=2.5 VH=0.5 RON=10 ROFF=10meg)
.model SW2 CSW(IT=2m IH=1m RON=10 ROFF=10meg)
.tran 50n 24u
.end"""


def corpus() -> list[str]:
    return [*PRESETS.values(), SWITCHES, *(fuzz_decks.deck(i).text for i in range(250))]


def test_the_drawing_is_the_netlist():
    decks = corpus()
    out = node(do="draw", decks=decks)
    assert "error" not in out, out
    named = 0
    for text, r in zip(decks, out):
        assert r["drawn"] == r["deck"], text
        assert not r["overlaps"] and not r["through"], text
        named += r["named"] > 0
    # A net with no way through gets its name at each pin. That has to stay rare.
    assert named <= 0.05 * len(decks)


def test_it_stays_put_once_its_places_are_written():
    decks = list(PRESETS.values())
    first = node(do="draw", decks=decks)
    kept = [edit(t, ["writePlaces", r["places"]]) for t, r in zip(decks, first)]
    again = node(do="draw", decks=kept)
    for a, b, text, new in zip(first, again, decks, kept):
        assert b["places"] == a["places"] and b["drawn"] == a["deck"]
        assert [ln for ln in new.split("\n") if not ln.startswith("*@")] == text.split("\n")
        assert edit(new, ["writePlaces", a["places"]]) == new


def test_a_hand_written_pile_is_spread_out():
    text = PRESETS["bridge_zener"].replace(".end", "*@ rsrc=0,0,0 rgnd=0,0,90 d1=10,0,180 d2=3,-4,270m d3=0,0,0\n.end")
    r = node(do="draw", decks=[text])[0]
    assert r["drawn"] == r["deck"] and not r["overlaps"]


def test_cutting_a_wire_parts_the_net_there():
    decks = [PRESETS[k] for k in ("bridge_zener", "bjt_amp", "ring_osc", "opamp_opt", "transformer")]
    cuts = node(do="cut", decks=decks)
    assert "error" not in cuts, cuts
    assert len(cuts) > 60
    for c in cuts:
        a, b = c["sides"]
        assert sorted(a + b) == c["all"]
        want = sorted([g for g in c["before"] if g != c["all"]] + [s for s in (a, b) if s])
        assert c["after"] == want


NETLIST = """* mine
* a comment above
V1 in 0 PULSE(0 5 0 1n 1n
+ 5u 10u) ; the drive
R1 in   mid 4.7k      ; keep  me
* between
C1 mid GND 10n $ dollar
R2 mid out {rl}
M1 out in 0 0 NM W=10u
* inside a continuation
+ L=1u ; size
L1 out 0 1m
L2 far 0 1m
K1 L1 L2 0.9
.param rl=2k
.model NM NMOS(VTO=0.7)
.tran 1u 10u
.optimize R1(1k..10k) target tran(v(mid), 5u)=1 tran(V( out ),5u)<2 ; v(mid) here stays
.end
v(mid) after the end
"""


def rest(text: str, *changed: str) -> list[str]:
    return [ln for ln in text.split("\n") if not any(c in ln for c in changed)]


@pytest.mark.parametrize("name, value, before, after", [
    ("r1", "10k", "R1 in   mid 4.7k      ; keep  me", "R1 in   mid 10k      ; keep  me"),
    ("r2", "3k", "R2 mid out {rl}", "R2 mid out 3k"),
    ("c1", "{2*rl}", "C1 mid GND 10n $ dollar", "C1 mid GND {2*rl} $ dollar"),
    ("k1", "0.5", "K1 L1 L2 0.9", "K1 L1 L2 0.5"),
    ("m1", "NM W=20u L=1u", "M1 out in 0 0 NM W=10u", "M1 out in 0 0 NM W=20u"),
    ("v1", "PULSE(0 5 0 1n 1n 5u 20u)", "+ 5u 10u) ; the drive", "+ 5u 20u) ; the drive"),
])
def test_a_value_changes_in_place(name, value, before, after):
    assert before in NETLIST
    assert edit(NETLIST, ["setValue", name, value]) == NETLIST.replace(before, after)
    assert node(do="value", text=edit(NETLIST, ["setValue", name, value]), name=name) == value


def test_an_expression_is_one_value_whatever_its_spaces():
    text = "t\n.param r=1k\nV1 a 0 1\nR1 a b {r * 2} ; load\nX1 b 0 cell PARAMS: w={r + 1}\n.subckt cell p q PARAMS: w=1\nR1 p q {w}\n.ends\n.op\n.end\n"
    assert node(do="value", text=text, name="r1") == "{r * 2}"
    assert edit(text, ["setValue", "r1", "{r / 2}"]) == text.replace("{r * 2}", "{r / 2}")
    assert edit(text, ["setValue", "r1", "3k"]) == text.replace("{r * 2}", "3k")
    assert edit(text, ["connect", "a", "b"]) == text.replace("R1 a b", "R1 a a").replace("X1 b", "X1 a")       # PARAMS: is no node


def test_a_source_becomes_another_across_lines():
    new = edit(NETLIST, ["setValue", "v1", "DC 3"])
    assert node(do="value", text=new, name="v1") == "DC 3"
    assert "; the drive" in new and rest(new, "V1", "+") == rest(NETLIST, "V1", "+")


def test_connecting_renames_one_net_everywhere_it_counts():
    new = edit(NETLIST, ["connect", "out", "mid"])
    assert "R1 in   out 4.7k      ; keep  me" in new and "C1 out GND 10n $ dollar" in new and "R2 out out {rl}" in new
    assert "tran(v(out), 5u)=1 tran(V( out ),5u)<2 ; v(mid) here stays" in new
    assert new.endswith("v(mid) after the end\n")
    grounded = edit(NETLIST, ["connect", "mid", "0"])
    assert "R1 in   0 4.7k" in grounded and "C1 GND" not in grounded.replace("C1 0 GND", "")


def test_a_named_net_outlives_a_made_up_one():
    new = edit(NETLIST, ["addPart", "R"], ["connect", "n1", "out"], ["connect", "in", "n2"])
    assert "R3 out in 1k" in new
    assert new.replace("R3 out in 1k\n", "") == NETLIST


def test_adding_and_removing():
    new = edit(NETLIST, ["addPart", "V"], ["addPart", "C"], ["addPart", "Q"])
    assert "K1 L1 L2 0.9\nV2 n1 0 DC 1\nC2 n2 n3 100n\nQ1 n4 n5 n6 npn_default\n" in new
    assert edit(new, ["removePart", "v2"], ["removePart", "c2"], ["removePart", "q1"]) == NETLIST
    gone = edit(NETLIST, ["removePart", "m1"])
    assert "M1" not in gone and "* inside a continuation" in gone and "L=1u" not in gone
    assert node(do="edit", text=NETLIST, steps=[["removePart", "l1"]])["error"] == "L1 is used by K1"
    placed = edit(NETLIST, ["writePlaces", {"r1": dict(x=0, y=0, r=90, m=False), "r2": dict(x=50, y=0, r=0, m=True)}])
    assert "*@ r1=0,0,90 r2=50,0,0m\n.end" in placed
    assert "*@ r2=50,0,0m\n.end" in edit(placed, ["removePart", "r1"])


def test_new_parts_solve():
    new = edit("* empty\n.op\n.end\n", ["addPart", "V"], ["addPart", "R"], ["addPart", "R"], ["connect", "n1", "n2"], ["detach", [["r2", 0]]])
    nets = node(do="nets", text=new)
    assert ["r1.0", "v1.0"] in nets and ["r2.0"] in nets
    text = edit(new, ["connect", "n3", "n4"])
    assert "error" not in node(do="nets", text=text)
    assert ospice.simulate(text)["op"]["values"]["v(n1)"] == pytest.approx(1.0)


def test_mouse_and_keyboard():
    if not chrome.find():
        pytest.skip("no Chrome")
    out = chrome.run({}, page="schematic.html")
    assert out["steps"], out
    bad = {k: v for k, v in out["steps"].items() if v is not True}
    assert not bad, bad
