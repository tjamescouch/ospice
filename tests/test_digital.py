"""The analog-digital bridge (PLAN.md 5.2): each kind of port on its own, then the digital buck in closed loop."""
from __future__ import annotations

import functools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

import buck
import buck_reference
import chrome
import ngspice_oracle
import ospice
from test_schematic import node as schematic

BUCK = (ospice.HERE / "viewer" / "buck.cir").read_text()
ONE = 1 << 13                       # 1.0 in the controller's Q3.13
HALF = 0.5 / 25.6e6


@functools.lru_cache(maxsize=None)
def run(text: str) -> dict:
    p = subprocess.run(["node", "tests/run_digital.mjs"], input=text, text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def good(text: str) -> dict:
    r = run(text)
    assert "error" not in r, r["stack"]
    return r


def deck(circuit: str, ports: str, verilog: str, tran: str, clk: str = "1meg") -> str:
    top = re.search(r"module (\w+)", verilog)[1]
    return f"* t\n{circuit}\n.digital {top} clk={clk}\n{ports}\n.tran {tran}\n.verilog\n{verilog}\n.endverilog\n.end\n"


INVERTER = "module inv(input clk, input a, output q);\n assign q = ~a;\nendmodule"


# ---- Ports

def test_a_schmitt_trigger_oscillates_at_its_own_period():
    # The loop is asynchronous: nothing in it waits for the clock.
    r = good(deck("R1 q c 10k\nC1 c 0 1n\n.ic v(c)=0", ".a2d a v(c) vil=1.5 vih=3.5\n.d2a q v(q) lo=0 hi=5 rout=100 tr=0", INVERTER, "0.2u 200u"))
    flips = [t for t, v, x in r["digital"]["changes"]["q"]][1:]
    want = 10.1e3 * 1e-9 * (math.log(3.5 / 1.5) + math.log((5 - 1.5) / (5 - 3.5)))
    periods = np.diff(flips[2::2])
    assert len(periods) > 8
    assert np.allclose(periods, want, rtol=5e-4)


def test_a_threshold_without_hysteresis():
    r = good(deck("V1 c 0 SIN(2.5 2 10k)", ".a2d a v(c) vth=3.5\n.d2a q v(q)", INVERTER, "1u 200u"))
    flips = [t for t, v, x in r["digital"]["changes"]["q"] if t > 0]
    first = math.asin(0.5) / (2 * math.pi * 1e4)
    want = [first, 5e-5 - first, 1e-4 + first, 1.5e-4 - first]
    assert np.allclose(flips, want, atol=2e-8)


def test_a_differential_port():
    r = good(deck("V1 p 0 SIN(2 1 10k)\nV2 m 0 2.5", ".a2d a v(p,m) vth=0\n.d2a q v(q)", INVERTER, "1u 100u"))
    flips = [t for t, v, x in r["digital"]["changes"]["q"] if t > 0]
    first = math.asin(0.5) / (2 * math.pi * 1e4)
    assert np.allclose(flips, [first, 5e-5 - first], atol=2e-8)


def test_a_driver_has_slew_and_resistance():
    v = "module tick(input clk, input rst, output reg q);\n always @(posedge clk) if (rst) q <= 0; else q <= 1;\nendmodule"
    r = good(deck("R1 q 0 300", ".d2a q v(q) lo=1 hi=5 rout=100 tr=200n", v, "10n 4u"))
    t, y = np.array(r["time"]), np.array(r["traces"]["v(q)"])
    rise = 2.5e-6                   # reset covers the clocks at 0.5 and 1.5 us
    want = 0.75 * (1 + 4 * np.clip((t - rise) / 200e-9, 0, 1))
    late = t > 0.51e-6              # x, so halfway, until the first clock
    settled = t > 0.75e-6
    assert np.allclose(y[~late & (t < 0.49e-6)], 0.75 * 3, atol=1e-6)
    assert np.allclose(y[settled], want[settled], atol=1e-6)


def test_z_lets_go_and_x_is_halfway():
    v = "module bus(input clk, input en, output q, output u);\n reg never;\n assign q = en ? 1'b1 : 1'bz;\n assign u = never;\nendmodule"
    r = good(deck("V1 en 0 PULSE(5 0 5u 1n 1n 1m)\nR1 q 0 1k\nC1 q 0 1n\nR2 u 0 50", ".a2d en v(en)\n.d2a q v(q) rout=0.001 tr=0\n.d2a u v(u) hi=4 rout=50", v, "50n 10u"))
    t, q, u = np.array(r["time"]), np.array(r["traces"]["v(q)"]), np.array(r["traces"]["v(u)"])
    assert np.allclose(q[(t > 0) & (t < 4.9e-6)], 5, atol=1e-4)       # at 0 the logic has yet to start
    after = t > 5.1e-6
    assert np.allclose(q[after], 5 * np.exp(-(t[after] - 5.0005e-6) / 1e-6), atol=3e-3)
    assert np.allclose(u, 1)


def test_an_unknown_input_stays_unknown_between_the_thresholds():
    r = good(deck("V1 c 0 PWL(0 2.5 10u 2.5 20u 5)", ".a2d a v(c) vil=1 vih=4\n.d2a q v(q)", INVERTER, "1u 20u"))
    first, second = r["digital"]["changes"]["a"][:2]
    assert first[2] == 1 and second[1:] == [1, 0] and second[0] == pytest.approx(16e-6, abs=1e-8)


def test_a_converter_reads_on_its_signal():
    v = "module adc(input clk, input rst, input [11:0] d, output reg go, output q);\n assign q = d[11];\n always @(posedge clk) if (rst) go <= 0; else go <= ~go;\nendmodule"
    r = good(deck("V1 c 0 PWL(0 -1 100u 5)", ".a2d d v(c) bits=8 lo=0 hi=4 shift=2 on=go\n.d2a q v(q)", v, "1u 100u"))
    got = {round(t, 10): v for t, v, x in r["digital"]["changes"]["d"]}
    asked = [t for t, v, x in r["digital"]["changes"]["go"] if v]
    assert len(asked) > 45
    code = 0
    for t in asked:
        code = got.get(round(t, 10), code)
        assert code == 4 * min(255, max(0, math.floor((-1 + 6e4 * t) * 64)))


@pytest.mark.parametrize("change, says", [
    (("clk=25.6meg", ""), "needs clk"),
    (("r_gate[13]", "r_gate"), "say which"),
    (("r_gate[13]", "r_gate[16]"), "no bit 16"),
    (("r_gate[13]", "nothing"), "no port nothing"),
    (("v(g)", "v(nowhere)"), None),
    (("v(out) bits", "v(nowhere) bits"), "no node nowhere"),
    ((" on=r_soc[13]", ""), "needs on="),
    ((".digital buck", ".digital duck"), "duck"),
    (("reset=4", "reset=4 map=luts"), "use rtl or lut4"),
    ((".a2d in_v", "*"), "nothing drives in_v"),
    ((".tran 1u 3m", ".tran 1u 3m\n.mc 8 R*(5%)"), "do not run with .digital"),
])
def test_mistakes_are_named(change, says):
    assert change[0] in BUCK
    r = run(BUCK.replace(*change, 1).replace("3m\n", "20u\n"))
    if says is None:
        assert "error" not in r         # a driver may make a node of its own
    else:
        assert says in r["error"]


def test_the_python_engine_says_no():
    with pytest.raises(ValueError, match="viewer/spice.mjs only"):
        ospice.parse_deck(BUCK)


# ---- The buck

def test_the_deck_holds_what_sel2rtl_makes_of_the_sel_file():
    assert buck.deck(BUCK, buck.verilog()) == BUCK


def test_the_schematic_draws_and_edits_around_the_verilog():
    drawn = schematic(do="draw", decks=[BUCK])[0]
    assert drawn["drawn"] == drawn["deck"] and not drawn["overlaps"] and not drawn["through"]
    assert set(drawn["places"]) == {"vin", "m1", "d1", "l1", "c1", "resr", "rload", "iload"}
    steps = [["setValue", "l1", "33u"], ["connect", "sw", "out"], ["writePlaces", drawn["places"]]]
    text = schematic(do="edit", text=BUCK, steps=steps)["text"]
    assert "L1 sw sw 33u" in text and ".a2d in_v v(sw) bits=10" in text and ".d2a r_gate[13] v(g)" in text
    block = BUCK[BUCK.index(".verilog"):BUCK.index(".endverilog")]
    assert block in text and "*@ " in text[text.index(".endverilog"):]


def registers(r: dict) -> tuple[np.ndarray, dict]:
    """The converter's word before each clock out of reset, and each register after it."""
    changes = r["digital"]["changes"]
    edges = [t for t, v, x in changes["clk"] if v == 1][4:]

    def at(name: str, when: str) -> np.ndarray:
        log = changes[name]
        k = np.searchsorted([t for t, _, _ in log], edges, side="right" if when == "after" else "left") - 1
        assert not any(log[i][2] for i in k)
        v = np.array([log[i][1] for i in k])
        return np.where(v >= 1 << 15, v - (1 << 16), v)

    return at("in_v", "before"), {n: at(n, "after") for n in changes if n.startswith("r_")}


def test_every_register_is_sel2rtls_reference():
    from sel2rtl import slice as rtl
    v, regs = registers(good(BUCK))
    assert len(v) > 76_000 and len(set(v)) > 100
    want = rtl.reference_run(buck.design(), {"v": v / ONE})
    for name, trace in want.items():
        assert np.array_equal(regs[f"r_{name}"], trace), name


def test_every_register_is_icarus_verilogs():
    if not shutil.which("iverilog"):
        assert not os.environ.get("CI"), "CI has to install iverilog"
        pytest.skip("no iverilog")
    v, regs = registers(good(BUCK))
    names = list(regs)
    design = re.search(r"(?ms)^\.verilog\n(.*?)^\.endverilog", BUCK)[1]
    bench = f"""module tb;
  reg clk = 0, rst = 1; reg signed [15:0] in_v = 0, word[0:{len(v) - 1}]; integer k;
  {"".join(f"wire signed [15:0] {n}; " for n in names)}
  buck dut(.clk(clk), .rst(rst), .in_v(in_v), {", ".join(f".{n}({n})" for n in names)});
  initial begin
    $readmemh("in.hex", word);
    repeat (4) begin #1 clk = 1; #1 clk = 0; end
    rst = 0;
    for (k = 0; k < {len(v)}; k = k + 1) begin
      in_v = word[k]; #1 clk = 1; #1 clk = 0;
      $display("{" ".join("%0d" for _ in names)}", {", ".join(names)});
    end
  end
endmodule
"""
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in {"in.hex": "\n".join(f"{x & 0xffff:04x}" for x in v.tolist()), "all.v": design + bench}.items():
            with open(f"{tmp}/{name}", "w") as f:
                f.write(text)
        subprocess.run(["iverilog", "-g2012", "-o", "sim", "all.v"], cwd=tmp, check=True)
        out = subprocess.run(["vvp", "sim"], cwd=tmp, check=True, capture_output=True, text=True).stdout
    got = np.array([[int(x) for x in ln.split()] for ln in out.splitlines()])
    assert np.array_equal(got, np.array([regs[n] for n in names]).T)


def test_as_lut4s_it_does_the_same():
    short = BUCK.replace(".tran 1u 3m", ".tran 1u 0.3m")
    a, b = good(short), good(short.replace("reset=4", "reset=4 map=lut4"))
    assert b["digital"]["mapped"]["luts"] > 1000
    for name, log in a["digital"]["changes"].items():
        began = 7 * HALF                # flip-flops power up at 0 and registers at x, until reset is clocked in
        assert [c for c in log if c[0] > began] == [c for c in b["digital"]["changes"][name] if c[0] > began], name
    assert np.abs(np.subtract(a["traces"]["v(out)"], b["traces"]["v(out)"])).max() < 1e-9


@pytest.mark.parametrize("step, limit", [("1u", 5e-3 * 3.45), ("0.1u", 5e-3)])
def test_the_power_stage_against_ngspice(step, limit):
    # The same gate drive, replayed into ngspice. The first limit is test_ngspice.py's for .tran.
    r = good(BUCK.replace(".tran 1u", f".tran {step}"))
    points = ["0 12"]
    for t, v, x in r["digital"]["changes"]["r_gate"]:
        if t > HALF * 1.5:
            points += [f"{t:.12e} {0 if not v else 12}", f"{t + 20e-9:.12e} {0 if v else 12}"]
    analog = re.sub(r"(?ms)^\.verilog.*", "", BUCK)
    analog = "\n".join(ln for ln in analog.split("\n") if not re.match(r"\.(digital|a2d|d2a|tran)", ln))
    wave = "\n+ ".join(points)
    ng = ngspice_oracle.run(f"{analog}Rg g gd 5\nVg gd 0 PWL({wave})\n.tran 1e-6 3e-3\n.end\n", vt=ospice.VT_NOM, tran_refine=20)
    want = np.interp(r["time"], ng["tran"]["time"], ng["tran"]["v(out)"])
    gap = np.abs(np.array(r["traces"]["v(out)"]) - want)
    print("largest gap", gap.max(), "at", r["time"][gap.argmax()])
    assert gap.max() < limit


def test_the_closed_loop_against_difference_equations():
    r = good(BUCK)
    want = buck_reference.run(300, 2e-3 + 0.5e-6)
    t0 = r["digital"]["changes"]["r_soc"]
    start = [t for t, v, x in t0 if v][0] - 256 * 2 * HALF              # when the first ramp began
    t, got = np.array(r["time"]), np.array(r["traces"]["v(out)"])
    inside = (t > start) & (t < start + 299 * 256 * 2 * HALF)
    model = np.interp(t[inside], start + 2 * HALF * np.arange(1, len(want["v"]) + 1), want["v"])
    gap = np.abs(got[inside] - model)
    duty = [v / ONE for _, v, _ in r["digital"]["changes"]["r_d"]]
    print("largest gap", gap.max(), "at", t[inside][gap.argmax()], "rms", np.sqrt((gap ** 2).mean()), "duty", duty[-1], want["duty"][-1])
    assert gap.max() < 0.025                # the equations give the diode one fixed drop
    assert np.sqrt((gap ** 2).mean()) < 0.007


def test_it_regulates():
    r = good(BUCK)
    t, v = np.array(r["time"]), np.array(r["traces"]["v(out)"])
    assert abs(v[(t > 1.5e-3) & (t < 2e-3)].mean() - 3.3) < 0.02
    assert abs(v[t > 2.5e-3].mean() - 3.3) < 0.02
    assert v[t > 2e-3].min() > 2.9 and v.max() < 3.6


def test_in_a_browser():
    if not chrome.find():
        pytest.skip("no Chrome")
    page = chrome.run({"text": BUCK}, page="digital.html")
    assert "error" not in page, page
    r = good(BUCK)
    assert page["changes"] == r["digital"]["changes"]
    assert np.abs(np.subtract(page["v"], r["traces"]["v(out)"])).max() < 1e-9
