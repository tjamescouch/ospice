"""Seeded random SPICE decks for the ngspice differential corpus.

    deck(i)  -> Case(index, family, analysis, text)      i in range(COUNT)

Every deck solves .op plus one of .dc / .ac / .tran / .noise. Families and analyses cycle with
coprime periods, so each family meets each analysis about nine times in 250 decks. A deck is a
function of its index alone.

Component values hang off one time scale T0 and one impedance Z0 per deck, so a transient
always resolves its own time constants, and biasing keeps devices inside the region both
simulators model. What the corpus leaves out is listed in README.md ("What ngspice checks").
"""
from __future__ import annotations

from dataclasses import dataclass
import random

COUNT = 250
ANALYSES = ("dc", "ac", "tran", "noise")


@dataclass(frozen=True)
class Case:
    index: int
    family: str
    analysis: str
    text: str


class Gen:
    def __init__(self, seed: str, analysis: str):
        self.r = random.Random(seed)
        self.analysis = analysis
        self.lines: list[str] = []
        self.models: list[str] = []
        self.n = 0
        self.T0 = 10.0 ** self.r.uniform(-6.0, -3.0)
        self.Z0 = 10.0 ** self.r.uniform(2.3, 3.7)

    def u(self, lo: float, hi: float) -> float:
        return self.r.uniform(lo, hi)

    def log(self, lo: float, hi: float) -> float:
        return lo * (hi / lo) ** self.r.random()

    def add(self, kind: str, *rest) -> str:
        self.n += 1
        name = f"{kind}{self.n}"
        self.lines.append(" ".join([name, *(x if isinstance(x, str) else f"{x:.5g}" for x in rest)]))
        return name

    def model(self, name: str, kind: str, **p: float) -> str:
        self.models.append(f".model {name} {kind}(" + " ".join(f"{k}={v:.5g}" for k, v in p.items()) + ")")
        return name

    def res(self, a: str, b: str, lo: float = 0.3, hi: float = 3.0) -> None:
        self.add("R", a, b, self.Z0 * self.log(lo, hi))

    def cap(self, a: str, b: str, lo: float = 0.03, hi: float = 0.3) -> None:
        self.add("C", a, b, self.T0 / self.Z0 * self.log(lo, hi))

    def ind(self, a: str, b: str, lo: float = 0.03, hi: float = 0.3) -> str:
        return self.add("L", a, b, self.T0 * self.Z0 * self.log(lo, hi))

    def source(self, a: str, b: str, dc: float, swing: float) -> str:
        """The driven source: DC bias, AC 1, and for .tran a sine, pulse or PWL about the bias."""
        wave = ""
        if self.analysis == "tran":
            kind = self.r.choice(("SIN", "PULSE", "PWL"))
            per = 4.0 * self.T0
            lo, hi = dc - swing, dc + swing
            if kind == "SIN":
                wave = f"SIN({dc:.5g} {swing:.5g} {1.0 / per:.5g})"
            elif kind == "PULSE":
                edge = per * self.u(0.04, 0.10)
                wave = f"PULSE({lo:.5g} {hi:.5g} {0.1 * per:.5g} {edge:.5g} {edge:.5g} {0.4 * per:.5g} {per:.5g})"
            else:
                wave = f"PWL(0 {dc:.5g} {0.2 * per:.5g} {hi:.5g} {0.9 * per:.5g} {lo:.5g} {1.5 * per:.5g} {dc:.5g})"
        return self.add("V", a, b, wave or f"DC {dc:.5g} AC 1")

    def finish(self, title: str, src: str, out: str, sweep: tuple[float, float]) -> str:
        a = self.analysis
        f0 = 1.0 / (2.0 * 3.141592653589793 * self.T0)
        if a == "dc":
            lo, hi = sweep
            card = f".dc {src} {lo:.5g} {hi:.5g} {(hi - lo) / 24.0:.5g}"
        elif a == "tran":
            card = f".tran {4.0 * self.T0 / 400.0:.6g} {8.0 * self.T0:.6g}"
        else:
            # ngspice's .noise and .ac place `dec` points differently unless the span is whole decades.
            f_lo = float(f"{f0 / 300:.3g}")
            f_hi = f_lo * 1e5 if a == "noise" else f0 * 300 * self.u(1, 9)
            grid = self.r.choice((f"dec 5 {f_lo:.5g} {f_hi:.5g}",
                                  f"oct 2 {f0 / 100:.5g} {f0 * 100 * self.u(1, 2):.5g}",
                                  f"lin 21 {f0 / 10:.5g} {f0 * 10:.5g}"))
            card = f".ac {grid}" if a == "ac" else f".noise v({out}) {src} {grid}"
        return "\n".join([f"* {title}", *self.lines, *self.models, ".op", card, ".end", ""])


def _ladder(g: Gen) -> str:
    v = g.u(1.0, 10.0)
    src = g.source("in", "0", v, 0.8 * v)
    prev = "in"
    for i in range(g.r.randint(2, 6)):
        node = f"n{i}"
        g.res(prev, node)
        shunt = g.r.choice("RCLB")
        if shunt == "R":
            g.res(node, "0", 1.0, 10.0)
        elif shunt == "C":
            g.cap(node, "0")
        elif shunt == "L":
            g.ind(node, f"m{i}"); g.res(f"m{i}", "0")
        else:
            g.cap(prev, node); g.res(node, "0", 1.0, 10.0)
        prev = node
    # One of each controlled source hangs off the ladder in turn.
    ctl = g.r.choice("EGFH-")
    if ctl == "E":
        g.add("E", "x", "0", prev, "0", g.u(-3, 3)); g.res("x", "out")
    elif ctl == "G":
        g.add("G", "out", "0", prev, "0", g.u(-3, 3) / g.Z0)
    elif ctl == "F":
        g.add("F", "out", "0", src, g.u(-3, 3))
    elif ctl == "H":
        g.add("H", "x", "0", src, g.u(-3, 3) * g.Z0); g.res("x", "out")
    else:
        g.add("I", "0", "out", g.u(0.1, 1.0) / g.Z0)
    g.res(prev, "out")
    g.res("out", "0")
    g.cap("out", "0")
    return g.finish("passive ladder", src, "out", (-v, v))


def _diode_model(g: Gen, name: str, zener: bool = False) -> str:
    p = dict(IS=g.log(1e-15, 1e-12), N=g.u(1.0, 1.8), CJO=g.T0 / g.Z0 * g.log(0.003, 0.03),
             VJ=g.u(0.6, 1.0), M=g.u(0.3, 0.5), TT=g.T0 * g.log(1e-3, 1e-2))
    if zener:
        p |= dict(BV=g.u(3.0, 7.0), IBV=g.log(1e-4, 5e-3))
    return g.model(name, "D", **p)


def _clipper(g: Gen) -> str:
    swing = g.u(4.0, 12.0)
    bias = g.u(-3.0, 3.0)
    src = g.source("in", "0", bias, swing)
    g.res("in", "a")
    for i in range(g.r.randint(1, 3)):
        zener = g.r.random() < 0.6
        m = _diode_model(g, f"dm{i}", zener)
        a, k = g.r.choice((("a", "0"), ("0", "a"), ("a", "out"), ("out", "a")))
        g.add("D", a, k, m)
    g.res("a", "out", 1.0, 10.0)
    g.res("out", "0", 1.0, 10.0)
    g.cap("out", "0")
    return g.finish("diode and Zener clipper", src, "out", (bias - swing, bias + swing))


def _mos_model(g: Gen, name: str, pmos: bool) -> str:
    c = g.T0 / g.Z0
    s = -1.0 if pmos else 1.0
    return g.model(name, "PMOS" if pmos else "NMOS", VTO=s * g.u(0.4, 1.0), KP=g.log(3e-5, 3e-4), LAMBDA=g.u(0.01, 0.08),
                   CGSO=c * g.log(3e-3, 3e-2) / 20e-6, CGDO=c * g.log(1e-3, 1e-2) / 20e-6,
                   CBD=c * g.log(1e-3, 1e-2), PB=0.8, MJ=0.5)


def _mos_stage(g: Gen) -> str:
    pmos = g.r.random() < 0.5
    s = -1.0 if pmos else 1.0
    m = _mos_model(g, "mm", pmos)
    g.add("V", "vdd", "0", f"DC {s * g.u(3.0, 9.0):.5g}")
    bias = g.u(1.0, 2.0)
    src = g.source("in", "0", s * bias, 0.4)
    g.res("in", "g", 0.1, 1.0)
    g.res("vdd", "out")
    src_node = "s" if g.r.random() < 0.5 else "0"
    if src_node == "s":
        g.res("s", "0", 0.1, 0.5); g.cap("s", "0")
    # Bulk is tied to the source: ospice has no body effect until the EKV model.
    g.add("M", "out", "g", src_node, src_node, m, f"W=20u L={g.log(1.0, 4.0):.4g}u")
    g.cap("out", "0")
    return g.finish("common-source MOS stage", src, "out", (0.0, s * 3.0))


def _cmos(g: Gen) -> str:
    vdd = g.u(2.5, 5.0)
    n, p = _mos_model(g, "nm", False), _mos_model(g, "pm", True)
    g.add("V", "vdd", "0", f"DC {vdd:.5g}")
    src = g.source("in", "0", vdd / 2, 0.45 * vdd)
    prev = "in"
    stages = g.r.randint(1, 3)
    for i in range(stages):
        node = "out" if i == stages - 1 else f"n{i}"
        g.add("M", node, prev, "vdd", "vdd", p, f"W=40u L={g.log(1.0, 2.0):.4g}u")
        g.add("M", node, prev, "0", "0", n, f"W=20u L={g.log(1.0, 2.0):.4g}u")
        g.res(node, "0", 3.0, 30.0)
        g.cap(node, "0")
        prev = node
    return g.finish("CMOS inverter chain", src, "out", (0.0, vdd))


def _bjt(g: Gen) -> str:
    pnp = g.r.random() < 0.5
    s = -1.0 if pnp else 1.0
    c = g.T0 / g.Z0
    m = g.model("qm", "PNP" if pnp else "NPN", IS=g.log(1e-16, 1e-14), BF=g.u(50, 300), BR=g.u(1, 5), VAF=g.u(30, 150),
                CJE=c * g.log(3e-3, 3e-2), VJE=g.u(0.6, 0.9), MJE=g.u(0.3, 0.5),
                CJC=c * g.log(1e-3, 1e-2), VJC=g.u(0.6, 0.9), MJC=g.u(0.3, 0.5),
                TF=g.T0 * g.log(1e-4, 1e-3), TR=g.T0 * g.log(1e-4, 1e-3))
    vcc = g.u(5.0, 12.0)
    g.add("V", "vcc", "0", f"DC {s * vcc:.5g}")
    src = g.source("in", "0", s * g.u(1.2, 2.5), 0.3)
    g.res("in", "b", 1.0, 5.0)
    g.res("vcc", "c1", 0.5, 2.0)
    g.res("e1", "0", 0.3, 1.0)
    g.add("Q", "c1", "b", "e1", m)
    if g.r.random() < 0.5:
        g.cap("e1", "0")
    if g.r.random() < 0.5:                      # emitter follower second stage
        g.add("Q", "vcc", "c1", "out", m)
        g.res("out", "0")
    else:
        g.res("c1", "out", 0.1, 1.0)
        g.res("out", "0", 3.0, 30.0)
    g.cap("out", "0")
    return g.finish("bipolar amplifier", src, "out", (0.0, s * 4.0))


def _jfet(g: Gen) -> str:
    pjf = g.r.random() < 0.5
    s = -1.0 if pjf else 1.0
    m = g.model("jm", "PJF" if pjf else "NJF", VTO=-g.u(1.0, 3.0), BETA=g.log(3e-4, 3e-3), LAMBDA=g.u(0.0, 0.03),
                CGS=g.T0 / g.Z0 * g.log(3e-3, 3e-2), CGD=g.T0 / g.Z0 * g.log(1e-3, 1e-2))
    g.add("V", "vdd", "0", f"DC {s * g.u(9.0, 15.0):.5g}")
    src = g.source("in", "0", s * g.u(0.0, 1.0), 0.5)
    g.res("in", "g")
    g.cap("g", "0")
    g.add("J", "d", "g", "out", m)
    g.res("vdd", "d", 0.03, 0.2)
    g.res("out", "0", 1.0, 4.0)
    g.cap("out", "0")
    return g.finish("JFET follower", src, "out", (-1.0, 1.0))


def _transformer(g: Gen) -> str:
    v = g.u(1.0, 10.0)
    src = g.source("in", "0", 0.0, v)
    g.res("in", "p", 0.1, 1.0)
    l1 = g.ind("p", "0", 0.1, 1.0)
    l2 = g.ind("s", "0", 0.1, 3.0)
    g.add("K", l1, l2, f"{g.u(0.3, 0.98):.5g}")
    g.res("s", "out", 0.03, 0.3)
    if g.r.random() < 0.5:
        l3 = g.ind("t", "0", 0.1, 1.0)
        g.add("K", l1, l3, f"{g.u(0.1, 0.5):.5g}")
        g.res("t", "0")
    g.res("out", "0")
    g.cap("out", "0")
    return g.finish("coupled-inductor transformer", src, "out", (-v, v))


FAMILIES = {"ladder": _ladder, "clipper": _clipper, "mos": _mos_stage, "cmos": _cmos,
            "bjt": _bjt, "jfet": _jfet, "transformer": _transformer}


def deck(i: int) -> Case:
    fam = list(FAMILIES)[i % len(FAMILIES)]
    ana = ANALYSES[i % len(ANALYSES)]
    return Case(i, fam, ana, FAMILIES[fam](Gen(f"ospice-fuzz-{i}", ana)))


if __name__ == "__main__":
    import sys
    print(deck(int(sys.argv[1])).text)
