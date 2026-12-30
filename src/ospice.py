"""SPICE circuit engine driven by Selection Calculus (sel/devices.sel & sel/ensemble.sel).

    import ospice
    res = ospice.simulate(deck_text)      # .op, .dc (1D & 2D), .ac, .tran, .noise, .sens
    for step, prog, q, kcl in ospice.evolve(ospice.RECTIFIER_MC, chunks=30): ...

Supports R, C, L, K (mutual inductance / transformers), V, I (DC/AC/SIN/PULSE/PWL/EXP/SFFM),
E (VCVS), G (VCCS), F (CCCS), H (CCVS), D (Shockley + Zener BV/IBV + CJO/TT),
M (NMOS/PMOS Level-1 with bulk junctions and Meyer capacitances, or EKV-style), J (NJF/PJF JFET), Q (NPN/PNP Gummel-Poon),
B (expression sources), S and W (switches), .temp, .nodeset, .tran uic, .subckt / .ends + X hierarchical subcircuits, .param, .ic, and adjoint .sens / .noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
import itertools
import math
import pathlib
import re
import warnings
from collections import ChainMap
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import sel

import equations
import expr
import models as cards
from models import BOLTZMANN_K, EPS_OX, Q_ELEM

# Every law's result is waited for at once, so handing the work to another thread only adds the hand-over (15 us of 25).
jax.config.update("jax_cpu_enable_async_dispatch", False)
HERE = pathlib.Path(__file__).resolve().parent.parent
DRIFT = 1e-5        # worst allowed nodal KCL imbalance (amperes)
STALE = 3           # Newton steps in a row that are no smaller than one before them: the rest is rounding
TEMP_K = 300.15      # SPICE's default 27 C, for junctions and noise alike
VT_NOM = BOLTZMANN_K * TEMP_K / Q_ELEM
# Functions of the same arguments that are always wanted together, compiled as one so they share work.
BUNDLES = {
    "diode_all": ["diode_id", "diode_gd", "diode_qd", "diode_cd"],
    "diode_iv": ["diode_i_z", "diode_g_z"],
    "diode_qc": ["diode_q", "diode_c"],
    "jfet_channel": ["jfet_ids", "jfet_gm", "jfet_gds"],
    "mos_channel": ["mos_ids", "mos_gm", "mos_gds", "mos_gmb"],
    "mos_meyer": ["mos_cgs", "mos_cgd", "mos_cgb"],
    "bjt_currents": ["bjt_ic", "bjt_ib", "bjt_ic_be", "bjt_ic_bc", "bjt_ib_be", "bjt_ib_bc"],
    "bjt_base_charge": ["bjt_qbe", "bjt_cbe_be", "bjt_cbe_bc"],
    "ekv_channel": ["ekv_ids", "ekv_gg", "ekv_gd", "ekv_gs", "ekv_gb"],
    "ekv_charge": [f"ekv_q{a}" for a in "gdsb"] + [f"ekv_c{a}{b}" for a in "gdsb" for b in "gdsb"],  # C_ab = dQ_a / dV_b
}
# .tran step control: truncation error of each charge or flux, and interpolation error of each
# output, both relative to the largest value that quantity has reached.
TRAN_RELTOL, INTERP_RELTOL, Q_FLOOR = 1e-5, 1e-3, 1e-18
COMPILE_AFTER = 1000         # .tran steps, from where on it pays to compile the circuit's own Newton solve
PREDICTED_ITERATIONS = 20    # a .tran step that starts from a prediction and needs more starts again from the last point
VT_300K = 0.025852  # kT/q at 300 K, used only by the precompiled ensemble (sel/ensemble.sel)
GMIN_DEFAULT = 1e-12
SINGULAR = "The circuit has no single solution, its equations are singular: look for a negative resistance or a controlled source that cancels the rest"


class Drift(RuntimeError):
    pass


# ---- 1. SEL Device Table & Ensemble Driver ----------------------------------------------------------------------

class DeviceLaws(dict):
    """The laws of sel/devices.sel by name, each a function of numbers; batched(name) takes a row of arguments per device.

    prog.fn(name) interprets the expression on every call (5 ms for a BJT derivative); tracing the same
    SEL function once through jax.jit brings that to microseconds.
    """

    def __init__(self) -> None:
        self.prog = sel.Program((HERE / "sel" / "devices.sel").read_text())
        super().__init__({n: self._one(n) for n in (
            "diode_i_z", "diode_g_z", "diode_q", "diode_c", "diode_q_z", "diode_c_z",
            "mos_ids", "mos_gm", "mos_gds", "mos_gmb", "mos_gn",
            "ekv_gn",
            "jfet_ids", "jfet_gm", "jfet_gds", *BUNDLES)})
        self.batched = functools.lru_cache(maxsize=None)(self._batched)

    def traced(self, name: str) -> Any:
        ev, fs = self.prog.ev, [self.prog[n] for n in BUNDLES.get(name, [name])]
        value = lambda f, a: jnp.asarray(ev.value(f.call(ev, tuple(a))))
        return (lambda a: jnp.stack([value(f, a) for f in fs])) if name in BUNDLES else lambda a: value(fs[0], a)

    def _one(self, name: str) -> Any:
        # The arguments go in as one array: JAX takes far longer to accept a dozen separate numbers.
        jitted = jax.jit(self.traced(name))

        def call(*a: float) -> Any:
            with jax.enable_x64(True):
                return np.asarray(jitted(np.array(a, dtype=np.float64))).tolist()
        return call

    def _batched(self, name: str) -> Any:
        jitted = jax.jit(jax.vmap(self.traced(name)))

        def call(a: np.ndarray) -> np.ndarray:
            with jax.enable_x64(True):
                return np.asarray(jitted(a))
        return call

    @staticmethod
    def width(name: str) -> int:
        """How many numbers a law returns."""
        return len(BUNDLES.get(name, [name]))


@functools.lru_cache(maxsize=1)
def device_fns() -> DeviceLaws:
    return DeviceLaws()


def ensemble_params(
    M: int = 2048, seed: int = 7, Vamp: float = 5.0, freq_hz: float = 2400.0,
    dt: float = 2.0e-6, steps: int = 12, Rs0: float = 28.0, L0: float = 2.4e-3,
    C10: float = 1.1e-6, C20: float = 3.3e-6, Rload0: float = 1400.0, tol: float = 0.14,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pos = lambda scale, spread=tol: np.clip(1.0 + spread * rng.standard_normal(M), 0.35, 2.5) * scale
    return dict(
        M=M, M_count=float(M), dt=float(dt), steps=int(steps),
        Vamp=float(Vamp), omega=float(2.0 * math.pi * freq_hz),
        nVt0=VT_300K, gmin0=GMIN_DEFAULT,
        Rs=pos(Rs0), L_inv=1.0 / pos(L0), C1=pos(C10), C2=pos(C20),
        Gload=1.0 / pos(Rload0), Is_m=1e-14 * np.exp(0.35 * rng.standard_normal(M)),
        q0=np.zeros((4, M), dtype=np.float64),
    )


RECTIFIER_MC = dict(M=2048, seed=7, Vamp=5.0, freq_hz=2400.0, dt=2.0e-6, steps=10,
                    Rs0=28.0, L0=2.4e-3, C10=1.1e-6, C20=3.3e-6, Rload0=1400.0, tol=0.14)
RESONATOR_MC = dict(M=2048, seed=19, Vamp=3.5, freq_hz=3250.0, dt=1.5e-6, steps=10,
                    Rs0=11.0, L0=2.0e-3, C10=1.2e-6, C20=0.8e-6, Rload0=4200.0, tol=0.18)
CLIPPER_MC   = dict(M=2048, seed=31, Vamp=6.5, freq_hz=1800.0, dt=2.0e-6, steps=10,
                    Rs0=85.0, L0=0.9e-3, C10=0.6e-6, C20=2.0e-6, Rload0=680.0, tol=0.16)


def program(params: dict[str, Any], *extra: str) -> sel.Program:
    files = ["devices.sel", "ensemble.sel", *extra]
    src = "\n".join((HERE / "sel" / f).read_text() for f in files)
    skip = {"M", "seed", "freq_hz", "Rs0", "L0", "C10", "C20", "Rload0", "tol", "q0"}
    data = {k: v for k, v in params.items() if k not in skip}
    if "q0" in params:
        data["q"] = params["q0"]
    return sel.Program(src, data=data)


def evolve(cfg: dict[str, Any], chunks: int):
    p = ensemble_params(**cfg) if "Rs" not in cfg else cfg
    prog = program(p)
    advance = prog.fn("advance")
    q = np.array(p["q0"], dtype=np.float64, copy=True)
    n = int(p["steps"])
    yield 0, prog, q, 0.0
    for c in range(chunks):
        q, ledger = advance(q)
        q = np.asarray(q, dtype=np.float64)
        step_errs = np.asarray(ledger, dtype=np.float64)[1:]
        bad = np.flatnonzero(~(step_errs < 5e-2))
        if bad.size:
            raise Drift(f"step {c * n + int(bad[0]) + 1}: ensemble KCL RMS = {step_errs[bad[0]]!r}")
        yield (c + 1) * n, prog, q, float(np.max(step_errs))


# ---- 2. SPICE Netlist & Subcircuit Parser -----------------------------------------------------------------------

_SUFFIX = {
    "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3,
    "mil": 25.4e-6, "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
}
_NUM_RE = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)$")


def parse_val(tok: str, params: dict[str, float] | None = None) -> float:
    s = tok.strip().strip("{}")
    if params and s.lower() in params:
        return float(params[s.lower()])
    m = _NUM_RE.match(s)
    if not m:
        raise ValueError(f"Cannot parse SPICE value: {tok!r}")
    val = float(m.group(1))
    suf = m.group(2).lower()
    if not suf:
        return val
    for k in ("meg", "mil", "t", "g", "k", "m", "u", "n", "p", "f"):
        if suf.startswith(k):
            return val * _SUFFIX[k]
    return val


@dataclass
class WaveformSpec:
    kind: str
    args: list[float]

    def eval_at(self, t: float) -> float:
        a = self.args
        if self.kind == "dc":
            return a[0] if a else 0.0
        if self.kind == "sin":
            vo = a[0] if len(a) > 0 else 0.0
            va = a[1] if len(a) > 1 else 0.0
            freq = a[2] if len(a) > 2 else 0.0
            td = a[3] if len(a) > 3 else 0.0
            theta = a[4] if len(a) > 4 else 0.0
            phi = math.radians(a[5] if len(a) > 5 else 0.0)
            if t < td:
                return vo + va * math.sin(phi)
            dt = t - td
            return vo + va * math.exp(-dt * theta) * math.sin(2.0 * math.pi * freq * dt + phi)
        if self.kind == "pulse":
            v1 = a[0] if len(a) > 0 else 0.0
            v2 = a[1] if len(a) > 1 else 0.0
            td = a[2] if len(a) > 2 else 0.0
            tr = max(1e-15, a[3] if len(a) > 3 and a[3] > 0 else 1e-12)
            tf = max(1e-15, a[4] if len(a) > 4 and a[4] > 0 else 1e-12)
            pw = a[5] if len(a) > 5 else 1e9
            per = a[6] if len(a) > 6 and a[6] > 0 else (pw + tr + tf + 1e9)
            if t < td:
                return v1
            tau = (t - td) % per
            if tau < tr:
                return v1 + (v2 - v1) * (tau / tr)
            if tau < tr + pw:
                return v2
            if tau < tr + pw + tf:
                return v2 + (v1 - v2) * ((tau - tr - pw) / tf)
            return v1
        if self.kind == "exp":
            v1, v2, td1, tau1, td2, tau2 = a + [0.0, 0.0, math.inf, 1.0, math.inf, 1.0][len(a):]
            return v1 + (v2 - v1) * (math.expm1(-max(0.0, t - td2) / tau2) - math.expm1(-max(0.0, t - td1) / tau1))
        if self.kind == "sffm":
            vo, va, fc, mdi, fs, td, phase_m, phase_c = a + [0.0] * (8 - len(a))
            if t <= td:                  # as in ngspice, nothing yet, VO included
                return 0.0
            w = 2.0 * math.pi * (t - td)
            return vo + va * math.sin(w * fc + math.radians(phase_c) + min(mdi, fc / fs) * math.sin(w * fs + math.radians(phase_m)))
        if self.kind == "pwl":
            pts = [(a[i], a[i + 1]) for i in range(0, len(a) - 1, 2)]
            if t <= pts[0][0]:
                return pts[0][1]
            if t >= pts[-1][0]:
                return pts[-1][1]
            for (t0, y0), (t1, y1) in zip(pts[:-1], pts[1:]):
                if t0 <= t <= t1:
                    return y0 if t1 == t0 else y0 + (y1 - y0) * ((t - t0) / (t1 - t0))
        return 0.0

    def complete(self, tstep: float, tstop: float) -> "WaveformSpec":
        """With the values that a missing or zero one stands for, which SPICE takes from the .tran line."""
        a = list(self.args)
        if self.kind == "sin":
            a += [0.0] * (3 - len(a))
            a[2] = a[2] or 1.0 / tstop
        elif self.kind == "pulse":
            if len(a) == 5:
                a.append(0.0)            # as in ngspice 47: with TF but no PW, down again at once
            a += [0.0] * (5 - len(a))
            a[3], a[4] = a[3] or tstep, a[4] or tstep
        elif self.kind == "exp":
            a += [0.0] * (6 - len(a))
            a[2], a[3] = a[2] or tstep, a[3] or tstep
            a[4], a[5] = a[4] or a[2] + tstep, a[5] or tstep
        return WaveformSpec(self.kind, a)

    @property
    def fastest(self) -> float:
        """The highest frequency in it, of those that no corner shows."""
        a = self.args
        if self.kind == "sffm":
            return a[2] + min(a[3] * a[4], a[2])
        return a[2] if self.kind == "sin" and len(a) > 2 else 0.0

    def corners(self, tstop: float) -> list[float]:
        """Times in (0, tstop) where the waveform's slope jumps."""
        a = self.args
        if self.kind == "sin":
            out = [a[3]] if len(a) > 3 else []
        elif self.kind == "pwl":
            out = a[0::2]
        elif self.kind == "exp":
            out = a[2:5:2]
        elif self.kind == "sffm":
            out = a[5:6]
        elif self.kind == "pulse":
            td = a[2] if len(a) > 2 else 0.0
            tr = a[3] if len(a) > 3 and a[3] > 0 else 1e-12
            tf = a[4] if len(a) > 4 and a[4] > 0 else 1e-12
            pw = a[5] if len(a) > 5 else 1e9
            per = a[6] if len(a) > 6 and a[6] > 0 else (pw + tr + tf + 1e9)
            n = int(max(0.0, tstop - td) / per) + 1
            out = [td + k * per + d for k in range(n) for d in (0.0, tr, tr + pw, tr + pw + tf)]
        else:
            out = []
        return [t for t in out if 0.0 < t < tstop]


@dataclass
class Element:
    kind: str
    name: str
    nodes: list[str]
    val: float = 0.0
    model: str = ""
    ref: str = ""
    ref2: str = ""
    expr: Any = None           # a B source's expression, see expr.py
    dc: float = 0.0
    ac_mag: float = 0.0
    ac_phase_deg: float = 0.0
    wave: WaveformSpec | None = None
    extra: dict[str, float] = field(default_factory=dict)


@dataclass
class Deck:
    title: str
    elements: list[Element]
    models: dict[str, tuple[str, dict[str, float]]]
    analyses: list[tuple[str, tuple[Any, ...]]]
    params: dict[str, float]
    ic: dict[str, float] = field(default_factory=dict)
    options: dict[str, str] = field(default_factory=dict)
    nodeset: dict[str, float] = field(default_factory=dict)
    gmin: float = GMIN_DEFAULT
    temp: float = TEMP_K       # of the circuit, and what the .model cards were measured at, in kelvin
    tnom: float = TEMP_K
    tran: dict[str, Any] = field(default_factory=dict)      # start, max and uic of the .tran line
    left_out: list[str] = field(default_factory=list)       # what this engine does not do and the browser's does
    optimize: tuple[list[Any], list[Any]] | None = None     # parts and targets, see optimize.py


# How many values each waveform takes.
WAVES = {"sin": (2, 6), "sine": (2, 6), "pulse": (2, 7), "pwl": (2, 1 << 30), "exp": (2, 6), "sffm": (5, 8)}


def _parse_source_spec(rest: str, params: dict[str, float]) -> tuple[float, float, float, WaveformSpec | None]:
    dc, ac_mag, ac_ph, wave = None, 0.0, 0.0, None
    toks = [t for t in re.split(r"[\s,()]+", re.sub(r"\b(dc|ac)\s*=", r" \1 ", rest, flags=re.I)) if t]
    at, bare = 0, False

    def number() -> float | None:
        nonlocal at
        try:
            v = parse_val(toks[at], params)
        except (IndexError, ValueError):
            return None
        at += 1
        return v

    while at < len(toks):
        word = toks[at].lower()
        if dc is None and (v := number()) is not None:
            dc, bare = v, True
            continue
        at += 1
        if word == "dc" and (v := number()) is not None:
            dc = dc if bare else v       # in ngspice a plain value first wins over DC, and the last DC over the others
        elif word == "ac":
            ac_mag, ac_ph = (1.0 if (v := number()) is None else v), number() or 0.0
        elif word in WAVES and wave is None:
            args = list(iter(number, None))
            low, high = WAVES[word]
            if not low <= len(args) <= high or word == "pwl" and (len(args) % 2 or any(b < a for a, b in zip(args[0::2], args[2::2]))):
                raise ValueError(f"Cannot parse {word.upper()}: it needs {'pairs of a time and a value, in order' if word == 'pwl' else f'{low} to {high} numbers'}")
            if word == "sffm" and not (args[2] > 0.0 and args[4] > 0.0):
                raise ValueError("SFFM needs frequencies above zero")
            wave = WaveformSpec("sin" if word == "sine" else word, args)
        else:
            raise ValueError(f"Unsupported in a source: {toks[at - 1]}")
    if dc is None:
        dc = wave.eval_at(0.0) if wave else 0.0
    return dc, ac_mag, ac_ph, wave


def _norm_node(n: str) -> str:
    nl = n.lower()
    return "0" if nl in ("0", "gnd") else nl


KV = re.compile(r"([A-Za-z_]\w*)\s*=\s*([^\s,]+)")
FLAGS = {"off", "on"}


def _tail(lead: str, toks: list[str], params: dict[str, float], line: str) -> dict[str, float]:
    """What follows an element's value or model: an area, then name=value settings. Anything ospice would have to ignore is refused."""
    extra: dict[str, float] = {}
    for tok in toks:
        k, eq, v = tok.lower().partition("=")
        if not eq and k in FLAGS and lead in "DQJMS":
            continue             # nothing depends on these but where Newton starts
        if eq and k == "ic" and lead in "DQJM":
            raise ValueError(f"Unsupported IC on a device: {line}")
        if eq and k not in cards.INSTANCE.get(lead, ()) or not eq and (lead not in "DQJ" or "area" in extra):
            raise ValueError(f"Unsupported setting {tok!r}: {line}")
        extra[k if eq else "area"] = parse_val(v if eq else tok, params)
    return extra


def _model_at(toks: list[str], lead: str, models: dict[str, Any]) -> int:
    """Where the model's name stands on a Q or M line: a fourth node may come before it."""
    fourth = len(toks) > 5 and "=" not in toks[5]
    if lead == "M":
        return 5 if fourth else 4
    return 5 if fourth and toks[4].lower() not in models and toks[5].lower() in models else 4


# The fewest words on each kind of element line.
LEAST = {"R": 4, "C": 4, "L": 4, "K": 4, "V": 3, "I": 3, "D": 3, "J": 4, "M": 5, "Q": 4, "E": 6, "G": 6, "F": 5, "H": 5, "B": 4, "S": 6, "W": 5, "X": 2}


class Line(str):
    """A card, the number of its first line in the deck, and the parameters it sees if it came from a subcircuit."""
    at = 0
    params: dict[str, float] | None = None

    def like(self, text: str, params: dict[str, float] | None = None) -> "Line":
        out = Line(text)
        out.at, out.params = self.at, self.params if params is None else params
        return out


NAMED = re.compile(r"([A-Za-z_]\w*)\s*=(?!=)")


def _given(text: str, line: str) -> dict[str, str]:
    """The settings in "a=1 b = a*2 c={a + b}"."""
    text = re.sub(r"^\s*params\s*:", "", text, flags=re.I)
    found = [m for m in NAMED.finditer(text) if m.start() == 0 or text[m.start() - 1] in " \t,"]
    out = {m[1].lower(): text[m.end():n.start() if n else None].strip(" \t,") for m, n in zip(found, [*found[1:], None])}
    if text[:found[0].start() if found else None].strip(" \t,") or not all(out.values()):
        raise ValueError(f"Cannot parse the parameters: {line}")
    for k, v in out.items():
        if re.search(r"\s", re.sub(r"\{.*\}|'[^']*'", "", v)):       # ngspice would stop at the space and drop the rest
            raise ValueError(f"Cannot parse {k}={v}: an expression with spaces needs {{brackets}}")
    return out


def _resolve(given: dict[str, str], outer: dict[str, float]) -> dict[str, float]:
    """Parameters worked out from each other, in whatever order they stand, and from those outside."""
    done, busy = dict(outer), []

    class Names(dict):
        def __contains__(self, k: object) -> bool:
            return k in given or k in outer

        def __getitem__(self, k: str) -> float:
            if k in given and k not in seen:
                if k in busy:
                    raise ValueError(f"Cannot parse .param {k}: it depends on itself")
                busy.append(k)
                done[k] = expr.number(given[k], names)
                busy.pop()
                seen.add(k)
            return done[k]

    seen: set[str] = set()
    names = Names()
    for k in given:
        names[k]
    return done


def _fill(line: str, params: dict[str, float]) -> str:
    """The line with a number in place of each {expression} and 'expression'. What a B source computes is left to it."""
    if re.match(r"\S+\s+\S+\s+\S+\s+(?:[vi]|value)\s*=", line, flags=re.I) and line[0].upper() in "BEGFH":
        return line
    out, at = "", 0
    while m := re.search("[{']", line[at:]):
        start, depth, end = at + m.start(), 0, at + m.start()
        if line[start] == "'":
            end = line.find("'", start + 1)
        else:
            while end < len(line):
                depth += {"{": 1, "}": -1}.get(line[end], 0)
                if depth == 0:
                    break
                end += 1
        if not start < end < len(line):
            raise ValueError(f"Cannot parse an expression that does not close: {line}")
        out += line[at:start] + repr(expr.number(line[start + 1:end], params))
        at = end + 1
        if at < len(line) and (line[at].isalnum() or line[at] in "{'"):       # {r}k is no number
            raise ValueError(f"Cannot parse {line[start:end + 2]!r}: {line}")
    return out + line[at:]


class _Where:
    """Puts the line's number and text on any complaint about it."""

    def __init__(self) -> None:
        self.line: str = ""

    def __enter__(self) -> "_Where":
        return self

    def __exit__(self, kind: Any, e: Any, tb: Any) -> None:
        if isinstance(e, ValueError) and getattr(self.line, "at", 0):
            text = str(e)
            raise ValueError(f"line {self.line.at}: {text}" + ("" if self.line.lower() in text.lower() else f", in {self.line}")) from e


def _behavioural(line: str) -> str:
    """An E, G, F or H line with VALUE= or POLY as V=<expression> or I=<expression>, and any other line as it is."""
    lead = line[0].upper()
    if lead not in "EGFH":
        return line
    head, rest = line.split(None, 3)[:3], (line.split(None, 3) + [""] * 4)[3]
    gives = "V" if lead in "EH" else "I"
    if m := re.match(r"value\s*=\s*(.*)$", rest, flags=re.I):
        if not m[1]:
            raise ValueError(f"Cannot parse VALUE= without an expression: {line}")
        return f"{' '.join(head)} {gives}={m[1]}"
    if not (m := re.match(r"poly\s*\(\s*(\d+)\s*\)(.*)$", rest, flags=re.I)):
        return line
    n, toks = int(m[1]), re.split(r"[\s,()]+", m[2].strip(" ,()"))
    each = 2 if lead in "EG" else 1
    if n < 1 or len(toks) < each * n + 2:        # SPICE2 took a lone coefficient as a gain; ngspice refuses it, and so does this
        raise ValueError(f"Cannot parse POLY({n}): it needs {n * each} names, then two coefficients or more")
    read = [f"v({toks[2 * i]},{toks[2 * i + 1]})" if each == 2 else f"i({toks[i]})" for i in range(n)]
    coefs = toks[each * n:]
    terms = (c for degree in itertools.count() for c in itertools.combinations_with_replacement(read, degree))
    return f"{' '.join(head)} {gives}={'+'.join('*'.join([f'({c})', *t]) for c, t in zip(coefs, terms))}"


def _split(line: str) -> list[str]:
    return re.sub(r"\s*=\s*", "=", line).split()


def _parse_elem_line(line: str, params: dict[str, float], models: dict[str, Any] | None = None) -> Element:
    models = models or {}
    lead = line[0].upper()
    toks = _split(line)
    name = toks[0].lower()
    nodes = lambda n: [_norm_node(t) for t in toks[1:1 + n]]
    if lead in "EGFH" and re.match("[vi]=", toks[3] if len(toks) > 3 else "", flags=re.I):
        lead = "B"
    if lead in ("R", "C", "L"):
        return Element(lead, name, nodes(2), val=parse_val(toks[3], params), extra=_tail(lead, toks[4:], params, line))
    if lead == "K":
        # Kname L1 L2 coupling
        if len(toks) > 4 or abs(parse_val(toks[3], params)) > 1.0:
            raise ValueError(f"Unsupported: K takes two inductors and a coupling of at most 1: {line}")
        return Element("K", name, [], ref=toks[1].lower(), ref2=toks[2].lower(), val=parse_val(toks[3], params))
    if lead in ("V", "I"):
        rest = line.split(None, 3)[3] if len(toks) > 3 else "0"
        dc_v, ac_m, ac_p, wave = _parse_source_spec(rest, params)
        return Element(lead, name, nodes(2), val=dc_v, dc=dc_v, ac_mag=ac_m, ac_phase_deg=ac_p, wave=wave)
    if lead == "D":
        return Element("D", name, nodes(2), model=toks[3].lower() if len(toks) > 3 else "d_default", extra=_tail("D", toks[4:], params, line))
    if lead == "J":
        return Element("J", name, nodes(3), model=toks[4].lower() if len(toks) > 4 else "njf_default", extra=_tail("J", toks[5:], params, line))
    if lead == "M":
        at = _model_at(toks, lead, models)
        nd, ng, ns = nodes(3)
        return Element("M", name, [nd, ng, ns, _norm_node(toks[4]) if at == 5 else ns], model=toks[at].lower(), extra=_tail("M", toks[at + 1:], params, line))
    if lead == "Q":
        if len(toks) < 5:
            return Element("Q", name, nodes(3), model="npn_default")
        at = _model_at(toks, lead, models)
        return Element("Q", name, nodes(at - 1), model=toks[at].lower(), extra=_tail("Q", toks[at + 1:], params, line))
    if len(toks) > {"E": 6, "G": 6, "F": 5, "H": 5}.get(lead, len(toks)):
        raise ValueError(f"Unsupported setting {toks[-1]!r}: {line}")
    if lead in ("E", "G"):
        return Element(lead, name, nodes(4), val=parse_val(toks[5], params))
    if lead in ("F", "H"):
        # Fname n+ n- Vsense gain
        return Element(lead, name, nodes(2), ref=toks[3].lower(), val=parse_val(toks[4], params))
    if lead == "B":
        m = re.match(r"([vi])\s*=\s*(.+)$", line.split(None, 3)[3].strip(), flags=re.I)
        if not m:
            raise ValueError(f"A B source needs v=<expression> or i=<expression>: {line}")
        e = expr.parse(m.group(2), params)
        return Element("B", name, nodes(2), ref=m.group(1).lower(), expr=e)
    if lead in ("S", "W"):
        n = 4 if lead == "S" else 2
        at = n + 1 if lead == "S" else n + 2
        state = toks[at + 1].lower() if len(toks) > at + 1 else "off"
        if state not in FLAGS or len(toks) > at + 2:
            raise ValueError(f"Unsupported: a switch takes a model and ON or OFF: {line}")
        return Element("S", name, nodes(n), model=toks[at].lower(), ref=toks[3].lower() if lead == "W" else "", extra={"on": float(state == "on")})
    raise ValueError(f"Unsupported SPICE element line: {line}")


class Subckt(NamedTuple):
    ports: list[str]
    body: list[str]
    has: dict[str, str]                         # its parameters, as they are written
    inside: "ChainMap[str, Subckt]"             # the subcircuits its body sees: its own, then those around its definition
    lines: list[str]                            # all it was defined by, those of its own subcircuits too


def _expand_subckts(
    lines: list[str],
    subckts: "ChainMap[str, Subckt]",
    prefix: str = "",
    node_map: dict[str, str] | None = None,
    models: dict[str, Any] | None = None,
    everywhere: frozenset[str] = frozenset(),
    where: _Where | None = None,
    scope: dict[str, float] | None = None,
    local: dict[str, str] | None = None,
    add_model: Any = None,
) -> list[str]:
    """Element lines without subcircuits. In one, scope is its parameters and local its own models by their name in the deck."""
    out: list[str] = []
    scope, local = scope or {}, dict(local or {})
    models = models if models is not None else {}
    nmap = {n: n for n in everywhere} | (node_map or {})     # .global nodes have one name throughout
    map_n = lambda raw: "0" if _norm_node(raw) == "0" else nmap.get(_norm_node(raw), f"{prefix}{_norm_node(raw)}" if prefix else _norm_node(raw))
    map_el = lambda raw: f"{raw[0]}{prefix}{raw[1:].lower()}" if prefix else raw.lower()

    for line in lines:
        if line.lower().startswith(".model"):
            if where is not None:
                where.line = line
            name, own = add_model(line, scope, prefix)
            local[name] = own
    known = {**models, **local}
    for line in lines:
        lead = line[0].upper()
        if where is not None:
            where.line = line
        if lead == "." and line.lower().startswith(".model"):
            continue
        whole = line
        if lead != "X":
            line = _fill(line, scope)
            line, was = _behavioural(line), line
            lead = "B" if line is not was else lead
        toks = _split(line)
        if len(toks) < LEAST.get(lead, 0):
            raise ValueError(f"Cannot parse an incomplete element line: {whole}")
        made: str
        if lead == "X":
            inst = toks[0][1:].lower()
            tail = re.search(r"\s(?:params\s*:|[A-Za-z_]\w*\s*=)", line, flags=re.I)
            pos = line[:tail.start() if tail else None].split()[1:]
            if len(pos) < 1:
                raise ValueError(f"Cannot parse an incomplete element line: {whole}")
            sub_name = pos[-1].lower()
            actual_nodes = pos[:-1]
            if sub_name not in subckts:
                raise ValueError(f"Unknown .subckt {sub_name!r} in {line!r}")
            ports, body, has, inside, _ = subckts[sub_name]
            gives = {k: expr.number(v, scope) for k, v in _given(line[tail.start():], line).items()} if tail else {}
            for k in gives:
                if k not in has:
                    raise ValueError(f"Unknown parameter {k}: .subckt {sub_name} has none of that name")
            cards_in = [b for b in body if b.lower().startswith(".param")]
            within = {k: v for b in cards_in for k, v in _given(b.split(None, 1)[1] if " " in b else "", b).items()}
            inner = _resolve({**has, **within, **{k: repr(v) for k, v in gives.items()}}, scope)
            if len(actual_nodes) != len(ports):
                raise ValueError(f"Subckt {sub_name} expects {len(ports)} ports, got {len(actual_nodes)}")
            child_map = {p: map_n(a) for p, a in zip(ports, actual_nodes)}
            child_pref = f"{prefix}{inst}_"
            out.extend(_expand_subckts([b for b in body if b not in cards_in], inside, prefix=child_pref, node_map=child_map, models=models, everywhere=everywhere, where=where, scope=inner, local=local, add_model=add_model))
            continue
        else:
            # Rewrite element name, node tokens, and inductor/vsource references
            ename = map_el(toks[0])
            if lead in ("R", "C", "L"):
                made = f"{ename} {map_n(toks[1])} {map_n(toks[2])} {' '.join(toks[3:])}"
            elif lead in ("V", "I"):
                rest = line.split(None, 3)[3] if len(toks) > 3 else "0"
                made = f"{ename} {map_n(toks[1])} {map_n(toks[2])} {rest}"
            elif lead == "D":
                toks[3:4] = [local.get(t.lower(), t) for t in toks[3:4]]
                made = f"{ename} {map_n(toks[1])} {map_n(toks[2])} {' '.join(toks[3:])}"
            elif lead in ("Q", "J", "M"):
                n = _model_at(toks, lead, known) if lead in "QM" and len(toks) > 4 else 4
                toks[n:n + 1] = [local.get(t.lower(), t) for t in toks[n:n + 1]]
                made = " ".join([ename, *map(map_n, toks[1:n]), *toks[n:]])
            elif lead == "S":
                toks[5] = local.get(toks[5].lower(), toks[5])
                made = " ".join([ename, *map(map_n, toks[1:5]), *toks[5:]])
            elif lead == "W":
                toks[4] = local.get(toks[4].lower(), toks[4])
                made = " ".join([ename, *map(map_n, toks[1:3]), map_el(toks[3]), *toks[4:]])
            elif lead == "B":
                own = lambda m: f"{m[1]}({','.join((map_n if m[1] in 'vV' else map_el)(n) for n in m.groups()[1:] if n)})"
                made = f"{ename} {map_n(toks[1])} {map_n(toks[2])} {re.sub(r'(?<![A-Za-z0-9_])' + expr.PROBE.pattern, lambda m: ' ' + own(m), line.split(None, 3)[3], flags=re.I)}"
            elif lead in ("E", "G"):
                made = f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_n(toks[3])} {map_n(toks[4])} {' '.join(toks[5:])}"
            elif lead in ("F", "H"):
                made = f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_el(toks[3])} {' '.join(toks[4:])}"
            elif lead == "K":
                made = f"{ename} {map_el(toks[1])} {map_el(toks[2])} {' '.join(toks[3:])}"
            else:
                raise ValueError(f"Unsupported SPICE element line: {line}")
        out.append(whole.like(made, scope if prefix else None) if isinstance(whole, Line) else made)
    return out


# Requests for output. Every node voltage and source current comes back anyway.
OUTPUT = {".print", ".plot", ".save", ".probe", ".width", ".title", ".backanno"}
# How many words may follow each analysis.
TAKES = {".op": (0,), ".dc": (4, 8), ".ac": (4,), ".tran": (2, 3, 4), ".noise": (6, 7), ".sens": (1,)}


def _inside(node: str) -> str:
    """ngspice's name of a node in a subcircuit, x1.x2.n, as it is here: 1_2_n."""
    *outer, last = _norm_node(node.strip()).split(".")
    return "".join(f"{x[1:]}_" for x in outer) + last if outer and all(x.startswith("x") for x in outer) else _norm_node(node.strip())


def _probed(tok: str) -> str:
    m = re.fullmatch(r"v\s*\(\s*([^)]+?)\s*\)", tok, flags=re.I)
    return _inside(m[1] if m else tok)


def parse_deck(text: str) -> Deck:
    with _Where() as where:
        return _parse_deck(text, where)


def _parse_deck(text: str, where: _Where) -> Deck:
    if re.search(r"(?im)^\s*\.digital\b", text):
        raise ValueError(".digital decks run in viewer/spice.mjs only: ospice.py has no Verilog kernel")
    raw_lines = text.splitlines()
    title = raw_lines[0].strip() if raw_lines else "untitled"
    joined: list[Line] = []
    for idx, raw in enumerate(raw_lines[1:], 2):         # the first line is the title, whatever it says
        line = re.split(r"[;$]", raw, maxsplit=1)[0].strip()
        if not line or line.startswith("*"):
            continue
        # A .model whose brackets are still open goes on without a +.
        open_ = joined and joined[-1].lower().startswith(".model") and joined[-1].count("(") > joined[-1].count(")") and re.match(r"\)|[A-Za-z_]\w*\s*=", line)
        if open_:
            line = f"+{line}"
        if line.startswith("+") and joined:
            joined[-1] = joined[-1].like(f"{joined[-1]} {line[1:].strip()}")
        else:
            joined.append(Line(line))
            joined[-1].at = idx

    params: dict[str, float] = {}
    models: dict[str, tuple[str, dict[str, float]]] = {}
    analyses: list[tuple[str, tuple[Any, ...]]] = []
    ic: dict[str, float] = {}
    nodeset: dict[str, float] = {}
    options: dict[str, str] = {}
    temps: dict[str, float] = {}
    temp_card: dict[str, float] = {}         # .temp beats .options temp, in either order
    left_out: list[str] = []
    tran: dict[str, Any] = {}
    everywhere: set[str] = set()

    def add_model(line: str, scope: dict[str, float], prefix: str = "") -> tuple[str, str]:
        """Its name in the deck and its own: a subcircuit's model has the instance before it if there is another of that name."""
        line = _fill(line, scope)
        m = re.match(r"\.model\s+(\S+)\s+([A-Za-z0-9_]+)(.*)$", line, flags=re.I)
        if not m:
            raise ValueError(f"Cannot parse the model: {line}")
        name, mtype = m.group(1).lower(), m.group(2).lower()
        given = re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s,()]+)", m.group(3))
        left = re.sub(r"[A-Za-z_]\w*\s*=\s*[^\s,()]+|[\s,()]+", " ", m.group(3)).split()
        if left and mtype in cards.KINDS:
            raise ValueError(f"Cannot parse {left[0]!r} in the model: {line}")
        mpars = cards.card(mtype, {k.lower(): v for k, v in given}, lambda v: parse_val(v, scope))
        own = name if models.get(name, (mtype, mpars)) == (mtype, mpars) else prefix + name
        if models.setdefault(own, (mtype, mpars)) != (mtype, mpars):
            raise ValueError(f"Unsupported: .model {name} is given twice, differently")
        return name, own

    subckts: ChainMap[str, Subckt] = ChainMap()
    top_elem_lines: list[str] = []
    optimize: tuple[list[Any], list[Any]] | None = None

    cards_of: dict[str, Line] = {}       # where each analysis and each named node stands, to complain about later
    named: list[tuple[Line, str]] = []
    opened: list[tuple[str, Subckt]] = []       # the .subckt cards not yet closed, one in another
    outside: list[Line] = []             # the lines in none
    ended = False
    for line in joined:
        where.line = line
        if ended:
            raise ValueError(f"Unsupported after .end: {line}")
        word = line.split()[0].lower()
        for _, around in opened:
            around.lines.append(str(line))
        if word == ".subckt":
            tail = re.search(r"\s(?:params\s*:|[A-Za-z_]\w*\s*=)", line, flags=re.I)
            toks = line[:tail.start() if tail else None].split()
            if len(toks) < 2:
                raise ValueError(f"Cannot parse .subckt without a name: {line}")
            around = opened[-1][1].inside if opened else subckts
            opened.append((toks[1].lower(), Subckt([_norm_node(p) for p in toks[2:]], [], _given(line[tail.start():], line) if tail else {}, around.new_child(), [])))
        elif word == ".ends":
            if not opened:
                raise ValueError("Cannot parse .ends: no .subckt is open")
            name, made = opened.pop()
            here = (opened[-1][1].inside if opened else subckts).maps[0]
            if (was := here.setdefault(name, made)) is not made and (was.ports, was.has, was.lines) != (made.ports, made.has, made.lines):
                raise ValueError(f"Unsupported: .subckt {name} is given twice, differently")
        elif opened:
            opened[-1][1].body.append(line)
        elif word == ".end":
            ended = True
        else:
            outside.append(line)
    if opened:
        raise ValueError(f"Cannot parse .subckt {opened[-1][0]}: it needs an .ends")
    given: dict[str, str] = {}
    for where.line in outside:
        if where.line.split()[0].lower() == ".param":
            given.update(_given(where.line[6:], where.line))
    where.line = ""
    params.update(_resolve(given, {}))
    for line in outside:
        where.line = line
        if line.startswith("."):
            cmd = line.split()[0].lower()
            if cmd in (".param", ".model"):
                if cmd == ".model":
                    add_model(line, params)
                continue
            line = line.like(_fill(line, params))
            toks = line.split()
            if cmd in TAKES:
                words = [t for t in toks[1:] if cmd != ".tran" or t.lower() != "uic"]
                if len(words) not in TAKES[cmd]:
                    raise ValueError(f"Cannot parse {cmd} with {len(words)} values: {line}")
                if cmd != ".op" and any(kind == cmd[1:] for kind, _ in analyses):
                    raise ValueError(f"Unsupported: a second {cmd}: {line}")
            if cmd in (".option", ".options"):
                for k, v in re.findall(r"([^\s=,]+)(?:\s*=\s*([^\s,]+))?", line.split(None, 1)[1] if len(toks) > 1 else ""):
                    k, v = k.lower(), v.lower()
                    if k in ("temp", "tnom", "gmin"):
                        temps[k] = parse_val(v, params)
                    elif k == "method" and v[:4] not in ("trap", "gear") or k not in ("method", "step", *cards.OPTIONS):
                        raise ValueError(f"Unsupported option {k}{'=' * bool(v)}{v}: {line}")
                    options[k] = v[:4] if k == "method" else v
            elif cmd in (".ic", ".nodeset"):
                pair = r"v\s*\(\s*([^)]+?)\s*\)\s*=\s*([^\s,]+)"
                if left := re.sub(pair, "", line, flags=re.I).replace(",", " ").split()[1:]:
                    raise ValueError(f"Unsupported in {cmd}: {' '.join(left)}")
                for nm, val_s in re.findall(pair, line, flags=re.I):
                    (ic if cmd == ".ic" else nodeset)[_inside(nm)] = parse_val(val_s, params)
                    named.append((line, _inside(nm)))
            elif cmd == ".temp":
                if len(toks) != 2:
                    raise ValueError(f"Unsupported .temp with several temperatures: {line}")
                temp_card["temp"] = parse_val(toks[1], params)
            elif cmd == ".global":
                everywhere.update(map(_norm_node, toks[1:]))
            elif cmd in (".optimize", ".optimise"):
                from optimize import parse
                parts, targets = parse(line, params)
                optimize = ((optimize or ([], []))[0] + parts, (optimize or ([], []))[1] + targets)
            elif cmd == ".op":
                analyses.append(("op", ()))
            elif cmd == ".dc":
                cards_of["dc"] = line
                s1 = (toks[1].lower(), parse_val(toks[2], params), parse_val(toks[3], params), parse_val(toks[4], params))
                if len(toks) >= 9:
                    s2 = (toks[5].lower(), parse_val(toks[6], params), parse_val(toks[7], params), parse_val(toks[8], params))
                    analyses.append(("dc", (*s1, *s2)))
                else:
                    analyses.append(("dc", s1))
            elif cmd == ".ac":
                analyses.append(("ac", (toks[1].lower(), int(round(parse_val(toks[2], params))), parse_val(toks[3], params), parse_val(toks[4], params))))
            elif cmd == ".tran":
                rest = [t for t in toks[3:] if t.lower() != "uic"]
                tran = dict(zip(("start", "max"), (parse_val(t, params) for t in rest)), uic=len(rest) < len(toks) - 3)
                analyses.append(("tran", (parse_val(toks[1], params), parse_val(toks[2], params))))
            elif cmd == ".noise":
                # .noise v(out) vin dec 30 10 100k
                cards_of["noise"] = line
                named.append((line, _probed(toks[1])))
                analyses.append(("noise", (_probed(toks[1]), toks[2].lower(), toks[3].lower(), int(round(parse_val(toks[4], params))), parse_val(toks[5], params), parse_val(toks[6], params))))
            elif cmd == ".sens":
                named.append((line, _probed(toks[1])))
                analyses.append(("sens", (_probed(toks[1]),)))
            elif cmd == ".mc":
                left_out.append(".mc runs in viewer/spice.mjs only: this is the circuit without its spread")
            elif cmd not in OUTPUT:
                raise ValueError(f"Unsupported {cmd}: {line}")
            if cmd in (".ac", ".noise") and analyses[-1][1][-4][:3] not in ("dec", "oct", "lin"):
                raise ValueError(f"Unsupported kind of sweep {analyses[-1][1][-4]!r}: {line}")
            if cmd in (".ac", ".noise") and not (analyses[-1][1][-3] >= 1 and 0.0 < analyses[-1][1][-2] <= analyses[-1][1][-1]):
                raise ValueError(f"{cmd} needs a point or more, and frequencies above zero that rise: {line}")
        else:
            top_elem_lines.append(line)

    where.line = ""
    expanded = _expand_subckts(top_elem_lines, subckts, models=models, everywhere=frozenset(everywhere), where=where, scope=params, add_model=add_model)
    elements, lines = [], {}
    for where.line in expanded:
        el = _parse_elem_line(where.line, params if where.line.params is None else where.line.params, models)
        if el.name in lines:
            raise ValueError(f"Unsupported: a second part is named {el.name}")
        elements.append(el)
        lines[el.name] = where.line
    kinds, nodes = {el.name: el.kind for el in elements}, {"0", *(n for el in elements for n in el.nodes)}
    for el in elements:
        where.line = lines[el.name]
        for ref in (el.ref, el.ref2) if el.kind == "K" else ():
            if kinds.get(ref) != "L":
                raise ValueError(f"Unknown inductor {ref}, which {el.name} couples")
    for where.line, n in named:
        if n not in nodes:
            raise ValueError(f"Unknown node {n}: it is not in the circuit")
        if n == "0" and where.line.split()[0].lower() in (".sens", ".noise"):
            raise ValueError("Unsupported output v(0): ground has no noise and depends on nothing")
    for kind, args in analyses:
        where.line = cards_of.get(kind, "")
        for src, step in zip(args[0::4], args[3::4]) if kind == "dc" else [(args[1], 1.0)] if kind == "noise" else []:
            if kinds.get(src) not in (("V", "I", "R") if kind == "dc" else ("V", "I")) and (kind, src) != ("dc", "temp"):
                raise ValueError(f"Unknown source {src} in .{kind}: it is not in the circuit")
            if step == 0.0:
                raise ValueError("Cannot parse .dc: its step is zero")
        if kind == "tran":
            for el in elements:
                el.wave = el.wave and el.wave.complete(*args)
    where.line = ""
    for name in dict.fromkeys(el.model for el in elements if el.model):
        if name in models:
            cards.check(name, *models[name])
        elif not name.endswith("_default"):
            raise ValueError(f"Unknown .model {name!r}")
    if not analyses:
        analyses.append(("op", ()))
    return Deck(title=title, elements=elements, models=models, analyses=analyses, params=params, ic=ic, options=options, optimize=optimize,
                nodeset=nodeset, tran=tran, left_out=left_out, **{k: v if k == "gmin" else v + cards.ZERO_C for k, v in {**temps, **temp_card}.items()})


# ---- 3. Modified Nodal Analysis (MNA) Solver + Adjoint Sensitivity & Noise --------------------------------------

def _pnjlim(vnew: float, vold: float, vt: float, vcrit: float) -> float:
    if vnew > vcrit and abs(vnew - vold) > 2.0 * vt:
        if vold > 0.0:
            arg = 1.0 + (vnew - vold) / vt
            return vold + vt * math.log(arg) if arg > 0.0 else vcrit
        return vt * math.log(vnew / vt)
    return vnew


def freq_grid(kind: str, pts: int, fstart: float, fstop: float) -> np.ndarray:
    """ngspice's .ac/.noise grid: DEC is respaced to land on fstop, OCT steps by exactly 2^(1/pts), LIN is even."""
    if kind.startswith("lin"):
        return np.linspace(fstart, fstop, max(1, pts))
    if fstart == fstop:
        return np.array([fstart])
    if kind.startswith("dec"):
        n = max(1, math.floor(pts * math.log10(fstop / fstart) + 1e-9))
        return fstart * (fstop / fstart) ** (np.arange(n + 1) / n)
    n = max(1, math.floor(pts * math.log2(fstop / fstart) + 1e-9))
    return fstart * 2.0 ** (np.arange(n + 1) / pts)


def highest_difference(ts: list[float], ys: list[np.ndarray]) -> np.ndarray:
    """The highest divided difference: the leading coefficient of the polynomial through (ts, ys)."""
    return sum(y * (1.0 / math.prod(a - b for b in ts if b != a)) for a, y in zip(ts, ys))


def through(ts: list[float], ys: list[np.ndarray], t: float) -> np.ndarray:
    """The polynomial through (ts, ys), at t."""
    return sum(y * math.prod((t - b) / (a - b) for b in ts if b != a) for a, y in zip(ts, ys))


def with_terminal_resistors(deck: Deck) -> Deck:
    """The series resistances of each device as resistors to internal nodes, which are named name#terminal."""
    out: list[Element] = []
    for el in deck.elements:
        mp = deck.models.get(el.model, ("", {}))[1]
        nodes = list(el.nodes)
        for param, i, terminal in cards.SERIES.get(el.kind, ()):
            r = cards.series(el.kind, param, mp, el.extra)
            if r > 0.0:
                nodes[i] = f"{el.name}#{terminal}"
                out.append(Element("R", f"{el.name}#{param}", [el.nodes[i], nodes[i]], val=r))
        if el.kind == "Q" and mp.get("xcjc", 1.0) < 1.0:
            nodes = [*nodes[:3], *(nodes[3:] or ["0"]), el.nodes[1]]    # the outer part of CJC starts at the base terminal
        out.append(replace(el, nodes=nodes) if nodes != el.nodes else el)
    return replace(deck, elements=out)


def afloat(elements: list[Element]) -> set[str]:
    """Nodes with no DC path to ground. Nothing would fix their potential, so they get GMIN to ground."""
    parent: dict[str, str] = {}

    def root(n: str) -> str:
        while parent.setdefault(n, n) != n:
            n = parent[n]
        return n

    for el in elements:
        n = el.nodes
        joined = {"M": [n[0], *n[2:]], "C": [], "I": [], "G": [], "F": [], "K": [], "E": n[:2], "S": n[:2], "Q": n[:3],
                  "B": n[:2] if el.ref == "v" else []}.get(el.kind, n) if n else []
        for m in n:
            root(m)
        for m in joined[1:]:
            parent[root(m)] = root(joined[0])
    return {n for n in parent if root(n) != root("0")}


class MNACircuit:
    def __init__(self, deck: Deck, gmin: float | None = None):
        self.deck = deck = with_terminal_resistors(deck)
        self.gmin = deck.gmin if gmin is None else gmin
        self.fns = device_fns()
        self.vt = cards.vt(deck.temp)
        self.cards: dict[tuple[str, str], Any] = {}     # what cards.py made of each element
        self._equations: equations.Equations | None = None
        self.closed = {el.name: el.extra["on"] > 0.0 for el in deck.elements if el.kind == "S"}
        self.linear = not any(el.kind in "DQJMB" for el in deck.elements)
        self.shunt = 0.0         # conductance from every node to ground, while solve_nr feels its way
        node_set: list[str] = []
        for el in deck.elements:
            for n in el.nodes:
                if n != "0" and n not in node_set:
                    node_set.append(n)
        self.nodes = [n for n in node_set if "#" not in n]  # the deck's own nodes; internal ones follow
        self.node_idx = {n: i for i, n in enumerate(self.nodes + [n for n in node_set if "#" in n])}
        self.n_nodes = len(self.node_idx)

        self.leaky = [self.node_idx[n] for n in afloat(deck.elements)]
        self.branch_elems = [el for el in deck.elements if el.kind in ("V", "L", "E", "H") or el.kind == "B" and el.ref == "v"]
        self.branch_idx = {el.name: self.n_nodes + k for k, el in enumerate(self.branch_elems)}
        self.elem_by_name = {el.name: el for el in deck.elements}
        self.couplings = [el for el in deck.elements if el.kind == "K"]
        self.dim = self.n_nodes + len(self.branch_elems)
        for el in deck.elements:
            for kind, name, other in expr.probes(el.expr):
                for n in (name, other):
                    if n and _norm_node(n) != "0" and (n not in self.branch_idx if kind == "i" else n not in self.node_idx):
                        raise ValueError(f"Unknown {kind}({n}), which {el.name} reads: it is not in the circuit")
            if el.kind in "FHS" and el.ref and el.ref not in self.branch_idx:
                raise ValueError(f"Unknown source {el.ref}, whose current {el.name} senses: it is not in the circuit")

    def reset(self) -> None:
        """Element values or models have changed."""
        self.cards.clear()
        self._equations = None

    @property
    def equations(self) -> equations.Equations:
        if self._equations is None:
            self._equations = equations.Equations(self)
        return self._equations

    def _card(self, what: str, el: Element, make: Any) -> Any:
        key = (what, el.name)
        if key not in self.cards:
            self.cards[key] = make()
        return self.cards[key]

    def _model(self, el: Element, default: str) -> tuple[str, dict[str, float]]:
        return self.deck.models.get(el.model, (default, {}))

    def v_node(self, x: np.ndarray, n: str) -> float:
        return 0.0 if n == "0" else float(x[self.node_idx[n]])

    def _diode(self, el: Element) -> cards.Diode:
        return self._card("D", el, lambda: cards.diode(self._model(el, "d")[1], el.extra, self.deck.temp, self.deck.tnom))

    def _diode_at(self, el: Element, x: np.ndarray) -> list[float]:
        """Current, conductance, charge and capacitance."""
        p = self._diode(el)
        return self.fns["diode_all"](self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1]), *p.junction, self.gmin, *p.rest)

    def _mos_size(self, el: Element) -> tuple[float, float, float]:
        """Width, length, and oxide capacitance per area (0 when the model gives none)."""
        return cards.mos_size(self._model(el, "nmos")[1], el.extra)

    def _mos_params(self, el: Element) -> cards.Mos:
        return self._card("M", el, lambda: cards.mos(*self._model(el, "nmos"), el.extra, self.deck.temp, self.deck.tnom))

    def _jfet(self, el: Element) -> cards.Jfet:
        return self._card("J", el, lambda: cards.jfet(*self._model(el, "njf"), el.extra, self.deck.temp, self.deck.tnom))

    def _bjt(self, el: Element) -> cards.Bjt:
        return self._card("Q", el, lambda: cards.bjt(*self._model(el, "npn"), el.extra, self.deck.temp, self.deck.tnom))

    def _value(self, el: Element) -> float:
        """A resistor's, capacitor's or inductor's value at the circuit's temperature."""
        return el.val * cards.passive(el.extra, self.deck.temp, self.deck.tnom) * (el.extra.get("m", 1.0) if el.kind == "C" else 1.0 / el.extra.get("m", 1.0)) if el.extra else el.val

    def _temp(self, el: Element) -> float:
        return cards.temperature(el.extra, self.deck.temp)

    def _switch(self, el: Element, x: np.ndarray) -> tuple[bool, float, float]:
        """Whether a switch wants to be closed, and its distance past the level that decides."""
        mp = self._model(el, "sw")[1]
        level, width = (mp.get("it", 0.0), mp.get("ih", 0.0)) if el.ref else (mp.get("vt", 0.0), mp.get("vh", 0.0))
        now = float(x[self.branch_idx[el.ref]]) if el.ref else self.v_node(x, el.nodes[2]) - self.v_node(x, el.nodes[3])
        edge = level - width if self.closed[el.name] else level + width
        return (now > edge or self.closed[el.name] and now == edge), now - edge, max(abs(now), abs(edge))

    def _switch_g(self, el: Element) -> float:
        mp = self._model(el, "sw")[1]
        return 1.0 / (mp.get("ron", 1.0) if self.closed[el.name] else mp.get("roff", 1.0 / self.gmin))

    def _expr(self, el: Element, x: np.ndarray, t: float | None) -> tuple[float, dict[int, float]]:
        """A B source's value and its derivatives by the unknowns."""
        place = lambda kind, n: self.branch_idx[n] if kind == "i" else self.node_idx.get(_norm_node(n), -1)
        read = lambda kind, n: float(x[place(kind, n)]) if place(kind, n) >= 0 else 0.0
        val, slopes = expr.evaluate(el.expr, read, t or 0.0)
        return val, {place(*k): g for k, g in slopes.items() if place(*k) >= 0}

    def _mos_bias(self, el: Element, x: np.ndarray, pol: float) -> tuple[float, float, float, float]:
        """pol * (Vg, Vd, Vs, Vb)."""
        nd, ng, ns, nb = el.nodes
        return tuple(pol * self.v_node(x, n) for n in (ng, nd, ns, nb))

    def _mos_channel(self, el: Element, x: np.ndarray) -> tuple[float, tuple[float, float, float, float]]:
        """Drain current and its derivatives by the gate, drain, source and bulk voltages."""
        m, fns = self._mos_params(el), self.fns
        vg, vd, vs, vb = v = self._mos_bias(el, x, m.pol)
        if m.ekv:
            ids, *g = fns["ekv_channel"](*v, *m.channel)
            return m.pol * ids, tuple(g)
        a = (vg - vs, vd - vs, vb - vs, *m.channel)
        ids, gm, gds, gmb = fns["mos_channel"](*a)
        return m.pol * ids, (gm, gds, -(gm + gds + gmb), gmb)

    def _flicker(self, el: Element, current: float) -> tuple[float, float]:
        """Flicker noise as (a, b): density a / f^b in A^2/Hz, from the model's KF and AF."""
        _, mp = self.deck.models.get(el.model, ("", {}))
        return mp.get("kf", 0.0) * abs(current) ** mp.get("af", 1.0), 1.0

    def _mos_noise(self, el: Element, x: np.ndarray) -> tuple[float, float, float]:
        """Channel noise: thermal density in A^2/Hz, then flicker as _flicker has it."""
        m = self._mos_params(el)
        ids, (gm, *_) = self._mos_channel(el, x)
        _, mp = self.deck.models.get(el.model, ("", {}))
        nlev = mp.get("nlev", 2.0)
        if m.ekv:
            vt, phi, gam, beta, _, eta, _, ut = m.channel
            thermal = 4.0 * BOLTZMANN_K * self._temp(el) * self.fns["ekv_gn"](*self._mos_bias(el, x, m.pol), vt, phi, gam, beta, eta, ut)
        elif nlev == 3.0:
            vg, vd, vs, vb = self._mos_bias(el, x, m.pol)
            vt, kp, _, gam, phi = m.channel
            thermal = (8.0 / 3.0) * BOLTZMANN_K * self._temp(el) * self.fns["mos_gn"](vg - vs, vd - vs, vb - vs, vt, kp, gam, phi)
        else:
            thermal = (8.0 / 3.0) * BOLTZMANN_K * self._temp(el) * abs(gm)
        w, l, cox = self._mos_size(el)
        cox = cox or EPS_OX / 1e-7   # SPICE assumes 100 nm of oxide if not told
        if nlev >= 2.0:
            return thermal, mp.get("kf", 0.0) * gm**2 / (cox * w * l), mp.get("af", 1.0)
        a, b = self._flicker(el, ids)
        return thermal, a / (cox * l * (w if nlev == 1.0 else l)), b

    def _bjt_bias(self, el: Element, x: np.ndarray, pol: float) -> tuple[float, float]:
        """pol * (Vbe, Vbc)."""
        vc, vb, ve = (self.v_node(x, n) for n in el.nodes[:3])
        return pol * (vb - ve), pol * (vb - vc)

    def eval_residual_and_jacobian(
        self,
        x: np.ndarray,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
        held: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, equations.State | None]:
        eq = self.equations
        return eq.evaluate(x, eq.drive(t, dc_overrides), t, tran_ctx, held)

    def solve_nr(
        self,
        x_init: np.ndarray | None = None,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
        apply_ic: bool = False,
        max_iter: int = 130,
    ) -> tuple[np.ndarray, equations.State | None, float, int]:
        """The circuit's solution. In .tran the switches stay as they are; otherwise they settle here."""
        held = self.deck.ic if apply_ic else None
        if x_init is None:
            self.closed = {el.name: el.extra["on"] > 0.0 for el in self.deck.elements if el.kind == "S"}
            if self.deck.nodeset and not held:       # start from the solution with those nodes held, then let go
                x_init = self._solve(None, t, dc_overrides, None, self.deck.nodeset, max_iter)[0]
        for _ in range(2 * len(self.closed) + 1):
            out = self._solve(x_init, t, dc_overrides, tran_ctx, held, max_iter)
            wants = {el.name: self._switch(el, out[0])[0] for el in self.deck.elements if el.kind == "S"}
            if tran_ctx is not None:
                return out
            if wants == self.closed:
                self.refuse_singular(out[0], t, None, held)
                return out
            self.closed, x_init = wants, out[0]
        raise Drift("the switches find no state to rest in")

    def refuse_singular(self, x: np.ndarray, t: float | None = None, tran_ctx: dict[str, Any] | None = None, held: dict[str, float] | None = None) -> None:
        """Rounding makes up a solution to singular equations."""
        if self.equations.singular(x, t, tran_ctx, held):
            raise Drift(SINGULAR)

    def _solve(self, x_init: np.ndarray | None, t: float | None, dc_overrides: dict[str, float] | None, tran_ctx: dict[str, Any] | None,
               held: dict[str, float] | None, max_iter: int) -> tuple[np.ndarray, equations.State | None, float, int]:
        eq, why, worst = self.equations, "", None       # worst: a size for each unknown, the largest where it went wrong

        def newton(x: np.ndarray, iters: int, **src: Any) -> tuple[np.ndarray, equations.State | None, float, int, bool]:
            nonlocal why, worst
            state, kcl_err, size, drive = None, 0.0, np.inf, eq.drive(**src)
            for it in range(1, iters + 1):
                try:
                    f, J, state = eq.evaluate(x, drive, src["t"], tran_ctx, held)
                    kcl_err = float(abs(f).max()) if self.dim else 0.0
                    if kcl_err < 1e-15 and self.linear:      # else a node that only GMIN holds could still be off
                        return x, state, kcl_err, it, True
                    dx = np.linalg.solve(J, -f)
                except np.linalg.LinAlgError:
                    why, worst = "singular matrix", np.linalg.svd(J)[2][-1]      # what the equations leave open
                    return x, state, np.inf, it, False
                except ArithmeticError as e:
                    why, worst = str(e), None
                    return x, state, np.inf, it, False
                if equations.settled(kcl_err, float(abs(dx).max())):
                    return x, state, kcl_err, it, True
                size = float((abs(dx) / np.maximum(1.0, abs(x))).max())       # each unknown by its own size: a large one must not excuse the others
                least, stale = (size, 0) if it == 1 or size < least else (least, stale + 1)
                if stale >= STALE and kcl_err < DRIFT and size < 1e-9:       # as at the end: more steps would only move the rounding about
                    return x, state, kcl_err, it, True
                x = eq.limit(x, dx, _pnjlim)
            why, worst = f"max residual = {kcl_err:.3e} A (limit {DRIFT:.1e} A)", f if kcl_err >= DRIFT else dx / np.maximum(1.0, abs(x))
            # Rounding can hold a circuit with large currents above those limits: then the steps have to be of its size.
            return x, state, kcl_err, iters, kcl_err < DRIFT and size < 1e-9

        found = newton(np.zeros(self.dim) if x_init is None else x_init.copy(), max_iter, t=t, overrides=dc_overrides)
        if not found[-1] and tran_ctx is None:
            x = np.zeros(self.dim, dtype=np.float64)
            for alpha in np.linspace(0.1, 1.0, 10):      # raise the sources from zero
                scaled = {el.name: alpha * (dc_overrides or {}).get(el.name, el.wave.eval_at(t) if t is not None and el.wave else el.dc)
                          for el in self.deck.elements if el.kind in ("V", "I")}
                found = newton(x, 80, t=t, overrides=scaled)
                x = found[0]
            if not found[-1]:                            # lower a conductance from every node to ground
                x, g, by = np.zeros(self.dim, dtype=np.float64), 1.0, 10.0
                try:
                    while True:
                        self.shunt = g if g > 1e-13 else 0.0
                        found = newton(x, 80, t=t, overrides=dc_overrides)
                        if found[-1]:
                            x = found[0]
                            if self.shunt == 0.0:
                                break
                            last, by = g, min(10.0, by * by)
                        elif g == 1.0 or by < 1.01:
                            break
                        else:                            # too far down at once
                            by = math.sqrt(by)
                        g = last / by
                finally:
                    self.shunt = 0.0
        x, state, kcl_err, it, ok = found
        if not ok:
            if self.linear:                              # its Jacobian is the same everywhere
                self.refuse_singular(np.ones(self.dim), t, tran_ctx, held)
            named = [f"v({n})" for n in self.node_idx] + [f"i({el.name})" for el in self.branch_elems]
            raise Drift(f"KCL failed to converge{'' if worst is None else f' at {named[int(np.argmax(np.abs(worst)))]}'}: {why}")
        return x, state, kcl_err, it

    def pack_point(self, x: np.ndarray) -> dict[str, float]:
        out = {f"v({n})": float(x[self.node_idx[n]]) for n in self.nodes}
        for el in self.branch_elems:
            out[f"i({el.name})"] = float(x[self.branch_idx[el.name]])
        return out

    def _build_ac_reactive(self, x_op: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        b_ac = np.zeros(self.dim, dtype=np.complex128)
        for el in self.deck.elements:
            if el.kind in ("V", "I") and el.ac_mag != 0.0:
                ph = el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
                if el.kind == "V":
                    b_ac[self.branch_idx[el.name]] += ph
                    continue
                for n, sign in zip(el.nodes, (-1.0, 1.0)):
                    if n != "0":
                        b_ac[self.node_idx[n]] += sign * ph
        return self.equations.capacitance(x_op), b_ac

    def run_ac(self, sweep_kind: str, pts: int, fstart: float, fstop: float) -> dict[str, Any]:
        x_op, _, kcl_op, _ = self.solve_nr()
        _, J_dc, _ = self.eval_residual_and_jacobian(x_op)
        freqs = freq_grid(sweep_kind, pts, fstart, fstop)

        C_ac, b_ac = self._build_ac_reactive(x_op)
        at = {f"v({n})": self.node_idx[n] for n in self.nodes} | {f"i({el.name})": self.branch_idx[el.name] for el in self.branch_elems}
        traces = {k: np.zeros(len(freqs), dtype=np.complex128) for k in at}
        for k, f_hz in enumerate(freqs):
            sol = np.linalg.solve(J_dc.astype(np.complex128) + 1j * (2.0 * math.pi * float(f_hz)) * C_ac, b_ac)
            for name, i in at.items():
                traces[name][k] = sol[i]
        return dict(kind="ac", freq=freqs, traces=traces, op=self.pack_point(x_op), worst_kcl=kcl_op)

    def run_noise(self, out_node: str, vin_name: str, sweep_kind: str, pts: int, fstart: float, fstop: float) -> dict[str, Any]:
        """Adjoint MNA small-signal thermal, shot and flicker noise density (V/sqrt(Hz))."""
        x_op, _, kcl_op, _ = self.solve_nr()
        _, J_dc, _ = self.eval_residual_and_jacobian(x_op)
        C_ac, b_ac = self._build_ac_reactive(x_op)
        freqs = freq_grid(sweep_kind, pts, fstart, fstop)

        out_i = self.node_idx[out_node]
        e_out = np.zeros(self.dim, dtype=np.complex128)
        e_out[out_i] = 1.0

        # Each source as (from, to, white, a, b): current noise white + a / f^b, in A^2/Hz, at the operating point.
        # GMIN's current counts as any other does, as in ngspice: a part that is off has nothing else.
        fns = self.fns
        noise_sources: list[tuple[int, int, float, float, float]] = []
        at = lambda n: self.node_idx.get(n, -1)
        for el in self.deck.elements:
            if el.kind == "R":
                r = cards.ohms(self._value(el))
                if r < 0.0:              # ngspice takes its noise off that of the others
                    raise ValueError(f"Unsupported .noise with the negative resistor {el.name}: there is no noise model for one")
                si = 4.0 * BOLTZMANN_K * self._temp(el) / r
                noise_sources.append((at(el.nodes[0]), at(el.nodes[1]), si, 0.0, 1.0))
            elif el.kind == "D":
                id_dc = abs(self._diode_at(el, x_op)[0])
                noise_sources.append((at(el.nodes[0]), at(el.nodes[1]), 2.0 * Q_ELEM * id_dc, *self._flicker(el, id_dc)))
            elif el.kind == "M":
                nd, _, ns, _ = el.nodes
                noise_sources.append((at(nd), at(ns), *self._mos_noise(el, x_op)))
            elif el.kind == "J":
                nd, ng, ns = el.nodes
                pol, (vto, beta, lam), (i_s, ut, *_) = self._jfet(el)
                a = (pol * (self.v_node(x_op, ng) - self.v_node(x_op, ns)), pol * (self.v_node(x_op, nd) - self.v_node(x_op, ns)), vto, beta, lam, 0.0)
                drain = fns["jfet_ids"](*a) - fns["diode_i_z"](a[0] - a[1], i_s, ut, *equations.NO_BREAKDOWN, self.gmin)      # the gate's junction included
                noise_sources.append((at(nd), at(ns), (8.0 / 3.0) * BOLTZMANN_K * self._temp(el) * abs(fns["jfet_gm"](*a)), *self._flicker(el, drain)))
            elif el.kind == "Q":
                nc, nb, ne = el.nodes[:3]
                pol, currents, *_ = self._bjt(el)
                ic_dc, ib_dc = map(abs, fns["bjt_currents"](*self._bjt_bias(el, x_op, pol), *currents, self.gmin)[:2])
                noise_sources.append((at(nc), at(ne), 2.0 * Q_ELEM * ic_dc, 0.0, 1.0))
                noise_sources.append((at(nb), at(ne), 2.0 * Q_ELEM * ib_dc, *self._flicker(el, ib_dc)))

        onoise = np.zeros(len(freqs), dtype=np.float64)
        inoise = np.zeros(len(freqs), dtype=np.float64)
        b_vin = np.zeros(self.dim, dtype=np.complex128)
        vin = next(el for el in self.deck.elements if el.name == vin_name)
        if vin.kind == "V":
            b_vin[self.branch_idx[vin_name]] = 1.0
        else:                            # then the input noise is a current
            for node, amps in zip(vin.nodes, (-1.0, 1.0)):
                if at(node) >= 0:
                    b_vin[at(node)] += amps

        for k, f_hz in enumerate(freqs):
            Y = J_dc.astype(np.complex128) + 1j * (2.0 * math.pi * float(f_hz)) * C_ac
            adj = np.linalg.solve(Y.T, e_out)
            sv = 0.0
            for n1, n2, white, a, b in noise_sources:
                z_tr = (adj[n1] if n1 >= 0 else 0.0) - (adj[n2] if n2 >= 0 else 0.0)
                sv += float(abs(z_tr) ** 2) * (white + a / float(f_hz) ** b)
            onoise[k] = math.sqrt(max(0.0, sv))
            inoise[k] = onoise[k] / max(1e-30, float(abs(np.linalg.solve(Y, b_vin)[out_i])))

        df = np.diff(freqs)
        v2_mid = 0.5 * (onoise[:-1] ** 2 + onoise[1:] ** 2)
        rms_total = math.sqrt(max(0.0, float(np.sum(v2_mid * df))))
        return dict(kind="noise", out_node=out_node, freq=freqs, onoise=onoise, inoise=inoise,
                    integrated_rms_v=rms_total, op=self.pack_point(x_op), worst_kcl=kcl_op)

    def run_sens(self, out_node: str) -> dict[str, Any]:
        """Exact DC adjoint sensitivity dV(out)/dp and normalized p * dV(out)/dp via J^T lambda = e_out."""
        x_op, _, kcl_op, _ = self.solve_nr()
        _, J_dc, _ = self.eval_residual_and_jacobian(x_op)
        out_i = self.node_idx[out_node]
        e_out = np.zeros(self.dim, dtype=np.float64)
        e_out[out_i] = 1.0
        # f(x, p) = 0 => J dx/dp + df/dp = 0 => dx_out/dp = - e_out^T J^{-1} (df/dp) = - adj^T (df/dp)
        adj = np.linalg.solve(J_dc.T, e_out)
        items: list[dict[str, Any]] = []
        fns = self.fns
        for el in self.deck.elements:
            if el.kind == "R":
                # f_n1 += (v1 - v2)/R => df_n1/dR = -(v1 - v2)/R^2
                dv = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                df_dp = -dv / (self._value(el) * el.val)
                a1 = adj[self.node_idx[el.nodes[0]]] if el.nodes[0] != "0" else 0.0
                a2 = adj[self.node_idx[el.nodes[1]]] if el.nodes[1] != "0" else 0.0
                dv_dp = -float((a1 - a2) * df_dp)
                items.append(dict(element=el.name, param="R", value=el.val, dv_dp=dv_dp, norm=dv_dp * el.val))
            elif el.kind == "V":
                bi = self.branch_idx[el.name]
                # f_bi = v1 - v2 - Vdc => df_bi/dVdc = -1 => dVout/dVdc = adj[bi]
                dv_dp = float(adj[bi])
                items.append(dict(element=el.name, param="DC", value=el.dc, dv_dp=dv_dp, norm=dv_dp * el.dc))
            elif el.kind == "I":
                a1 = adj[self.node_idx[el.nodes[0]]] if el.nodes[0] != "0" else 0.0
                a2 = adj[self.node_idx[el.nodes[1]]] if el.nodes[1] != "0" else 0.0
                dv_dp = -float(a1 - a2)
                items.append(dict(element=el.name, param="DC", value=el.dc, dv_dp=dv_dp, norm=dv_dp * el.dc))
            elif el.kind == "D":
                Is, nVt, bv, ibv, has_bv = self._diode(el).junction
                vd = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                id_only = fns["diode_i_z"](vd, Is, nVt, *equations.NO_BREAKDOWN, 0.0)
                df_dIs = id_only / max(1e-30, Is)
                ikf, isr, vtr, _, _, vj, mj = self._diode(el).rest
                if ikf > 0.0:
                    slope = lambda knee: fns["diode_all"](vd, Is, nVt, *equations.NO_BREAKDOWN, 0.0, knee, isr, vtr, 0.0, 0.0, vj, mj)[1]
                    df_dIs *= slope(ikf) / max(1e-300, slope(0.0))
                a1 = adj[self.node_idx[el.nodes[0]]] if el.nodes[0] != "0" else 0.0
                a2 = adj[self.node_idx[el.nodes[1]]] if el.nodes[1] != "0" else 0.0
                dv_dIs = -float((a1 - a2) * df_dIs)
                items.append(dict(element=el.name, param="IS", value=Is, dv_dp=dv_dIs, norm=dv_dIs * Is))
                if has_bv > 0.5:
                    # f_z = -ibv * exp(-(vd + bv)/nVt) => df_z/dbv = +(ibv/nVt)*exp(-(vd+bv)/nVt)
                    u_z = -(vd + bv) / nVt
                    df_dbv = (ibv / nVt) * math.exp(min(u_z, 80.0))
                    dv_dbv = -float((a1 - a2) * df_dbv)
                    items.append(dict(element=el.name, param="BV", value=bv, dv_dp=dv_dbv, norm=dv_dbv * bv))
        return dict(kind="sens", out_node=out_node, v_out=float(x_op[out_i]), items=items, op=self.pack_point(x_op), worst_kcl=kcl_op)

    def run_dc(self, *args: Any) -> dict[str, Any]:
        """Sweep a source, a resistor or the temperature, and with eight arguments another one around it."""
        def points(start: float, stop: float, step: float) -> np.ndarray:
            n = int(math.floor(abs(stop - start) / abs(step) + 1e-9)) + 1
            return start + np.arange(n) * math.copysign(step, stop - start)

        keys, worst = [*(f"v({n})" for n in self.nodes), *(f"i({el.name})" for el in self.branch_elems)], 0.0
        places = [*(self.node_idx[n] for n in self.nodes), *(self.branch_idx[el.name] for el in self.branch_elems)]
        temp, values = self.deck.temp, {el.name: el.val for el in self.deck.elements if el.kind == "R"}

        def put(name: str, v: float, sources: dict[str, float]) -> None:
            if name == "temp":
                self.deck.temp = v + cards.ZERO_C
                self.vt = cards.vt(self.deck.temp)
            elif name in values:
                self.elem_by_name[name].val = v
            else:
                sources[name] = v
                return
            self.reset()

        def curve(sources: dict[str, float]) -> dict[str, np.ndarray]:
            nonlocal worst
            x, rows = None, []
            for v in sweep:
                put(args[0], float(v), sources)
                x, _, kcl, _ = self.solve_nr(x_init=x, dc_overrides=sources)
                worst = max(worst, kcl)
                rows.append(x[places])
            return dict(zip(keys, np.array(rows).T))

        sweep, curves = points(*args[1:4]), []
        try:
            if len(args) < 8:
                return dict(kind="dc", sweep=sweep, src=args[0], traces=curve({}), worst_kcl=worst)
            sweep2 = points(*args[5:8])
            for v2 in sweep2:
                sources: dict[str, float] = {}
                put(args[4], float(v2), sources)
                curves.append(dict(v2=float(v2), traces=curve(sources)))
        finally:
            for name in {args[0], *args[4:5]} & {"temp", *values}:
                put(name, temp - cards.ZERO_C if name == "temp" else values[name], {})
        return dict(kind="dc2", src=args[0], src2=args[4], sweep=sweep, sweep2=sweep2,
                    curves=curves, traces=curves[-1]["traces"], worst_kcl=worst)

    def _start_uic(self) -> tuple[np.ndarray, equations.State | None, float, int]:
        """The start of `.tran ... uic`: no operating point, only what .ic and the IC of capacitors and inductors say."""
        x = np.zeros(self.dim)
        for n, v in self.deck.ic.items():
            if n in self.node_idx:
                x[self.node_idx[n]] = v
        for el in self.deck.elements:
            if el.kind == "L":
                x[self.branch_idx[el.name]] = el.extra.get("ic", 0.0)
        for _ in range(2):
            self.closed = {el.name: self._switch(el, x)[0] for el in self.deck.elements if el.kind == "S"}
        state = self.eval_residual_and_jacobian(x, t=0.0)[2]
        for el in self.deck.elements:
            if el.kind == "C" and "ic" in el.extra and el.name in self.equations.charge_of:
                state.q[self.equations.charge_of[el.name]] = self._value(el) * el.extra["ic"]
        return x, state, 0.0, 0

    def run_tran(self, tstep: float, tstop: float) -> dict[str, Any]:
        """Transient with the step set by local truncation error; samples land on multiples of tstep.

        Between source corners the rule is trapezoidal, or Gear-2 (variable-step BDF2, which damps
        what the trapezoidal rule lets ring) under `.option method=gear`. Either is entered by one
        Backward-Euler step because currents jump at a corner. The error of a step is Milne's: the
        corrector's charge (or flux) minus what the previous three points predict, scaled to the
        rule's own truncation error.
        `.option step=fixed` turns the control off and never steps past an output.
        A switch flips at the end of a step: one that would flip inside a step shortens it, and the flip
        is a corner like those of the sources.
        """
        n = max(1, math.ceil(tstop / tstep - 1e-9))
        dt = tstop / n
        tiny, h_min = 1e-9 * dt, 1e-6 * dt
        fixed = self.deck.options.get("step") == "fixed"
        gear = self.deck.options.get("method", "trap") == "gear"
        h_max = min(dt if fixed else max(dt, tstop / 50.0), self.deck.tran.get("max") or np.inf)
        # A circuit without charges has no truncation error to say how fast its sources are.
        h_max = min([h_max, *(1.0 / (32.0 * el.wave.fastest) for el in self.deck.elements if el.wave and el.wave.fastest > 0.0)])

        x, state, worst, _ = self._start_uic() if self.deck.tran.get("uic") else self.solve_nr(t=0.0, apply_ic=bool(self.deck.ic))
        switches = [el for el in self.deck.elements if el.kind == "S"]
        out = np.zeros((n + 1, self.dim))
        out[0] = x
        q_max = np.maximum(Q_FLOOR, np.abs(state.q))
        # A junction that has stopped conducting holds a tiny part of its largest charge, and that part sets its
        # voltage. So a charge that is not a plain capacitor's counts by what it is now, or what its voltage makes of its capacitance.
        curved = self.equations.curved
        u_max = state.curved[1]

        def scale(q: np.ndarray, st: equations.State) -> np.ndarray:
            """What each charge's error is measured against."""
            size = np.maximum(q_max, np.abs(q))
            if len(curved):
                c, u = st.curved
                size[curved] = np.maximum(Q_FLOOR, np.minimum(size[curved], np.maximum(np.abs(q[curved]), c * np.maximum(u_max, u))))
            return size
        x_max = np.maximum(np.where(np.arange(self.dim) < self.n_nodes, 1e-6, 1e-9), np.abs(x))
        marks = sorted({c for el in self.deck.elements if el.wave for c in el.wave.corners(tstop) if tiny < c < tstop - tiny})

        t, nxt, steps, rejected = 0.0, 1, 0, 0
        for mark in [*marks, tstop]:
            if mark - t <= tiny and mark != tstop:
                continue
            start = (t, x, state, nxt)
            # qs: charge history from the corner on. xs: solution history from the first step after
            # it, because currents and resistive voltages may jump at the corner itself.
            qs, xs = [(t, state.q)], []
            h, land, cross = dt / 256.0, fixed, None
            while mark - t > tiny:
                end = nxt * dt if land and nxt <= n and nxt * dt < mark - tiny else mark
                if cross is not None and tiny < cross - t < end - t:
                    end = cross
                left = end - t
                h_now = left if h >= left - tiny else h if fixed or h <= left / 2.0 else left / 2.0
                t_new = end if h_now == left else t + h_now
                first = len(qs) == 1
                # Every rule reads dq/dt = ag0 * q + hist.
                if first:
                    ag0 = 1.0 / h_now
                    hist = -ag0 * qs[-1][1]
                elif gear:
                    h_prev = qs[-1][0] - qs[-2][0]
                    ag0 = (2.0 * h_now + h_prev) / (h_now * (h_now + h_prev))
                    hist = h_now / (h_prev * (h_now + h_prev)) * qs[-2][1] - (h_now + h_prev) / (h_now * h_prev) * qs[-1][1]
                else:
                    ag0 = 2.0 / h_now
                    hist = -ag0 * qs[-1][1] - state.rate
                ctx = dict(ag0=ag0, state=state, hist=hist)
                # Newton starts where the last points were heading, and from the last point itself if that leads nowhere.
                found = None
                if len(xs) == 3 and not self.linear:
                    ahead = through([p[0] for p in xs], [p[1] for p in xs], t_new)
                    if steps >= COMPILE_AFTER:
                        found = self.equations.newton(ahead, self.equations.drive(t_new, None), ctx, PREDICTED_ITERATIONS)
                    try:
                        found = found or self.solve_nr(x_init=ahead, t=t_new, tran_ctx=ctx, max_iter=PREDICTED_ITERATIONS)
                    except Drift:
                        pass
                try:
                    x_new, st_new, kcl, _ = found or self.solve_nr(x_init=x, t=t_new, tran_ctx=ctx)
                except Drift:
                    if fixed or h_now <= 1.001 * h_min:
                        raise
                    rejected, h = rejected + 1, h_now / 8.0
                    continue
                if steps == 0 and self.deck.tran.get("uic"):      # no operating point has been looked at
                    self.refuse_singular(x_new, t_new, ctx)
                q_new = st_new.q

                # Largest error over its tolerance: charges by truncation, outputs by interpolation.
                err_q = err_x = 0.0
                if not fixed and len(qs) >= 2 and len(q_new):
                    ts = [p[0] for p in qs] + [t_new]
                    if len(qs) == 2:
                        c = (ts[1] - ts[0]) ** 2
                    elif gear:
                        c = (h_now * (h_now + h_prev)) ** 2 / (2.0 * h_now + h_prev)
                    else:
                        c = h_now ** 3 / 2.0
                    d = highest_difference(ts, [p[1] for p in qs] + [q_new])
                    err_q = float((c * abs(d) / (TRAN_RELTOL * scale(q_new, st_new))).max())
                if not fixed and len(xs) == 3:
                    ts = [p[0] for p in xs] + [t_new]
                    c = h_now * h_now / 4.0 * (t_new - ts[1])
                    d = highest_difference(ts, [p[1] for p in xs] + [x_new])
                    err_x = float((c * abs(d) / (INTERP_RELTOL * np.maximum(x_max, abs(x_new)))).max())

                tested = qs[1][0] - qs[0][0] if len(qs) == 2 else h_now     # the step the estimate is about
                if err_q > 1.0 and tested > h_min * 1.001:
                    rejected += 1
                    if len(qs) == 2:        # the Backward-Euler step out of the corner was too long: redo it
                        h = max(h_min, tested * max(0.1, 0.8 / math.sqrt(err_q)))
                        t, x, state, nxt = start
                        qs, xs = qs[:1], []
                    else:
                        h = max(h_min, h_now * max(0.1, 0.8 / math.cbrt(err_q)))
                    continue
                # Too curved to interpolate: step onto the output instead. Shrinking further would not
                # help, since a current that rings under the trapezoidal rule rings at any step.
                if err_x > 1.0 and not land and nxt <= n and nxt * dt < t_new - tiny:
                    rejected, land = rejected + 1, True
                    continue
                flips, aims = [], []
                for el in switches:
                    now, past, size = self._switch(el, x_new)
                    if now != self.closed[el.name]:
                        flips.append(el.name)
                        tol, before = 1e-6 * max(size, 1e-3), self._switch(el, x)[1]
                        if abs(past) > tol and h_now > 1.001 * h_min and before * past < 0.0:
                            aims.append(t + h_now * (abs(before) + 0.5 * tol) / (abs(before) + abs(past)))
                if aims:
                    rejected, cross = rejected + 1, max(t + h_min, min(aims))
                    continue
                land = fixed or err_x > 1.0
                steps += 1

                # Outputs inside the first step waited for this one: the corner is on the wrong side of a jump.
                if len(qs) == 2:
                    nxt = start[3]
                xs = [*xs[-2:], (t_new, x_new)]
                while nxt <= n and nxt * dt <= t_new + tiny:
                    out[nxt] = x_new if abs(nxt * dt - t_new) <= tiny else through([p[0] for p in xs], [p[1] for p in xs], nxt * dt)
                    nxt += 1
                qs = [*qs[-2:], (t_new, q_new)]
                if len(curved):
                    u_max = np.maximum(u_max, st_new.curved[1])
                q_max, x_max = np.maximum(q_max, np.abs(q_new)), np.maximum(x_max, np.abs(x_new))
                t, x, state, worst = t_new, x_new, st_new, max(worst, kcl)
                if flips:
                    self.closed.update((k, not self.closed[k]) for k in flips)
                    start = (t, x, state, nxt)
                    qs, xs = [(t, q_new)], []
                    h, land, cross = dt / 256.0, fixed, None
                    continue

                grow = 2.0 if fixed or len(qs) == 2 else min(2.0, 0.8 / math.cbrt(max(1e-9, err_q)))
                if h_now == left and not first and grow >= 1.0:
                    h = min(h_max, max(h, grow * h_now))    # cut short by a mark: that says nothing against h
                else:
                    h = min(h_max, max(h_min, h_now * max(0.5, grow)))

        labels = [*(f"v({k})" for k in self.node_idx), *(f"i({el.name})" for el in self.branch_elems)]
        kept = max(0, math.ceil(self.deck.tran.get("start", 0.0) / dt - 1e-9))
        return dict(kind="tran", time=np.arange(kept, n + 1) * dt, traces={k: out[kept:, i].copy() for i, k in enumerate(labels) if "#" not in k},
                    worst_kcl=worst, steps=steps, rejected=rejected)


def simulate(deck_or_text: Deck | str, gmin: float | None = None) -> dict[str, Any]:
    deck = parse_deck(deck_or_text) if isinstance(deck_or_text, str) else deck_or_text
    results: dict[str, Any] = {}
    if deck.left_out:
        results["left_out"] = deck.left_out
        warnings.warn("; ".join(deck.left_out), stacklevel=2)
    if deck.optimize:
        from optimize import optimize
        deck, results["optimize"] = optimize(deck)
    ckt = MNACircuit(deck, gmin=gmin)
    for kind, args in deck.analyses:
        if kind == "op":
            x, _, kcl, iters = ckt.solve_nr()
            results["op"] = dict(kind="op", values=ckt.pack_point(x), worst_kcl=kcl, iterations=iters)
        elif kind == "dc":
            r = ckt.run_dc(*args)
            results[r["kind"]] = r
            results["dc"] = r
        elif kind == "ac":
            results["ac"] = ckt.run_ac(*args)
        elif kind == "tran":
            results["tran"] = ckt.run_tran(*args)
        elif kind == "noise":
            results["noise"] = ckt.run_noise(*args)
        elif kind == "sens":
            results["sens"] = ckt.run_sens(*args)
    last_k = deck.analyses[-1][0]
    results["primary"] = results["dc"] if last_k == "dc" else results[last_k]
    return results
