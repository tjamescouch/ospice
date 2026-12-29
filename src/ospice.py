"""SPICE circuit engine driven by Selection Calculus (sel/devices.sel & sel/ensemble.sel).

    import ospice
    res = ospice.simulate(deck_text)      # .op, .dc (1D & 2D), .ac, .tran, .noise, .sens
    for step, prog, q, kcl in ospice.evolve(ospice.RECTIFIER_MC, chunks=30): ...

Supports R, C, L, K (mutual inductance / transformers), V, I (DC/AC/SIN/PULSE/PWL),
E (VCVS), G (VCCS), F (CCCS), H (CCVS), D (Shockley + Zener BV/IBV + CJO/TT),
M (NMOS/PMOS Level-1 with bulk junctions and Meyer capacitances, or EKV-style), J (NJF/PJF JFET), Q (NPN/PNP Gummel-Poon),
B (expression sources), S and W (switches), .temp, .nodeset, .tran uic, .subckt / .ends + X hierarchical subcircuits, .param, .ic, and adjoint .sens / .noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
import math
import pathlib
import re
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import sel

import expr
import models as cards
from models import BOLTZMANN_K, EPS_OX, Q_ELEM

HERE = pathlib.Path(__file__).resolve().parent.parent
DRIFT = 1e-5        # worst allowed nodal KCL imbalance (amperes)
TEMP_K = 300.15      # SPICE's default 27 C, for junctions and noise alike
VT_NOM = BOLTZMANN_K * TEMP_K / Q_ELEM
NO_BREAKDOWN = (100.0, 0.0, 0.0)  # bv, ibv, hasBv for diode_i_z
# Functions of the same arguments that are always wanted together, compiled as one so they share work.
BUNDLES = {
    "diode_all": ["diode_id", "diode_gd", "diode_qd", "diode_cd"],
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
VT_300K = 0.025852  # kT/q at 300 K, used only by the precompiled ensemble (sel/ensemble.sel)
GMIN_DEFAULT = 1e-12


class Drift(RuntimeError):
    pass


# ---- 1. SEL Device Table & Ensemble Driver ----------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def device_fns() -> dict[str, Any]:
    prog = sel.Program((HERE / "sel" / "devices.sel").read_text())
    names = [
        "diode_i_z", "diode_g_z", "diode_q", "diode_c", "diode_q_z", "diode_c_z",
        "mos_ids", "mos_gm", "mos_gds", "mos_gmb", "mos_gn",
        "ekv_gn",
        "jfet_ids", "jfet_gm", "jfet_gds",
    ]

    def compiled(name: str):
        # prog.fn(name) interprets the expression on every call (5 ms for a BJT derivative);
        # tracing the same SEL function once through jax.jit brings that to microseconds.
        f = prog[name]
        # The arguments go in as one array: JAX takes far longer to accept a dozen separate numbers.
        jitted = jax.jit(lambda a: jnp.asarray(prog.ev.value(f.call(prog.ev, tuple(a)))))

        def call(*a: float) -> float:
            with jax.enable_x64(True):
                return float(jitted(np.array(a, dtype=np.float64)))
        return call

    def bundled(members: list[str]):
        fs = [prog[n] for n in members]
        jitted = jax.jit(lambda a: jnp.stack([jnp.asarray(prog.ev.value(f.call(prog.ev, tuple(a)))) for f in fs]))

        def call(*a: float) -> list[float]:
            with jax.enable_x64(True):
                return np.asarray(jitted(np.array(a, dtype=np.float64))).tolist()
        return call

    return {n: compiled(n) for n in names} | {n: bundled(m) for n, m in BUNDLES.items()}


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
    "t": 1e12, "g": 1e9, "meg": 1e6, "x": 1e6, "k": 1e3,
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
    for k in ("meg", "mil", "t", "g", "x", "k", "m", "u", "n", "p", "f"):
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
        if self.kind == "pwl":
            if len(a) < 2:
                return 0.0
            pts = [(a[i], a[i + 1]) for i in range(0, len(a) - 1, 2)]
            if t <= pts[0][0]:
                return pts[0][1]
            if t >= pts[-1][0]:
                return pts[-1][1]
            for (t0, y0), (t1, y1) in zip(pts[:-1], pts[1:]):
                if t0 <= t <= t1:
                    return y0 if t1 == t0 else y0 + (y1 - y0) * ((t - t0) / (t1 - t0))
        return 0.0

    def corners(self, tstop: float) -> list[float]:
        """Times in (0, tstop) where the waveform's slope jumps."""
        a = self.args
        if self.kind == "sin":
            out = [a[3]] if len(a) > 3 else []
        elif self.kind == "pwl":
            out = a[0::2]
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
    temp: float = TEMP_K       # of the circuit, and what the .model cards were measured at, in kelvin
    tnom: float = TEMP_K
    tran: dict[str, Any] = field(default_factory=dict)      # start, max and uic of the .tran line
    optimize: tuple[list[Any], list[Any]] | None = None     # parts and targets, see optimize.py


def _parse_source_spec(rest: str, params: dict[str, float]) -> tuple[float, float, float, WaveformSpec | None]:
    dc_val, ac_mag, ac_ph, wave = 0.0, 0.0, 0.0, None
    m_wave = re.search(r"\b(sin|pulse|pwl)\s*\(([^)]*)\)", rest, flags=re.I)
    if m_wave:
        wkind = m_wave.group(1).lower()
        wargs = [parse_val(x, params) for x in re.split(r"[\s,]+", m_wave.group(2).strip()) if x]
        wave = WaveformSpec(wkind, wargs)
        rest = (rest[:m_wave.start()] + " " + rest[m_wave.end():]).strip()

    toks = [t for t in re.split(r"[\s,]+", rest.strip()) if t]
    i, dc_explicit = 0, False
    while i < len(toks):
        tl = toks[i].lower()
        if tl == "dc" and i + 1 < len(toks):
            dc_val = parse_val(toks[i + 1], params); dc_explicit = True; i += 2
        elif tl.startswith("dc="):
            dc_val = parse_val(toks[i].split("=", 1)[1], params); dc_explicit = True; i += 1
        elif tl == "ac" and i + 1 < len(toks):
            ac_mag = parse_val(toks[i + 1], params); i += 2
            if i < len(toks):
                try:
                    ac_ph = parse_val(toks[i], params); i += 1
                except ValueError:
                    pass
        elif not dc_explicit:
            try:
                dc_val = parse_val(toks[i], params); dc_explicit = True
            except ValueError:
                pass
            i += 1
        else:
            i += 1
    if not dc_explicit and wave is not None:
        dc_val = wave.eval_at(0.0)
    return dc_val, ac_mag, ac_ph, wave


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
        if eq and lead == "R" and k in ("noisy", "ac") or not eq and k in FLAGS and lead in "DQJMS":
            continue             # nothing here depends on these but where Newton starts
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


def _split(line: str) -> list[str]:
    return re.sub(r"\s*=\s*", "=", line).split()


def _parse_elem_line(line: str, params: dict[str, float], models: dict[str, Any] | None = None) -> Element:
    models = models or {}
    lead = line[0].upper()
    toks = _split(line)
    name = toks[0].lower()
    nodes = lambda n: [_norm_node(t) for t in toks[1:1 + n]]
    if len(toks) < {"R": 4, "C": 4, "L": 4, "K": 4, "V": 3, "I": 3, "D": 3, "J": 4, "M": 5, "Q": 4, "E": 6, "G": 6, "F": 5, "H": 5, "B": 4, "S": 6, "W": 5}.get(lead, 0):
        raise ValueError(f"Cannot parse an incomplete element line: {line}")
    if lead in ("R", "C", "L"):
        return Element(lead, name, nodes(2), val=parse_val(toks[3], params), extra=_tail(lead, toks[4:], params, line))
    if lead == "K":
        # Kname L1 L2 coupling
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
    if lead in ("E", "G"):
        return Element(lead, name, nodes(4), val=parse_val(toks[5], params))
    if lead in ("F", "H"):
        # Fname n+ n- Vsense gain
        return Element(lead, name, nodes(2), ref=toks[3].lower(), val=parse_val(toks[4], params))
    if lead == "B":
        m = re.match(r"([vi])\s*=\s*(.+)$", line.split(None, 3)[3].strip(), flags=re.I)
        if not m:
            raise ValueError(f"A B source needs v=<expression> or i=<expression>: {line}")
        text = m.group(2).strip()
        if text[0] in "{'" and text[-1] in "}'":
            text = text[1:-1]
        e = expr.parse(text, params)
        return Element("B", name, nodes(2), ref=m.group(1).lower(), expr=e)
    if lead in ("S", "W"):
        n = 4 if lead == "S" else 2
        at = n + 1 if lead == "S" else n + 2
        state = toks[at + 1].lower() if len(toks) > at + 1 else "off"
        if state not in FLAGS or len(toks) > at + 2:
            raise ValueError(f"Unsupported: a switch takes a model and ON or OFF: {line}")
        return Element("S", name, nodes(n), model=toks[at].lower(), ref=toks[3].lower() if lead == "W" else "", extra={"on": float(state == "on")})
    raise ValueError(f"Unsupported SPICE element line: {line}")


def _expand_subckts(
    lines: list[str],
    subckts: dict[str, tuple[list[str], list[str]]],
    prefix: str = "",
    node_map: dict[str, str] | None = None,
    models: dict[str, Any] | None = None,
    everywhere: frozenset[str] = frozenset(),
) -> list[str]:
    out: list[str] = []
    nmap = {n: n for n in everywhere} | (node_map or {})     # .global nodes have one name throughout
    map_n = lambda raw: "0" if _norm_node(raw) == "0" else nmap.get(_norm_node(raw), f"{prefix}{_norm_node(raw)}" if prefix else _norm_node(raw))
    map_el = lambda raw: f"{raw[0]}{prefix}{raw[1:].lower()}" if prefix else raw.lower()

    for line in lines:
        lead = line[0].upper()
        toks = _split(line)
        if lead == "X":
            inst = toks[0][1:].lower()
            pos = [t for t in toks[1:] if "=" not in t]
            sub_name = pos[-1].lower()
            actual_nodes = pos[:-1]
            if sub_name not in subckts:
                raise ValueError(f"Unknown .subckt {sub_name!r} in {line!r}")
            ports, body = subckts[sub_name]
            if len(actual_nodes) != len(ports):
                raise ValueError(f"Subckt {sub_name} expects {len(ports)} ports, got {len(actual_nodes)}")
            child_map = {p: map_n(a) for p, a in zip(ports, actual_nodes)}
            child_pref = f"{prefix}{inst}_"
            out.extend(_expand_subckts(body, subckts, prefix=child_pref, node_map=child_map, models=models, everywhere=everywhere))
        else:
            # Rewrite element name, node tokens, and inductor/vsource references
            ename = map_el(toks[0])
            if lead in ("R", "C", "L"):
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {' '.join(toks[3:])}")
            elif lead in ("V", "I"):
                rest = line.split(None, 3)[3] if len(toks) > 3 else "0"
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {rest}")
            elif lead == "D":
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {' '.join(toks[3:])}")
            elif lead in ("Q", "J", "M"):
                n = _model_at(toks, lead, models or {}) if lead in "QM" and len(toks) > 4 else 4
                out.append(" ".join([ename, *map(map_n, toks[1:n]), *toks[n:]]))
            elif lead == "S":
                out.append(" ".join([ename, *map(map_n, toks[1:5]), *toks[5:]]))
            elif lead == "W":
                out.append(" ".join([ename, *map(map_n, toks[1:3]), map_el(toks[3]), *toks[4:]]))
            elif lead == "B":
                own = lambda m: f"{m[1]}({','.join((map_n if m[1] in 'vV' else map_el)(n) for n in m.groups()[1:] if n)})"
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {re.sub(r'(?<![A-Za-z0-9_])' + expr.PROBE.pattern, lambda m: ' ' + own(m), line.split(None, 3)[3], flags=re.I)}")
            elif lead in ("E", "G"):
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_n(toks[3])} {map_n(toks[4])} {' '.join(toks[5:])}")
            elif lead in ("F", "H"):
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_el(toks[3])} {' '.join(toks[4:])}")
            elif lead == "K":
                out.append(f"{ename} {map_el(toks[1])} {map_el(toks[2])} {toks[3]}")
            else:
                raise ValueError(f"Unsupported SPICE element line: {line}")
    return out


def parse_deck(text: str) -> Deck:
    if re.search(r"(?im)^\s*\.digital\b", text):
        raise ValueError(".digital decks run in viewer/spice.mjs only: ospice.py has no Verilog kernel")
    raw_lines = text.splitlines()
    title = raw_lines[0].strip() if raw_lines else "untitled"
    valid_starts = ("*", ".", "R", "C", "L", "K", "V", "I", "D", "M", "J", "Q", "E", "G", "F", "H", "X")
    joined: list[str] = []
    for idx, raw in enumerate(raw_lines):
        s0 = raw.strip()
        if idx == 0 and not (s0[:1].upper() in valid_starts):
            continue
        line = re.split(r"[;$]", raw, maxsplit=1)[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("+") and joined:
            joined[-1] += " " + line[1:].strip()
        else:
            joined.append(line)

    params: dict[str, float] = {}
    models: dict[str, tuple[str, dict[str, float]]] = {}
    analyses: list[tuple[str, tuple[Any, ...]]] = []
    ic: dict[str, float] = {}
    nodeset: dict[str, float] = {}
    options: dict[str, str] = {}
    temps: dict[str, float] = {}
    tran: dict[str, Any] = {}
    everywhere: set[str] = set()

    def add_model(line: str) -> None:
        m = re.match(r"\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?", line, flags=re.I)
        if not m:
            raise ValueError(f"Cannot parse the model: {line}")
        name, mtype = m.group(1).lower(), m.group(2).lower()
        mpars = {k.lower(): parse_val(v, params) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s,)]+)", m.group(3))}
        if models.setdefault(name, (mtype, mpars)) != (mtype, mpars):
            raise ValueError(f"Unsupported: .model {name} is given twice, differently")

    subckts: dict[str, tuple[list[str], list[str]]] = {}
    top_elem_lines: list[str] = []
    optimize: tuple[list[Any], list[Any]] | None = None

    cur_sub: tuple[str, list[str], list[str]] | None = None
    for line in joined:
        if line.lower().startswith(".subckt"):
            toks = line.split()
            sname = toks[1].lower()
            ports = [_norm_node(p) for p in toks[2:] if "=" not in p]
            cur_sub = (sname, ports, [])
            continue
        if line.lower().startswith(".ends"):
            if cur_sub is not None:
                subckts[cur_sub[0]] = (cur_sub[1], cur_sub[2])
                cur_sub = None
            continue
        if cur_sub is not None:
            if line.lower().startswith(".model"):
                add_model(line)
            else:
                cur_sub[2].append(line)
            continue

        if line.startswith("."):
            toks = line.split()
            cmd = toks[0].lower()
            if cmd == ".end":
                break
            if cmd == ".param":
                for kv in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s]+)", line[6:]):
                    params[kv[0].lower()] = parse_val(kv[1], params)
            elif cmd in (".option", ".options"):
                options.update((k.lower(), v.lower()) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s]+)", line))
                temps.update({k: parse_val(options[k], params) for k in ("temp", "tnom") if k in options})
            elif cmd in (".ic", ".nodeset"):
                for nm, val_s in re.findall(r"v\s*\(\s*([^)]+)\s*\)\s*=\s*([^\s]+)", line, flags=re.I):
                    (ic if cmd == ".ic" else nodeset)[_norm_node(nm.strip())] = parse_val(val_s, params)
            elif cmd == ".temp":
                if len(toks) != 2:
                    raise ValueError(f"Unsupported .temp with several temperatures: {line}")
                temps["temp"] = parse_val(toks[1], params)
            elif cmd == ".global":
                everywhere.update(map(_norm_node, toks[1:]))
            elif cmd in (".lib", ".include", ".inc", ".if", ".func"):
                raise ValueError(f"Unsupported {cmd}: {line}")
            elif cmd == ".model":
                add_model(line)
            elif cmd in (".optimize", ".optimise"):
                from optimize import parse
                parts, targets = parse(line, params)
                optimize = ((optimize or ([], []))[0] + parts, (optimize or ([], []))[1] + targets)
            elif cmd == ".op":
                analyses.append(("op", ()))
            elif cmd == ".dc" and len(toks) >= 5:
                s1 = (toks[1].lower(), parse_val(toks[2], params), parse_val(toks[3], params), parse_val(toks[4], params))
                if len(toks) >= 9:
                    s2 = (toks[5].lower(), parse_val(toks[6], params), parse_val(toks[7], params), parse_val(toks[8], params))
                    analyses.append(("dc", (*s1, *s2)))
                else:
                    analyses.append(("dc", s1))
            elif cmd == ".ac" and len(toks) >= 5:
                analyses.append(("ac", (toks[1].lower(), int(round(parse_val(toks[2], params))), parse_val(toks[3], params), parse_val(toks[4], params))))
            elif cmd == ".tran" and len(toks) >= 3:
                rest = [t for t in toks[3:] if t.lower() != "uic"]
                tran = dict(zip(("start", "max"), (parse_val(t, params) for t in rest)), uic=len(rest) < len(toks) - 3)
                analyses.append(("tran", (parse_val(toks[1], params), parse_val(toks[2], params))))
            elif cmd == ".noise" and len(toks) >= 7:
                # .noise v(out) vin dec 30 10 100k
                m_out = re.match(r"v\s*\(\s*([^)]+)\s*\)", toks[1], flags=re.I)
                out_node = _norm_node(m_out.group(1)) if m_out else _norm_node(toks[1])
                analyses.append(("noise", (out_node, toks[2].lower(), toks[3].lower(), int(round(parse_val(toks[4], params))), parse_val(toks[5], params), parse_val(toks[6], params))))
            elif cmd == ".sens" and len(toks) >= 2:
                m_out = re.match(r"v\s*\(\s*([^)]+)\s*\)", toks[1], flags=re.I)
                out_node = _norm_node(m_out.group(1)) if m_out else _norm_node(toks[1])
                analyses.append(("sens", (out_node,)))
        else:
            top_elem_lines.append(line)

    expanded = _expand_subckts(top_elem_lines, subckts, models=models, everywhere=frozenset(everywhere))
    elements = [_parse_elem_line(l, params, models) for l in expanded]
    for name in dict.fromkeys(el.model for el in elements if el.model):
        if name in models:
            cards.check(name, *models[name])
        elif not name.endswith("_default"):
            raise ValueError(f"Unknown .model {name!r}")
    if not analyses:
        analyses.append(("op", ()))
    return Deck(title=title, elements=elements, models=models, analyses=analyses, params=params, ic=ic, options=options, optimize=optimize,
                nodeset=nodeset, tran=tran, **{k: v + cards.ZERO_C for k, v in temps.items()})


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
    if kind.startswith("dec"):
        n = max(1, math.floor(pts * math.log10(fstop / fstart) + 1e-9))
        return fstart * (fstop / fstart) ** (np.arange(n + 1) / n)
    if kind.startswith("oct"):
        n = max(1, math.floor(pts * math.log2(fstop / fstart) + 1e-9))
        return fstart * 2.0 ** (np.arange(n + 1) / pts)
    return np.linspace(fstart, fstop, max(2, pts))


def divided_differences(ts: list[float], ys: list[np.ndarray]) -> list[np.ndarray]:
    """Newton's coefficients of the polynomial through (ts, ys), constant term first."""
    d = list(ys)
    for o in range(1, len(d)):
        for i in range(len(d) - 1, o - 1, -1):
            d[i] = (d[i] - d[i - 1]) / (ts[i] - ts[i - o])
    return d


def newton_poly(ts: list[float], d: list[np.ndarray], t: float) -> np.ndarray:
    v = d[-1]
    for i in range(len(d) - 2, -1, -1):
        v = v * (t - ts[i]) + d[i]
    return v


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
    def __init__(self, deck: Deck, gmin: float = GMIN_DEFAULT):
        self.deck = deck = with_terminal_resistors(deck)
        self.gmin = gmin
        self.fns = device_fns()
        self.vt = cards.vt(deck.temp)
        self.cards: dict[tuple[str, str], Any] = {}     # what cards.py made of each element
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

    def _card(self, what: str, el: Element, make: Any) -> Any:
        key = (what, el.name)
        if key not in self.cards:
            self.cards[key] = make()
        return self.cards[key]

    def _model(self, el: Element, default: str) -> tuple[str, dict[str, float]]:
        return self.deck.models.get(el.model, (default, {}))

    def v_node(self, x: np.ndarray, n: str) -> float:
        return 0.0 if n == "0" else float(x[self.node_idx[n]])

    def _stamp_g(self, J: np.ndarray, n1: str, n2: str, g: float) -> None:
        i1, i2 = self.node_idx.get(n1, -1), self.node_idx.get(n2, -1)
        if i1 >= 0:
            J[i1, i1] += g
        if i2 >= 0:
            J[i2, i2] += g
        if i1 >= 0 and i2 >= 0:
            J[i1, i2] -= g
            J[i2, i1] -= g

    def _stamp_gm(self, J: np.ndarray, n1: str, n2: str, c1: str, c2: str, g: float) -> None:
        """Current g * (v(c1) - v(c2)) flowing from n1 to n2."""
        for n, sn in ((n1, 1.0), (n2, -1.0)):
            for c, sc in ((c1, 1.0), (c2, -1.0)):
                if n != "0" and c != "0":
                    J[self.node_idx[n], self.node_idx[c]] += sn * sc * g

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

    def _bulk_junctions(self, el: Element, pol: float, x: np.ndarray) -> list[tuple[str, str, float, tuple[float, ...]]]:
        """(tag, node, forward voltage, parameters) of the bulk-drain and bulk-source junctions."""
        nd, _, ns, nb = el.nodes
        return [(tag, n, pol * (self.v_node(x, nb) - self.v_node(x, n)), p) for tag, n, p in zip(("bd", "bs"), (nd, ns), self._mos_params(el).bulk)]

    def _bulk_charge(self, v: float, p: tuple[float, ...]) -> tuple[float, float]:
        """Charge and capacitance of a bulk junction: bottom and sidewall."""
        _, _, bottom, pb, mj, side, mjsw = p
        q = c = 0.0
        for cj, m in ((bottom, mj), (side, mjsw)):
            if cj > 0.0:
                q += self.fns["diode_q"](v, 0.0, 1.0, 0.0, cj, pb, m)
                c += self.fns["diode_c"](v, 0.0, 1.0, 0.0, cj, pb, m)
        return q, c

    def _meyer(self, el: Element, x: np.ndarray) -> list[tuple[str, str, float]]:
        """The gate capacitances that follow from TOX, as (tag, node, capacitance)."""
        m = self._mos_params(el)
        if m.ekv or not m.charge:
            return []
        nd, _, ns, nb = el.nodes
        vg, vd, vs, vb = self._mos_bias(el, x, m.pol)
        return list(zip(("mgs", "mgd", "mgb"), (ns, nd, nb), self.fns["mos_meyer"](vg - vs, vd - vs, vb - vs, *m.charge)))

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

    def _jfet_gate(self, el: Element) -> list[tuple[str, str, float, float, float, float]]:
        """The two gate junctions as (gate, other terminal, IS, kT/q, zero-bias capacitance, PB)."""
        nd, ng, ns = el.nodes
        Is, ut, cgs, cgd, pb = self._jfet(el).gate
        return [(ng, ns, Is, ut, cgs, pb), (ng, nd, Is, ut, cgd, pb)]

    def _bjt_charges(self, el: Element, x: np.ndarray) -> list[tuple[str, str, str, float, list[tuple[str, str, float]]]]:
        """Every charge of a BJT as (tag, from, to, charge, [(c1, c2, dq/dv(c1, c2))])."""
        p, fns, (nc, nb, ne, *more) = self._bjt(el), self.fns, el.nodes
        v, out = self._bjt_bias(el, x, p.pol), []
        if p.base_charge:
            q, c_be, c_bc = fns["bjt_base_charge"](*v, *p.base_charge)
            out.append(("be", nb, ne, p.pol * q, [(nb, ne, c_be), (nb, nc, c_bc)]))
        for tag, n1, n2, a in (("bc", nb, nc, p.collector_charge), ("bx", more[1] if len(more) > 1 else nb, nc, p.outer), ("cs", *self._substrate(el), p.substrate)):
            pol = -p.pol if tag == "cs" and p.lateral else p.pol
            if a:
                u = pol * (self.v_node(x, n1) - self.v_node(x, n2))
                if tag == "cs" and a[5] == 0.0:         # MJS = 0: a plain capacitor
                    out.append((tag, n1, n2, a[3] * pol * u, [(n1, n2, a[3])]))
                else:
                    out.append((tag, n1, n2, pol * fns["diode_q"](u, *a), [(n1, n2, fns["diode_c"](u, *a))]))
        return out

    def _substrate(self, el: Element) -> tuple[str, str]:
        """The nodes of a BJT's substrate junction: the substrate, and the collector or (in a lateral device) the base."""
        return el.nodes[3] if len(el.nodes) > 3 else "0", el.nodes[1 if self._bjt(el).lateral else 0]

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
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        f = np.zeros(self.dim, dtype=np.float64)
        J = np.zeros((self.dim, self.dim), dtype=np.float64)
        for idx, g in [*((i, self.gmin) for i in self.leaky), *((i, self.shunt) for i in range(self.n_nodes) if self.shunt)]:
            f[idx] += g * x[idx]
            J[idx, idx] += g

        if held:
            g_ic = 1e6
            for n_ic, v_ic in held.items():
                if n_ic in self.node_idx:
                    ii = self.node_idx[n_ic]
                    f[ii] += g_ic * (x[ii] - v_ic)
                    J[ii, ii] += g_ic

        state_now: dict[str, float] = {}
        fns = self.fns

        def add_i(n1: str, n2: str, cur: float) -> None:
            i1, i2 = self.node_idx.get(n1, -1), self.node_idx.get(n2, -1)
            if i1 >= 0:
                f[i1] += cur
            if i2 >= 0:
                f[i2] -= cur

        def stamp_lin_cap(key: str, n1: str, n2: str, cval: float) -> None:
            if cval <= 0.0:
                return
            dv = self.v_node(x, n1) - self.v_node(x, n2)
            q_now = cval * dv
            state_now[f"q:{key}"] = q_now
            if tran_ctx is not None:
                ag0 = tran_ctx["ag0"]
                ic_now = ag0 * q_now + tran_ctx["hist"][f"q:{key}"]
                state_now[f"i:{key}"] = ic_now
                add_i(n1, n2, ic_now)
                self._stamp_g(J, n1, n2, ag0 * cval)
            else:
                state_now[f"i:{key}"] = 0.0

        def stamp_charge(key: str, n1: str, n2: str, q_now: float, caps: list[tuple[str, str, float]]) -> None:
            """Nonlinear charge q_now from n1 to n2; caps lists (c1, c2, dq/dv(c1, c2))."""
            state_now[f"q:{key}"] = q_now
            state_now[f"i:{key}"] = 0.0
            state_now[f"s:{key}"], state_now[f"u:{key}"] = sum(abs(c) for *_, c in caps), abs(self.v_node(x, n1) - self.v_node(x, n2))
            if tran_ctx is not None:
                ag0 = tran_ctx["ag0"]
                i_now = ag0 * q_now + tran_ctx["hist"][f"q:{key}"]
                state_now[f"i:{key}"] = i_now
                add_i(n1, n2, i_now)
                for c1, c2, cap in caps:
                    self._stamp_gm(J, n1, n2, c1, c2, ag0 * cap)

        # Precompute total coupled inductor flux phi_L = L * i_L + sum M * i_L2
        ind_flux: dict[str, float] = {}
        for el in self.deck.elements:
            if el.kind == "L":
                ind_flux[el.name] = self._value(el) * float(x[self.branch_idx[el.name]])
        for k_el in self.couplings:
            l1 = self.elem_by_name[k_el.ref]
            l2 = self.elem_by_name[k_el.ref2]
            m_val = k_el.val * math.sqrt(max(0.0, self._value(l1) * self._value(l2)))
            i_b1 = float(x[self.branch_idx[l1.name]])
            i_b2 = float(x[self.branch_idx[l2.name]])
            ind_flux[l1.name] += m_val * i_b2
            ind_flux[l2.name] += m_val * i_b1

        for el in self.deck.elements:
            k = el.kind
            if k == "R":
                g = 1.0 / max(1e-15, self._value(el))
                add_i(el.nodes[0], el.nodes[1], g * (self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])))
                self._stamp_g(J, el.nodes[0], el.nodes[1], g)

            elif k == "I":
                ival = dc_overrides[el.name] if (dc_overrides and el.name in dc_overrides) else (el.wave.eval_at(t) if (t is not None and el.wave) else el.dc)
                add_i(el.nodes[0], el.nodes[1], ival)

            elif k == "V":
                bi = self.branch_idx[el.name]
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                vval = dc_overrides[el.name] if (dc_overrides and el.name in dc_overrides) else (el.wave.eval_at(t) if (t is not None and el.wave) else el.dc)
                ib = float(x[bi])
                if i1 >= 0:
                    f[i1] += ib; J[i1, bi] += 1.0; J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= ib; J[i2, bi] -= 1.0; J[bi, i2] -= 1.0
                f[bi] += (self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])) - vval

            elif k == "E":
                bi = self.branch_idx[el.name]
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                ic1, ic2 = self.node_idx.get(el.nodes[2], -1), self.node_idx.get(el.nodes[3], -1)
                ib = float(x[bi])
                if i1 >= 0:
                    f[i1] += ib; J[i1, bi] += 1.0; J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= ib; J[i2, bi] -= 1.0; J[bi, i2] -= 1.0
                if ic1 >= 0:
                    J[bi, ic1] -= el.val
                if ic2 >= 0:
                    J[bi, ic2] += el.val
                f[bi] += (self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])) - el.val * (self.v_node(x, el.nodes[2]) - self.v_node(x, el.nodes[3]))

            elif k == "G":
                gm = el.val
                add_i(el.nodes[0], el.nodes[1], gm * (self.v_node(x, el.nodes[2]) - self.v_node(x, el.nodes[3])))
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                ic1, ic2 = self.node_idx.get(el.nodes[2], -1), self.node_idx.get(el.nodes[3], -1)
                if i1 >= 0 and ic1 >= 0: J[i1, ic1] += gm
                if i1 >= 0 and ic2 >= 0: J[i1, ic2] -= gm
                if i2 >= 0 and ic1 >= 0: J[i2, ic1] -= gm
                if i2 >= 0 and ic2 >= 0: J[i2, ic2] += gm

            elif k == "F":
                bs = self.branch_idx[el.ref]
                gain = el.val
                add_i(el.nodes[0], el.nodes[1], gain * float(x[bs]))
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                if i1 >= 0: J[i1, bs] += gain
                if i2 >= 0: J[i2, bs] -= gain

            elif k == "H":
                bi = self.branch_idx[el.name]
                bs = self.branch_idx[el.ref]
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                ib = float(x[bi])
                if i1 >= 0:
                    f[i1] += ib; J[i1, bi] += 1.0; J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= ib; J[i2, bi] -= 1.0; J[bi, i2] -= 1.0
                J[bi, bs] -= el.val
                f[bi] += (self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])) - el.val * float(x[bs])

            elif k == "C":
                stamp_lin_cap(el.name, el.nodes[0], el.nodes[1], self._value(el))

            elif k == "L":
                bi = self.branch_idx[el.name]
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                il = float(x[bi])
                dv = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                flux_now = ind_flux[el.name]
                state_now[f"phi:{el.name}"] = flux_now
                state_now[f"v:{el.name}"] = dv
                if i1 >= 0:
                    f[i1] += il; J[i1, bi] += 1.0; J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= il; J[i2, bi] -= 1.0; J[bi, i2] -= 1.0
                if tran_ctx is not None:
                    ag0 = tran_ctx["ag0"]
                    f[bi] += dv - (ag0 * flux_now + tran_ctx["hist"][f"phi:{el.name}"])
                    J[bi, bi] -= ag0 * self._value(el)
                else:
                    f[bi] += dv

            elif k == "S":
                g = self._switch_g(el)
                add_i(el.nodes[0], el.nodes[1], g * (self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])))
                self._stamp_g(J, el.nodes[0], el.nodes[1], g)

            elif k == "B":
                val, slopes = self._expr(el, x, t)
                if el.ref == "i":
                    add_i(el.nodes[0], el.nodes[1], val)
                    rows = [(self.node_idx.get(el.nodes[0], -1), 1.0), (self.node_idx.get(el.nodes[1], -1), -1.0)]
                else:
                    bi = self.branch_idx[el.name]
                    add_i(el.nodes[0], el.nodes[1], float(x[bi]))
                    f[bi] += self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1]) - val
                    for n, sgn in ((el.nodes[0], 1.0), (el.nodes[1], -1.0)):
                        if n != "0":
                            J[self.node_idx[n], bi] += sgn
                            J[bi, self.node_idx[n]] += sgn
                    rows = [(bi, -1.0)]
                for row, sgn in rows:
                    for col, g in slopes.items():
                        if row >= 0:
                            J[row, col] += sgn * g

            elif k == "D":
                id_val, gd_val, q_val, c_val = self._diode_at(el, x)
                add_i(el.nodes[0], el.nodes[1], id_val)
                self._stamp_g(J, el.nodes[0], el.nodes[1], gd_val)
                if self._diode(el).charged:
                    stamp_charge(el.name, el.nodes[0], el.nodes[1], q_val, [(el.nodes[0], el.nodes[1], c_val)])

            elif k == "M":
                nd, ng, ns, nb = el.nodes
                pol, ekv, _, charge, cgs, cgd, cgb, _ = self._mos_params(el)
                ids, g = self._mos_channel(el, x)
                add_i(nd, ns, ids)
                for tag, n, v, p in self._bulk_junctions(el, pol, x):   # as in SPICE, with gmin across each
                    add_i(nb, n, pol * fns["diode_i_z"](v, *p[:2], *NO_BREAKDOWN, self.gmin))
                    self._stamp_g(J, nb, n, fns["diode_g_z"](v, *p[:2], *NO_BREAKDOWN, self.gmin))
                    if p[2] > 0.0 or p[5] > 0.0:
                        q, c = self._bulk_charge(v, p)
                        stamp_charge(f"{el.name}:{tag}", nb, n, pol * q, [(nb, n, c)])
                for n, gn in zip((ng, nd, ns, nb), g):
                    self._stamp_gm(J, nd, ns, n, "0", gn)
                if ekv and charge:
                    qc, at = fns["ekv_charge"](*self._mos_bias(el, x, pol), *charge), (ng, nd, ns, nb)
                    for i, n in enumerate(at):
                        stamp_charge(f"{el.name}:q{'gdsb'[i]}", n, "0", pol * qc[i], [(c, "0", qc[4 + 4 * i + j]) for j, c in enumerate(at)])
                for tag, n, c in self._meyer(el, x):
                    # Not a charge of the voltages: as in SPICE, each step adds the mean capacitance times the change in voltage.
                    key, v = f"{el.name}:{tag}", self.v_node(x, ng) - self.v_node(x, n)
                    before = tran_ctx["state"] if tran_ctx else {f"m:{key}": v, f"c:{key}": c, f"q:{key}": c * v}
                    mean = 0.5 * (c + before[f"c:{key}"])
                    stamp_charge(key, ng, n, before[f"q:{key}"] + mean * (v - before[f"m:{key}"]), [(ng, n, mean)])
                    state_now[f"m:{key}"], state_now[f"c:{key}"] = v, c
                stamp_lin_cap(f"{el.name}:gs", ng, ns, cgs)
                stamp_lin_cap(f"{el.name}:gd", ng, nd, cgd)
                stamp_lin_cap(f"{el.name}:gb", ng, nb, cgb)

            elif k == "J":
                nd, ng, ns = el.nodes
                pol, (vto, beta, lam), _ = self._jfet(el)
                vgs = pol * (self.v_node(x, ng) - self.v_node(x, ns))
                vds = pol * (self.v_node(x, nd) - self.v_node(x, ns))
                ids = pol * fns["jfet_ids"](vgs, vds, vto, beta, lam, 0.0)
                gm = fns["jfet_gm"](vgs, vds, vto, beta, lam, 0.0)
                gds = fns["jfet_gds"](vgs, vds, vto, beta, lam, 0.0)
                add_i(nd, ns, ids)
                id_i, ig_i, is_i = self.node_idx.get(nd, -1), self.node_idx.get(ng, -1), self.node_idx.get(ns, -1)
                if id_i >= 0:
                    J[id_i, id_i] += gds
                    if ig_i >= 0: J[id_i, ig_i] += gm
                    if is_i >= 0: J[id_i, is_i] -= (gm + gds)
                if is_i >= 0:
                    J[is_i, is_i] += (gm + gds)
                    if id_i >= 0: J[is_i, id_i] -= gds
                    if ig_i >= 0: J[is_i, ig_i] -= gm

                for tag, (n1, n2, Is, ut, cj0, pb) in zip(("gs", "gd"), self._jfet_gate(el)):
                    vj = pol * (self.v_node(x, n1) - self.v_node(x, n2))
                    add_i(n1, n2, pol * fns["diode_i_z"](vj, Is, ut, *NO_BREAKDOWN, self.gmin))
                    self._stamp_g(J, n1, n2, fns["diode_g_z"](vj, Is, ut, *NO_BREAKDOWN, self.gmin))
                    if cj0 > 0.0:
                        stamp_charge(f"{el.name}:{tag}", n1, n2, pol * fns["diode_q"](vj, Is, ut, 0.0, cj0, pb, 0.5),
                                     [(n1, n2, fns["diode_c"](vj, Is, ut, 0.0, cj0, pb, 0.5))])

            elif k == "Q":
                nc, nb, ne = el.nodes[:3]
                pol, currents, *_ = self._bjt(el)
                ic, ib, ic_be, ic_bc, ib_be, ib_bc = fns["bjt_currents"](*self._bjt_bias(el, x, pol), *currents, self.gmin)
                for n, cur, g_be, g_bc in ((nc, ic, ic_be, ic_bc), (nb, ib, ib_be, ib_bc)):
                    add_i(n, ne, pol * cur)
                    self._stamp_gm(J, n, ne, nb, ne, g_be)
                    self._stamp_gm(J, n, ne, nb, nc, g_bc)
                sub, body = self._substrate(el)
                add_i(sub, body, self.gmin * (self.v_node(x, sub) - self.v_node(x, body)))
                self._stamp_g(J, sub, body, self.gmin)
                for tag, n1, n2, q, caps in self._bjt_charges(el, x):
                    stamp_charge(f"{el.name}:{tag}", n1, n2, q, caps)

        # Stamp mutual inductance off-diagonal Jacobian terms in transient
        if tran_ctx is not None:
            ag0 = tran_ctx["ag0"]
            for k_el in self.couplings:
                l1 = self.elem_by_name[k_el.ref]
                l2 = self.elem_by_name[k_el.ref2]
                m_val = k_el.val * math.sqrt(max(0.0, self._value(l1) * self._value(l2)))
                b1, b2 = self.branch_idx[l1.name], self.branch_idx[l2.name]
                J[b1, b2] -= ag0 * m_val
                J[b2, b1] -= ag0 * m_val

        return f, J, state_now

    def _limit_step(self, x_old: np.ndarray, dx: np.ndarray) -> np.ndarray:
        x_try = x_old + dx
        scale = 1.0
        for el in self.deck.elements:
            if el.kind == "D":
                Is, nVt, bv, ibv, has_bv = self._diode(el).junction
                vcrit = nVt * math.log(nVt / (math.sqrt(2.0) * max(1e-30, Is)))
                vold = self.v_node(x_old, el.nodes[0]) - self.v_node(x_old, el.nodes[1])
                vnew = self.v_node(x_try, el.nodes[0]) - self.v_node(x_try, el.nodes[1])
                vlim = _pnjlim(vnew, vold, nVt, vcrit)
                if has_bv > 0.5 and (-vnew - bv) > 0:
                    vcrit_z = nVt * math.log(nVt / (math.sqrt(2.0) * max(1e-30, ibv)))
                    vz_lim = _pnjlim(-vnew - bv, -vold - bv, nVt, vcrit_z)
                    vlim = -(vz_lim + bv)
                if abs(vnew - vold) > 1e-12:
                    scale = min(scale, abs(vlim - vold) / abs(vnew - vold))
            elif el.kind in ("Q", "J"):
                nc, nb, ne = el.nodes[:3]       # or drain, gate, source: junctions sit in the same places
                if el.kind == "Q":
                    pol, (Is, vt_be, vt_bc, *_), *_ = self._bjt(el)
                else:
                    pol, _, (Is, vt_be, *_) = self._jfet(el)
                    vt_bc = vt_be
                for n_a, n_c, nvt in ((nb, ne, vt_be), (nb, nc, vt_bc)):
                    vcrit = nvt * math.log(nvt / (math.sqrt(2.0) * max(1e-30, Is)))
                    vold = pol * (self.v_node(x_old, n_a) - self.v_node(x_old, n_c))
                    vnew = pol * (self.v_node(x_try, n_a) - self.v_node(x_try, n_c))
                    vlim = _pnjlim(vnew, vold, nvt, vcrit)
                    if abs(vnew - vold) > 1e-12:
                        scale = min(scale, abs(vlim - vold) / abs(vnew - vold))
            elif el.kind == "M":
                pol, (jd, js) = self._mos_params(el).pol, self._mos_params(el).bulk
                nd, _, ns, nb = el.nodes
                for n, (Is, ut, *_) in ((nd, jd), (ns, js)):
                    if n != nb and Is > 0.0:
                        vold, vnew = (pol * (self.v_node(x, nb) - self.v_node(x, n)) for x in (x_old, x_try))
                        vlim = _pnjlim(vnew, vold, ut, ut * math.log(ut / (math.sqrt(2.0) * max(1e-30, Is))))
                        if abs(vnew - vold) > 1e-12:
                            scale = min(scale, abs(vlim - vold) / abs(vnew - vold))
        return x_old + max(1e-9, scale) * dx

    def solve_nr(
        self,
        x_init: np.ndarray | None = None,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
        apply_ic: bool = False,
        max_iter: int = 130,
    ) -> tuple[np.ndarray, dict[str, float], float, int]:
        """The circuit's solution. In .tran the switches stay as they are; otherwise they settle here."""
        held = self.deck.ic if apply_ic else None
        if x_init is None:
            self.closed = {el.name: el.extra["on"] > 0.0 for el in self.deck.elements if el.kind == "S"}
            if self.deck.nodeset and not held:       # start from the solution with those nodes held, then let go
                x_init = self._solve(None, t, dc_overrides, None, self.deck.nodeset, max_iter)[0]
        for _ in range(2 * len(self.closed) + 1):
            out = self._solve(x_init, t, dc_overrides, tran_ctx, held, max_iter)
            wants = {el.name: self._switch(el, out[0])[0] for el in self.deck.elements if el.kind == "S"}
            if tran_ctx is not None or wants == self.closed:
                return out
            self.closed, x_init = wants, out[0]
        raise Drift("the switches find no state to rest in")

    def _solve(self, x_init: np.ndarray | None, t: float | None, dc_overrides: dict[str, float] | None, tran_ctx: dict[str, Any] | None,
               held: dict[str, float] | None, max_iter: int) -> tuple[np.ndarray, dict[str, float], float, int]:
        args = dict(tran_ctx=tran_ctx, held=held)
        why = ""

        def newton(x: np.ndarray, iters: int, **src: Any) -> tuple[np.ndarray, dict[str, float], float, int, bool]:
            nonlocal why
            state, kcl_err, step = {}, 0.0, np.inf
            for it in range(1, iters + 1):
                try:
                    f, J, state = self.eval_residual_and_jacobian(x, **src, **args)
                    kcl_err = float(np.max(np.abs(f))) if self.dim else 0.0
                    if kcl_err < 1e-15 and self.linear:      # else a node that only GMIN holds could still be off
                        return x, state, kcl_err, it, True
                    dx = np.linalg.solve(J, -f)
                except (np.linalg.LinAlgError, ArithmeticError) as e:
                    why = str(e)
                    return x, state, np.inf, it, False
                step = float(np.max(np.abs(dx)))
                # A small residual alone is not enough: 1e-11 A into 100 kohm is still 1 uV.
                if (kcl_err < 1e-11 and step < 1e-10) or (kcl_err < 1e-9 and step < 1e-12):
                    return x, state, kcl_err, it, True
                x = self._limit_step(x, dx)
            # Rounding can hold a circuit with large currents above those limits: then the steps have to be of its size.
            return x, state, kcl_err, iters, kcl_err < DRIFT and step < 1e-9 * max(1.0, float(np.max(np.abs(x))))

        found = newton(np.zeros(self.dim) if x_init is None else x_init.copy(), max_iter, t=t, dc_overrides=dc_overrides)
        if not found[-1] and tran_ctx is None:
            x = np.zeros(self.dim, dtype=np.float64)
            for alpha in np.linspace(0.1, 1.0, 10):      # raise the sources from zero
                scaled = {el.name: alpha * (dc_overrides or {}).get(el.name, el.wave.eval_at(t) if t is not None and el.wave else el.dc)
                          for el in self.deck.elements if el.kind in ("V", "I")}
                found = newton(x, 80, t=t, dc_overrides=scaled)
                x = found[0]
            if not found[-1]:                            # lower a conductance from every node to ground
                x, g, by = np.zeros(self.dim, dtype=np.float64), 1.0, 10.0
                try:
                    while True:
                        self.shunt = g if g > 1e-13 else 0.0
                        found = newton(x, 80, t=t, dc_overrides=dc_overrides)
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
            raise Drift(f"KCL failed to converge: {why or f'max residual = {kcl_err:.3e} A (limit {DRIFT:.1e} A)'}")
        return x, state, kcl_err, it

    def pack_point(self, x: np.ndarray) -> dict[str, float]:
        out = {f"v({n})": float(x[self.node_idx[n]]) for n in self.nodes}
        for el in self.branch_elems:
            out[f"i({el.name})"] = float(x[self.branch_idx[el.name]])
        return out

    def _build_ac_reactive(self, x_op: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fns = self.fns
        C_ac = np.zeros((self.dim, self.dim), dtype=np.float64)
        b_ac = np.zeros(self.dim, dtype=np.complex128)
        for el in self.deck.elements:
            if el.kind == "C":
                self._stamp_g(C_ac, el.nodes[0], el.nodes[1], self._value(el))
            elif el.kind == "L":
                C_ac[self.branch_idx[el.name], self.branch_idx[el.name]] -= self._value(el)
            elif el.kind == "D":
                if self._diode(el).charged:
                    self._stamp_g(C_ac, el.nodes[0], el.nodes[1], self._diode_at(el, x_op)[3])
            elif el.kind == "M":
                nd, ng, ns, nb = el.nodes
                pol, ekv, _, charge, cgs, cgd, cgb, _ = self._mos_params(el)
                if ekv and charge:
                    qc, at = fns["ekv_charge"](*self._mos_bias(el, x_op, pol), *charge), (ng, nd, ns, nb)
                    for i, n in enumerate(at):
                        for j, c in enumerate(at):
                            self._stamp_gm(C_ac, n, "0", c, "0", qc[4 + 4 * i + j])
                for n, c in ((ns, cgs), (nd, cgd), (nb, cgb), *((n, c) for _, n, c in self._meyer(el, x_op))):
                    self._stamp_g(C_ac, ng, n, c)
                for _, n, v, p in self._bulk_junctions(el, pol, x_op):
                    self._stamp_g(C_ac, nb, n, self._bulk_charge(v, p)[1])
            elif el.kind == "J":
                pol = self._jfet(el).pol
                for n1, n2, Is, ut, cj0, pb in self._jfet_gate(el):
                    if cj0 > 0:
                        vj = pol * (self.v_node(x_op, n1) - self.v_node(x_op, n2))
                        self._stamp_g(C_ac, n1, n2, fns["diode_c"](vj, Is, ut, 0.0, cj0, pb, 0.5))
            elif el.kind == "Q":
                for _, n1, n2, _, caps in self._bjt_charges(el, x_op):
                    for c1, c2, c in caps:
                        self._stamp_gm(C_ac, n1, n2, c1, c2, c)
            elif el.kind == "V" and el.ac_mag != 0.0:
                b_ac[self.branch_idx[el.name]] += el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
            elif el.kind == "I" and el.ac_mag != 0.0:
                ph = el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                if i1 >= 0: b_ac[i1] -= ph
                if i2 >= 0: b_ac[i2] += ph
        for k_el in self.couplings:
            l1, l2 = self.elem_by_name[k_el.ref], self.elem_by_name[k_el.ref2]
            m_val = k_el.val * math.sqrt(max(0.0, self._value(l1) * self._value(l2)))
            b1, b2 = self.branch_idx[l1.name], self.branch_idx[l2.name]
            C_ac[b1, b2] -= m_val
            C_ac[b2, b1] -= m_val
        return C_ac, b_ac

    def run_ac(self, sweep_kind: str, pts: int, fstart: float, fstop: float) -> dict[str, Any]:
        x_op, _, kcl_op, _ = self.solve_nr()
        _, J_dc, _ = self.eval_residual_and_jacobian(x_op)
        freqs = freq_grid(sweep_kind, pts, fstart, fstop)

        C_ac, b_ac = self._build_ac_reactive(x_op)
        traces: dict[str, np.ndarray] = {f"v({n})": np.zeros(len(freqs), dtype=np.complex128) for n in self.nodes}
        for k, f_hz in enumerate(freqs):
            sol = np.linalg.solve(J_dc.astype(np.complex128) + 1j * (2.0 * math.pi * float(f_hz)) * C_ac, b_ac)
            for n in self.nodes:
                traces[f"v({n})"][k] = sol[self.node_idx[n]]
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

        # Each source as (from, to, white, a, b): current noise white + a / f^b, in A^2/Hz, at the operating point
        fns = self.fns
        noise_sources: list[tuple[int, int, float, float, float]] = []
        at = lambda n: self.node_idx.get(n, -1)
        for el in self.deck.elements:
            if el.kind == "R":
                si = 4.0 * BOLTZMANN_K * self._temp(el) / max(1e-15, self._value(el))
                noise_sources.append((at(el.nodes[0]), at(el.nodes[1]), si, 0.0, 1.0))
            elif el.kind == "D":
                vd = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                id_dc = abs(self._diode_at(el, x_op)[0] - self.gmin * vd)
                noise_sources.append((at(el.nodes[0]), at(el.nodes[1]), 2.0 * Q_ELEM * id_dc, *self._flicker(el, id_dc)))
            elif el.kind == "M":
                nd, _, ns, _ = el.nodes
                noise_sources.append((at(nd), at(ns), *self._mos_noise(el, x_op)))
            elif el.kind == "J":
                nd, ng, ns = el.nodes
                pol, (vto, beta, lam), _ = self._jfet(el)
                a = (pol * (self.v_node(x_op, ng) - self.v_node(x_op, ns)), pol * (self.v_node(x_op, nd) - self.v_node(x_op, ns)), vto, beta, lam, 0.0)
                noise_sources.append((at(nd), at(ns), (8.0 / 3.0) * BOLTZMANN_K * self._temp(el) * abs(fns["jfet_gm"](*a)), *self._flicker(el, fns["jfet_ids"](*a))))
            elif el.kind == "Q":
                nc, nb, ne = el.nodes[:3]
                pol, currents, *_ = self._bjt(el)
                ic_dc, ib_dc = map(abs, fns["bjt_currents"](*self._bjt_bias(el, x_op, pol), *currents, 0.0)[:2])
                noise_sources.append((at(nc), at(ne), 2.0 * Q_ELEM * ic_dc, 0.0, 1.0))
                noise_sources.append((at(nb), at(ne), 2.0 * Q_ELEM * ib_dc, *self._flicker(el, ib_dc)))

        onoise = np.zeros(len(freqs), dtype=np.float64)
        inoise = np.zeros(len(freqs), dtype=np.float64)
        b_vin = np.zeros(self.dim, dtype=np.complex128)
        if vin_name in self.branch_idx:
            b_vin[self.branch_idx[vin_name]] = 1.0

        for k, f_hz in enumerate(freqs):
            Y = J_dc.astype(np.complex128) + 1j * (2.0 * math.pi * float(f_hz)) * C_ac
            adj = np.linalg.solve(Y.T, e_out)
            sv = 0.0
            for n1, n2, white, a, b in noise_sources:
                z_tr = (adj[n1] if n1 >= 0 else 0.0) - (adj[n2] if n2 >= 0 else 0.0)
                sv += float(abs(z_tr) ** 2) * (white + a / float(f_hz) ** b)
            onoise[k] = math.sqrt(max(0.0, sv))
            if vin_name in self.branch_idx:
                gain = abs(np.linalg.solve(Y, b_vin)[out_i])
                inoise[k] = onoise[k] / max(1e-30, float(gain))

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
                id_only = fns["diode_i_z"](vd, Is, nVt, *NO_BREAKDOWN, 0.0)
                df_dIs = id_only / max(1e-30, Is)
                ikf, isr, vtr, _, _, vj, mj = self._diode(el).rest
                if ikf > 0.0:
                    slope = lambda knee: fns["diode_all"](vd, Is, nVt, *NO_BREAKDOWN, 0.0, knee, isr, vtr, 0.0, 0.0, vj, mj)[1]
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
        src1, start1, stop1, step1 = args[0], float(args[1]), float(args[2]), float(args[3])
        n1 = int(math.floor(abs(stop1 - start1) / abs(step1) + 1e-9)) + 1
        s1 = abs(step1) if stop1 >= start1 else -abs(step1)
        sweep1 = np.array([start1 + i * s1 for i in range(n1)], dtype=np.float64)

        if len(args) >= 8:
            src2, start2, stop2, step2 = args[4], float(args[5]), float(args[6]), float(args[7])
            n2 = int(math.floor(abs(stop2 - start2) / abs(step2) + 1e-9)) + 1
            s2 = abs(step2) if stop2 >= start2 else -abs(step2)
            sweep2 = np.array([start2 + j * s2 for j in range(n2)], dtype=np.float64)
            curves = []
            worst = 0.0
            for v2 in sweep2:
                tr: dict[str, list[float]] = {f"v({n})": [] for n in self.nodes}
                for el in self.branch_elems:
                    tr[f"i({el.name})"] = []
                x_prev = None
                for v1 in sweep1:
                    x_prev, _, kcl, _ = self.solve_nr(x_init=x_prev, dc_overrides={src1: float(v1), src2: float(v2)})
                    worst = max(worst, kcl)
                    for n in self.nodes:
                        tr[f"v({n})"].append(float(x_prev[self.node_idx[n]]))
                    for el in self.branch_elems:
                        tr[f"i({el.name})"].append(float(x_prev[self.branch_idx[el.name]]))
                curves.append(dict(v2=float(v2), traces={k: np.asarray(val) for k, val in tr.items()}))
            return dict(kind="dc2", src=src1, src2=src2, sweep=sweep1, sweep2=sweep2,
                        curves=curves, traces=curves[-1]["traces"], worst_kcl=worst)

        traces = {f"v({n})": [] for n in self.nodes}
        for el in self.branch_elems:
            traces[f"i({el.name})"] = []
        x_prev, worst = None, 0.0
        for val in sweep1:
            x_prev, _, kcl, _ = self.solve_nr(x_init=x_prev, dc_overrides={src1: float(val)})
            worst = max(worst, kcl)
            for n in self.nodes:
                traces[f"v({n})"].append(float(x_prev[self.node_idx[n]]))
            for el in self.branch_elems:
                traces[f"i({el.name})"].append(float(x_prev[self.branch_idx[el.name]]))
        return dict(kind="dc", sweep=sweep1, src=src1,
                    traces={k: np.asarray(v) for k, v in traces.items()}, worst_kcl=worst)

    def _start_uic(self) -> tuple[np.ndarray, dict[str, float], float, int]:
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
            if el.kind == "C" and "ic" in el.extra:
                state[f"q:{el.name}"] = self._value(el) * el.extra["ic"]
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
        h_max = min([h_max, *(1.0 / (32.0 * el.wave.args[2]) for el in self.deck.elements if el.wave and el.wave.kind == "sin" and len(el.wave.args) > 2 and el.wave.args[2] > 0.0)])

        x, state, worst, _ = self._start_uic() if self.deck.tran.get("uic") else self.solve_nr(t=0.0, apply_ic=bool(self.deck.ic))
        switches = [el for el in self.deck.elements if el.kind == "S"]
        out = np.zeros((n + 1, self.dim))
        out[0] = x
        q_keys = [k for k in state if k.startswith(("q:", "phi:"))]
        charges = lambda st: np.array([st[k] for k in q_keys])
        rates = lambda st: np.array([st["v:" + k[4:] if k.startswith("phi:") else "i:" + k[2:]] for k in q_keys])     # dq/dt, dphi/dt
        q_max = np.maximum(Q_FLOOR, np.abs(charges(state)))
        # A junction that has stopped conducting holds a tiny part of its largest charge, and that part sets its
        # voltage. So a charge that is not a plain capacitor's counts by what it is now, or what its voltage makes of its capacitance.
        curved = [(i, "s:" + k[2:], "u:" + k[2:]) for i, k in enumerate(q_keys) if "s:" + k[2:] in state]
        at = np.array([i for i, *_ in curved], dtype=int)
        u_max = np.array([state[u] for *_, u in curved])

        def scale(q: np.ndarray, st: dict[str, float]) -> np.ndarray:
            """What each charge's error is measured against."""
            size = np.maximum(q_max, np.abs(q))
            if curved:
                now = np.array([st[c] for _, c, _ in curved]) * np.maximum(u_max, [st[u] for *_, u in curved])
                size[at] = np.maximum(Q_FLOOR, np.minimum(size[at], np.maximum(np.abs(q[at]), now)))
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
            qs, xs = [(t, charges(state))], []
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
                    hist = -ag0 * qs[-1][1] - rates(state)
                ctx = dict(ag0=ag0, state=state, hist=dict(zip(q_keys, hist.tolist())))
                try:
                    x_new, st_new, kcl, _ = self.solve_nr(x_init=x, t=t_new, tran_ctx=ctx)
                except Drift:
                    if fixed or h_now <= 1.001 * h_min:
                        raise
                    rejected, h = rejected + 1, h_now / 8.0
                    continue
                q_new = charges(st_new)

                # Largest error over its tolerance: charges by truncation, outputs by interpolation.
                err_q = err_x = 0.0
                if not fixed and len(qs) >= 2 and q_keys:
                    ts = [p[0] for p in qs] + [t_new]
                    if len(qs) == 2:
                        c = (ts[1] - ts[0]) ** 2
                    elif gear:
                        c = (h_now * (h_now + h_prev)) ** 2 / (2.0 * h_now + h_prev)
                    else:
                        c = h_now ** 3 / 2.0
                    d = divided_differences(ts, [p[1] for p in qs] + [q_new])[-1]
                    err_q = float(np.max(c * np.abs(d) / (TRAN_RELTOL * scale(q_new, st_new))))
                if not fixed and len(xs) == 3:
                    ts = [p[0] for p in xs] + [t_new]
                    c = h_now * h_now / 4.0 * (t_new - ts[1])
                    d = divided_differences(ts, [p[1] for p in xs] + [x_new])[-1]
                    err_x = float(np.max(c * np.abs(d) / (INTERP_RELTOL * np.maximum(x_max, np.abs(x_new)))))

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
                ts = [p[0] for p in xs]
                d = divided_differences(ts, [p[1] for p in xs])
                while nxt <= n and nxt * dt <= t_new + tiny:
                    out[nxt] = x_new if abs(nxt * dt - t_new) <= tiny else newton_poly(ts, d, nxt * dt)
                    nxt += 1
                qs = [*qs[-2:], (t_new, q_new)]
                if curved:
                    u_max = np.maximum(u_max, [st_new[u] for *_, u in curved])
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


def simulate(deck_or_text: Deck | str, gmin: float = GMIN_DEFAULT) -> dict[str, Any]:
    deck = parse_deck(deck_or_text) if isinstance(deck_or_text, str) else deck_or_text
    results: dict[str, Any] = {}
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
