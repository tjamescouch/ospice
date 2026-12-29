"""SPICE circuit engine driven by Selection Calculus (sel/devices.sel & sel/ensemble.sel).

    import ospice
    res = ospice.simulate(deck_text)      # .op, .dc (1D & 2D), .ac, .tran, .noise, .sens
    for step, prog, q, kcl in ospice.evolve(ospice.RECTIFIER_MC, chunks=30): ...

Supports R, C, L, K (mutual inductance / transformers), V, I (DC/AC/SIN/PULSE/PWL),
E (VCVS), G (VCCS), F (CCCS), H (CCVS), D (Shockley + Zener BV/IBV + CJO/TT),
M (NMOS/PMOS Level-1 + CGS/CGD/CBD), J (NJF/PJF JFET), Q (NPN/PNP Ebers-Moll + CJE/CJC/TF/TR),
.subckt / .ends + X hierarchical subcircuits, .param, .ic, and adjoint .sens / .noise.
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

HERE = pathlib.Path(__file__).resolve().parent.parent
DRIFT = 1e-5        # worst allowed nodal KCL imbalance (amperes)
BOLTZMANN_K = 1.380649e-23
Q_ELEM = 1.602176634e-19
TEMP_K = 300.15      # SPICE's default 27 C, for junctions and noise alike
VT_NOM = BOLTZMANN_K * TEMP_K / Q_ELEM
NO_BREAKDOWN = (100.0, 0.0, 0.0)  # bv, ibv, hasBv for diode_i_z
# Functions of the same arguments that are always wanted together, compiled as one so they share work.
BUNDLES = {
    "bjt_currents": ["bjt_ic", "bjt_ib", "bjt_ic_be", "bjt_ic_bc", "bjt_ib_be", "bjt_ib_bc"],
    "bjt_base_charge": ["bjt_qbe", "bjt_cbe_be", "bjt_cbe_bc"],
    "ekv_channel": ["ekv_ids", "ekv_gg", "ekv_gd", "ekv_gs", "ekv_gb"],
    "ekv_charge": [f"ekv_q{a}" for a in "gdsb"] + [f"ekv_c{a}{b}" for a in "gdsb" for b in "gdsb"],  # C_ab = dQ_a / dV_b
}
# .tran step control: truncation error of each charge or flux, and interpolation error of each
# output, both relative to the largest value that quantity has reached.
TRAN_RELTOL, INTERP_RELTOL, Q_FLOOR = 2e-5, 1e-3, 1e-18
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
        jitted = jax.jit(lambda *a: jnp.asarray(prog.ev.value(f.call(prog.ev, a))))

        def call(*a: float) -> float:
            with jax.enable_x64(True):
                return float(jitted(*map(float, a)))
        return call

    def bundled(members: list[str]):
        fs = [prog[n] for n in members]
        jitted = jax.jit(lambda *a: jnp.stack([jnp.asarray(prog.ev.value(f.call(prog.ev, a))) for f in fs]))

        def call(*a: float) -> list[float]:
            with jax.enable_x64(True):
                return np.asarray(jitted(*map(float, a))).tolist()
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


def _parse_elem_line(line: str, params: dict[str, float]) -> Element:
    lead = line[0].upper()
    toks = line.split()
    name = toks[0].lower()
    if lead in ("R", "C", "L"):
        return Element(lead, name, [_norm_node(toks[1]), _norm_node(toks[2])], val=parse_val(toks[3], params))
    if lead == "K":
        # Kname L1 L2 coupling
        return Element("K", name, [], ref=toks[1].lower(), ref2=toks[2].lower(), val=parse_val(toks[3], params))
    if lead in ("V", "I"):
        rest = line.split(None, 3)[3] if len(toks) > 3 else "0"
        dc_v, ac_m, ac_p, wave = _parse_source_spec(rest, params)
        return Element(lead, name, [_norm_node(toks[1]), _norm_node(toks[2])], val=dc_v, dc=dc_v, ac_mag=ac_m, ac_phase_deg=ac_p, wave=wave)
    if lead == "D":
        return Element("D", name, [_norm_node(toks[1]), _norm_node(toks[2])], model=toks[3].lower() if len(toks) > 3 else "d_default")
    if lead == "J":
        pos = [t for t in toks[1:] if "=" not in t]
        return Element("J", name, [_norm_node(pos[0]), _norm_node(pos[1]), _norm_node(pos[2])], model=pos[3].lower() if len(pos) > 3 else "njf_default")
    if lead == "M":
        kv = dict((k.lower(), parse_val(v, params)) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s]+)", line))
        pos = [t for t in toks[1:] if "=" not in t]
        if len(pos) >= 5:
            nd, ng, ns, nb, mname = _norm_node(pos[0]), _norm_node(pos[1]), _norm_node(pos[2]), _norm_node(pos[3]), pos[4].lower()
        else:
            nd, ng, ns, mname = _norm_node(pos[0]), _norm_node(pos[1]), _norm_node(pos[2]), pos[3].lower()
            nb = ns
        return Element("M", name, [nd, ng, ns, nb], model=mname, extra=kv)
    if lead == "Q":
        pos = [t for t in toks[1:] if "=" not in t]
        return Element("Q", name, [_norm_node(pos[0]), _norm_node(pos[1]), _norm_node(pos[2])], model=pos[3].lower() if len(pos) > 3 else "npn_default")
    if lead in ("E", "G"):
        return Element(lead, name, [_norm_node(toks[1]), _norm_node(toks[2]), _norm_node(toks[3]), _norm_node(toks[4])], val=parse_val(toks[5], params))
    if lead in ("F", "H"):
        # Fname n+ n- Vsense gain
        return Element(lead, name, [_norm_node(toks[1]), _norm_node(toks[2])], ref=toks[3].lower(), val=parse_val(toks[4], params))
    raise ValueError(f"Unsupported SPICE element line: {line}")


def _expand_subckts(
    lines: list[str],
    subckts: dict[str, tuple[list[str], list[str]]],
    prefix: str = "",
    node_map: dict[str, str] | None = None,
) -> list[str]:
    out: list[str] = []
    nmap = node_map or {}
    map_n = lambda raw: "0" if _norm_node(raw) == "0" else nmap.get(_norm_node(raw), f"{prefix}{_norm_node(raw)}" if prefix else _norm_node(raw))
    map_el = lambda raw: f"{raw[0]}{prefix}{raw[1:].lower()}" if prefix else raw.lower()

    for line in lines:
        lead = line[0].upper()
        toks = line.split()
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
            out.extend(_expand_subckts(body, subckts, prefix=child_pref, node_map=child_map))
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
            elif lead in ("Q", "J"):
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_n(toks[3])} {' '.join(toks[4:])}")
            elif lead == "M":
                pos = [t for t in toks[1:] if "=" not in t]
                kvs = [t for t in toks[1:] if "=" in t]
                if len(pos) >= 5:
                    out.append(f"{ename} {map_n(pos[0])} {map_n(pos[1])} {map_n(pos[2])} {map_n(pos[3])} {pos[4]} {' '.join(kvs)}")
                else:
                    out.append(f"{ename} {map_n(pos[0])} {map_n(pos[1])} {map_n(pos[2])} {pos[3]} {' '.join(kvs)}")
            elif lead in ("E", "G"):
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_n(toks[3])} {map_n(toks[4])} {' '.join(toks[5:])}")
            elif lead in ("F", "H"):
                out.append(f"{ename} {map_n(toks[1])} {map_n(toks[2])} {map_el(toks[3])} {' '.join(toks[4:])}")
            elif lead == "K":
                out.append(f"{ename} {map_el(toks[1])} {map_el(toks[2])} {toks[3]}")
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
    options: dict[str, str] = {}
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
                m = re.match(r"\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?", line, flags=re.I)
                if m:
                    mpars = {k.lower(): parse_val(v, params) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s,)]+)", m.group(3))}
                    models[m.group(1).lower()] = (m.group(2).lower(), mpars)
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
            elif cmd == ".ic":
                for nm, val_s in re.findall(r"v\s*\(\s*([^)]+)\s*\)\s*=\s*([^\s]+)", line, flags=re.I):
                    ic[_norm_node(nm.strip())] = parse_val(val_s, params)
            elif cmd == ".model":
                m = re.match(r"\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?", line, flags=re.I)
                if m:
                    mpars = {k.lower(): parse_val(v, params) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s,)]+)", m.group(3))}
                    models[m.group(1).lower()] = (m.group(2).lower(), mpars)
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

    expanded = _expand_subckts(top_elem_lines, subckts)
    elements = [_parse_elem_line(l, params) for l in expanded]
    if not analyses:
        analyses.append(("op", ()))
    return Deck(title=title, elements=elements, models=models, analyses=analyses, params=params, ic=ic, options=options, optimize=optimize)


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


EKV_LEVEL = 44.0             # .model LEVEL that selects the EKV-style MOSFET; anything else is Level 1
EPS_OX = 3.9 * 8.854214871e-12  # SPICE's value, 3e-6 above the physical one


class MosParams(NamedTuple):
    pol: float
    ekv: bool
    channel: tuple[float, ...]  # model arguments of mos_ids or ekv_ids
    charge: tuple[float, ...]   # model arguments of ekv_q*, empty without an oxide capacitance
    cgs: float
    cgd: float
    cbd: tuple[float, float, float]


class BjtParams(NamedTuple):
    pol: float
    currents: tuple[float, ...]     # model arguments of bjt_ic and bjt_ib
    base_charge: tuple[float, ...]  # model arguments of bjt_qbe, empty without TF or CJE
    collector_charge: tuple[float, ...]  # arguments of diode_q after the voltage, empty without TR or CJC


def with_terminal_resistors(deck: Deck) -> Deck:
    """RC, RB and RE of each BJT as resistors to internal nodes, which are named name#terminal."""
    out: list[Element] = []
    for el in deck.elements:
        mp = deck.models.get(el.model, ("", {}))[1] if el.kind == "Q" else {}
        nodes = list(el.nodes)
        for i, (param, terminal) in enumerate((("rc", "collector"), ("rb", "base"), ("re", "emitter"))):
            if mp.get(param, 0.0) > 0.0:
                nodes[i] = f"{el.name}#{terminal}"
                out.append(Element("R", f"{el.name}#{param}", [el.nodes[i], nodes[i]], val=mp[param]))
        out.append(replace(el, nodes=nodes) if nodes != el.nodes else el)
    return replace(deck, elements=out)


class MNACircuit:
    def __init__(self, deck: Deck, gmin: float = GMIN_DEFAULT):
        self.deck = deck = with_terminal_resistors(deck)
        self.gmin = gmin
        self.fns = device_fns()
        node_set: list[str] = []
        for el in deck.elements:
            for n in el.nodes:
                if n != "0" and n not in node_set:
                    node_set.append(n)
        self.nodes = [n for n in node_set if "#" not in n]  # the deck's own nodes; internal ones follow
        self.node_idx = {n: i for i, n in enumerate(self.nodes + [n for n in node_set if "#" in n])}
        self.n_nodes = len(self.node_idx)

        self.branch_elems = [el for el in deck.elements if el.kind in ("V", "L", "E", "H")]
        self.branch_idx = {el.name: self.n_nodes + k for k, el in enumerate(self.branch_elems)}
        self.elem_by_name = {el.name: el for el in deck.elements}
        self.couplings = [el for el in deck.elements if el.kind == "K"]
        self.dim = self.n_nodes + len(self.branch_elems)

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

    def _diode_params(self, mname: str) -> tuple[float, ...]:
        _, mp = self.deck.models.get(mname, ("d", {}))
        Is = mp.get("is", 1e-14)
        n = mp.get("n", 1.0)
        tt = mp.get("tt", 0.0)
        cj0 = mp.get("cjo", mp.get("cj0", 0.0))
        phi0 = mp.get("vj", mp.get("pb", 1.0))
        mj = mp.get("m", mp.get("mj", 0.5))
        bv = mp.get("bv", 0.0)
        ibv = mp.get("ibv", 1e-3)
        has_bv = 1.0 if bv > 0.0 else 0.0
        return Is, n * VT_NOM, tt, cj0, phi0, mj, (bv if bv > 0.0 else 100.0), ibv, has_bv

    def _mos_size(self, el: Element) -> tuple[float, float, float]:
        """Width, length, and oxide capacitance per area (0 when the model gives none)."""
        _, mp = self.deck.models.get(el.model, ("nmos", {}))
        w = el.extra.get("w", mp.get("w", 10e-6))
        l = max(1e-12, el.extra.get("l", mp.get("l", 1e-6)))
        return w, l, mp.get("cox", EPS_OX / mp["tox"] if mp.get("tox", 0.0) > 0.0 else 0.0)

    def _mos_params(self, el: Element) -> MosParams:
        mtype, mp = self.deck.models.get(el.model, ("nmos", {}))
        pol = -1.0 if mtype == "pmos" else 1.0
        vt_raw = mp.get("vto", mp.get("vt0", 0.7 * pol))
        vt = abs(vt_raw) if (pol < 0 and vt_raw < 0) else pol * vt_raw
        w, l, cox = self._mos_size(el)
        kp = mp.get("kp", 1.2e-4) * (w / l)
        lam = mp.get("lambda", 0.0)
        cgs = mp.get("cgs", 0.0) + mp.get("cgso", 0.0) * w
        cgd = mp.get("cgd", 0.0) + mp.get("cgdo", 0.0) * w
        cbd = (mp.get("cbd", 0.0), mp.get("pb", 0.8), mp.get("mj", 0.5))
        if mp.get("level", 1.0) != EKV_LEVEL:
            return MosParams(pol, False, (vt, kp, lam, mp.get("gamma", 0.0), mp.get("phi", 0.6)), (), cgs, cgd, cbd)
        phi, gam, eta = mp.get("phi", 0.7), mp.get("gamma", 0.5), mp.get("eta", 0.0)
        cox *= w * l
        ivc = 1.0 / (mp["ucrit"] * l) if mp.get("ucrit", 0.0) > 0.0 else 0.0
        return MosParams(pol, True, (vt, phi, gam, kp, lam, eta, ivc, VT_NOM), (vt, phi, gam, eta, cox, VT_NOM) if cox > 0.0 else (), cgs, cgd, cbd)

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
        gm, gds, gmb = fns["mos_gm"](*a), fns["mos_gds"](*a), fns["mos_gmb"](*a)
        return m.pol * fns["mos_ids"](*a), (gm, gds, -(gm + gds + gmb), gmb)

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
            thermal = 4.0 * BOLTZMANN_K * TEMP_K * self.fns["ekv_gn"](*self._mos_bias(el, x, m.pol), vt, phi, gam, beta, eta, ut)
        elif nlev == 3.0:
            vg, vd, vs, vb = self._mos_bias(el, x, m.pol)
            vt, kp, _, gam, phi = m.channel
            thermal = (8.0 / 3.0) * BOLTZMANN_K * TEMP_K * self.fns["mos_gn"](vg - vs, vd - vs, vb - vs, vt, kp, gam, phi)
        else:
            thermal = (8.0 / 3.0) * BOLTZMANN_K * TEMP_K * abs(gm)
        w, l, cox = self._mos_size(el)
        cox = cox or EPS_OX / 1e-7   # SPICE assumes 100 nm of oxide if not told
        if nlev >= 2.0:
            return thermal, mp.get("kf", 0.0) * gm**2 / (cox * w * l), mp.get("af", 1.0)
        a, b = self._flicker(el, ids)
        return thermal, a / (cox * l * (w if nlev == 1.0 else l)), b

    def _jfet_params(self, mname: str) -> tuple[float, float, float, float]:
        mtype, mp = self.deck.models.get(mname, ("njf", {}))
        pol = -1.0 if mtype == "pjf" else 1.0
        vto = mp.get("vto", mp.get("vt0", -2.0))  # SPICE: negative means depletion for NJF and PJF alike
        beta = mp.get("beta", 1e-4)
        lam = mp.get("lambda", 0.0)
        return pol, vto, beta, lam

    def _jfet_gate(self, el: Element) -> list[tuple[str, str, float, float, float]]:
        """The two gate junctions as (gate, other terminal, IS, zero-bias capacitance, PB)."""
        nd, ng, ns = el.nodes
        _, mp = self.deck.models.get(el.model, ("njf", {}))
        Is, pb = mp.get("is", 1e-14), mp.get("pb", 1.0)
        return [(ng, ns, Is, mp.get("cgs", 0.0), pb), (ng, nd, Is, mp.get("cgd", 0.0), pb)]

    def _bjt_params(self, mname: str) -> BjtParams:
        mtype, mp = self.deck.models.get(mname, ("npn", {}))
        inverse = lambda *names: next((1.0 / mp[n] for n in names if mp.get(n, 0.0) > 0.0), 0.0)
        Is, nf, nr = mp.get("is", 1e-15), mp.get("nf", 1.0) * VT_NOM, mp.get("nr", 1.0) * VT_NOM
        iva, ivb, ikf, ikr = inverse("vaf", "va"), inverse("var", "vb"), inverse("ikf", "ik"), inverse("ikr")
        currents = (Is, nf, nr, mp.get("bf", 100.0), mp.get("br", 1.0), iva, ivb, ikf, ikr,
                    mp.get("ise", 0.0), mp.get("ne", 1.5) * VT_NOM, mp.get("isc", 0.0), mp.get("nc", 2.0) * VT_NOM)
        tf, cje, tr, cjc = (mp.get(k, 0.0) for k in ("tf", "cje", "tr", "cjc"))
        be = (Is, nf, nr, iva, ivb, ikf, ikr, tf, cje, mp.get("vje", 0.75), mp.get("mje", 0.33)) if tf > 0.0 or cje > 0.0 else ()
        bc = (Is, nr, tr, cjc, mp.get("vjc", 0.75), mp.get("mjc", 0.33)) if tr > 0.0 or cjc > 0.0 else ()
        return BjtParams(-1.0 if mtype == "pnp" else 1.0, currents, be, bc)

    def _bjt_bias(self, el: Element, x: np.ndarray, pol: float) -> tuple[float, float]:
        """pol * (Vbe, Vbc)."""
        vc, vb, ve = (self.v_node(x, n) for n in el.nodes)
        return pol * (vb - ve), pol * (vb - vc)

    def eval_residual_and_jacobian(
        self,
        x: np.ndarray,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
        apply_ic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        f = np.zeros(self.dim, dtype=np.float64)
        J = np.zeros((self.dim, self.dim), dtype=np.float64)
        for idx in range(self.n_nodes):
            f[idx] += self.gmin * x[idx]
            J[idx, idx] += self.gmin

        if apply_ic and self.deck.ic:
            g_ic = 1e6
            for n_ic, v_ic in self.deck.ic.items():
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
                ind_flux[el.name] = el.val * float(x[self.branch_idx[el.name]])
        for k_el in self.couplings:
            l1 = self.elem_by_name[k_el.ref]
            l2 = self.elem_by_name[k_el.ref2]
            m_val = k_el.val * math.sqrt(max(0.0, l1.val * l2.val))
            i_b1 = float(x[self.branch_idx[l1.name]])
            i_b2 = float(x[self.branch_idx[l2.name]])
            ind_flux[l1.name] += m_val * i_b2
            ind_flux[l2.name] += m_val * i_b1

        for el in self.deck.elements:
            k = el.kind
            if k == "R":
                g = 1.0 / max(1e-15, el.val)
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
                stamp_lin_cap(el.name, el.nodes[0], el.nodes[1], el.val)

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
                    J[bi, bi] -= ag0 * el.val
                else:
                    f[bi] += dv

            elif k == "D":
                Is, nVt, tt, cj0, phi0, mj, bv, ibv, has_bv = self._diode_params(el.model)
                vd = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                id_val = fns["diode_i_z"](vd, Is, nVt, bv, ibv, has_bv, self.gmin)
                gd_val = fns["diode_g_z"](vd, Is, nVt, bv, ibv, has_bv, self.gmin)
                add_i(el.nodes[0], el.nodes[1], id_val)
                self._stamp_g(J, el.nodes[0], el.nodes[1], gd_val)
                if tt > 0.0 or cj0 > 0.0:
                    stamp_charge(el.name, el.nodes[0], el.nodes[1], fns["diode_q_z"](vd, Is, nVt, tt, cj0, phi0, mj, bv, ibv, has_bv),
                                 [(el.nodes[0], el.nodes[1], fns["diode_c_z"](vd, Is, nVt, tt, cj0, phi0, mj, bv, ibv, has_bv))])

            elif k == "M":
                nd, ng, ns, nb = el.nodes
                pol, _, _, charge, cgs, cgd, cbd = self._mos_params(el)
                ids, g = self._mos_channel(el, x)
                add_i(nd, ns, ids)
                for n in (nd, ns):  # as in SPICE, gmin sits across the two bulk junctions
                    add_i(nb, n, self.gmin * (self.v_node(x, nb) - self.v_node(x, n)))
                    self._stamp_g(J, nb, n, self.gmin)
                for n, gn in zip((ng, nd, ns, nb), g):
                    self._stamp_gm(J, nd, ns, n, "0", gn)
                if charge:
                    qc, at = fns["ekv_charge"](*self._mos_bias(el, x, pol), *charge), (ng, nd, ns, nb)
                    for i, n in enumerate(at):
                        stamp_charge(f"{el.name}:q{'gdsb'[i]}", n, "0", pol * qc[i], [(c, "0", qc[4 + 4 * i + j]) for j, c in enumerate(at)])
                stamp_lin_cap(f"{el.name}:gs", ng, ns, cgs)
                stamp_lin_cap(f"{el.name}:gd", ng, nd, cgd)
                if cbd[0] > 0.0:
                    vbd = pol * (self.v_node(x, nb) - self.v_node(x, nd))
                    stamp_charge(f"{el.name}:bd", nb, nd, pol * fns["diode_q"](vbd, 0.0, 1.0, 0.0, *cbd),
                                 [(nb, nd, fns["diode_c"](vbd, 0.0, 1.0, 0.0, *cbd))])

            elif k == "J":
                nd, ng, ns = el.nodes
                pol, vto, beta, lam = self._jfet_params(el.model)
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

                for tag, (n1, n2, Is, cj0, pb) in zip(("gs", "gd"), self._jfet_gate(el)):
                    vj = pol * (self.v_node(x, n1) - self.v_node(x, n2))
                    add_i(n1, n2, pol * fns["diode_i_z"](vj, Is, VT_NOM, *NO_BREAKDOWN, self.gmin))
                    self._stamp_g(J, n1, n2, fns["diode_g_z"](vj, Is, VT_NOM, *NO_BREAKDOWN, self.gmin))
                    if cj0 > 0.0:
                        stamp_charge(f"{el.name}:{tag}", n1, n2, pol * fns["diode_q"](vj, Is, VT_NOM, 0.0, cj0, pb, 0.5),
                                     [(n1, n2, fns["diode_c"](vj, Is, VT_NOM, 0.0, cj0, pb, 0.5))])

            elif k == "Q":
                nc, nb, ne = el.nodes
                pol, currents, be, bc = self._bjt_params(el.model)
                v = vbe, vbc = self._bjt_bias(el, x, pol)
                ic, ib, ic_be, ic_bc, ib_be, ib_bc = fns["bjt_currents"](*v, *currents, self.gmin)
                for n, cur, g_be, g_bc in ((nc, ic, ic_be, ic_bc), (nb, ib, ib_be, ib_bc)):
                    add_i(n, ne, pol * cur)
                    self._stamp_gm(J, n, ne, nb, ne, g_be)
                    self._stamp_gm(J, n, ne, nb, nc, g_bc)
                if be:
                    q, c_be, c_bc = fns["bjt_base_charge"](*v, *be)
                    stamp_charge(f"{el.name}:be", nb, ne, pol * q, [(nb, ne, c_be), (nb, nc, c_bc)])
                if bc:
                    stamp_charge(f"{el.name}:bc", nb, nc, pol * fns["diode_q"](vbc, *bc), [(nb, nc, fns["diode_c"](vbc, *bc))])

        # Stamp mutual inductance off-diagonal Jacobian terms in transient
        if tran_ctx is not None:
            ag0 = tran_ctx["ag0"]
            for k_el in self.couplings:
                l1 = self.elem_by_name[k_el.ref]
                l2 = self.elem_by_name[k_el.ref2]
                m_val = k_el.val * math.sqrt(max(0.0, l1.val * l2.val))
                b1, b2 = self.branch_idx[l1.name], self.branch_idx[l2.name]
                J[b1, b2] -= ag0 * m_val
                J[b2, b1] -= ag0 * m_val

        return f, J, state_now

    def _limit_step(self, x_old: np.ndarray, dx: np.ndarray) -> np.ndarray:
        x_try = x_old + dx
        scale = 1.0
        for el in self.deck.elements:
            if el.kind == "D":
                Is, nVt, _, _, _, _, bv, ibv, has_bv = self._diode_params(el.model)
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
                nc, nb, ne = el.nodes           # or drain, gate, source: junctions sit in the same places
                if el.kind == "Q":
                    pol, (Is, vt_be, vt_bc, *_), *_ = self._bjt_params(el.model)
                else:
                    pol, Is, vt_be, vt_bc = self._jfet_params(el.model)[0], self._jfet_gate(el)[0][2], VT_NOM, VT_NOM
                for n_a, n_c, nvt in ((nb, ne, vt_be), (nb, nc, vt_bc)):
                    vcrit = nvt * math.log(nvt / (math.sqrt(2.0) * max(1e-30, Is)))
                    vold = pol * (self.v_node(x_old, n_a) - self.v_node(x_old, n_c))
                    vnew = pol * (self.v_node(x_try, n_a) - self.v_node(x_try, n_c))
                    vlim = _pnjlim(vnew, vold, nvt, vcrit)
                    if abs(vnew - vold) > 1e-12:
                        scale = min(scale, abs(vlim - vold) / abs(vnew - vold))
        return x_old + max(1e-4, scale) * dx

    def solve_nr(
        self,
        x_init: np.ndarray | None = None,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
        apply_ic: bool = False,
        max_iter: int = 130,
    ) -> tuple[np.ndarray, dict[str, float], float, int]:
        args = dict(tran_ctx=tran_ctx, apply_ic=apply_ic)

        def newton(x: np.ndarray, iters: int, **src: Any) -> tuple[np.ndarray, dict[str, float], float, int, bool]:
            state, kcl_err = {}, 0.0
            for it in range(1, iters + 1):
                f, J, state = self.eval_residual_and_jacobian(x, **src, **args)
                kcl_err = float(np.max(np.abs(f))) if self.dim else 0.0
                if kcl_err < 1e-15:
                    return x, state, kcl_err, it, True
                dx = np.linalg.solve(J, -f)
                step = float(np.max(np.abs(dx)))
                # A small residual alone is not enough: 1e-11 A into 100 kohm is still 1 uV.
                if (kcl_err < 1e-11 and step < 1e-10) or (kcl_err < 1e-9 and step < 1e-12):
                    return x, state, kcl_err, it, True
                x = self._limit_step(x, dx)
            return x, state, kcl_err, iters, False

        x0 = np.zeros(self.dim, dtype=np.float64) if x_init is None else x_init.copy()
        x, state, kcl_err, it, ok = newton(x0, max_iter, t=t, dc_overrides=dc_overrides)
        if ok:
            return x, state, kcl_err, it

        if x_init is None and tran_ctx is None:
            x = np.zeros(self.dim, dtype=np.float64)
            for alpha in np.linspace(0.1, 1.0, 10):
                scaled = {el.name: alpha * (dc_overrides.get(el.name, el.dc) if dc_overrides else el.dc)
                          for el in self.deck.elements if el.kind in ("V", "I")}
                x, *_ = newton(x, 80, t=None, dc_overrides=scaled)

        f, _, state = self.eval_residual_and_jacobian(x, t=t, dc_overrides=dc_overrides, **args)
        kcl_err = float(np.max(np.abs(f))) if self.dim else 0.0
        if not (kcl_err < DRIFT):
            raise Drift(f"KCL failed to converge: max residual = {kcl_err:.3e} A (limit {DRIFT:.1e} A)")
        return x, state, kcl_err, max_iter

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
                self._stamp_g(C_ac, el.nodes[0], el.nodes[1], el.val)
            elif el.kind == "L":
                C_ac[self.branch_idx[el.name], self.branch_idx[el.name]] -= el.val
            elif el.kind == "D":
                Is, nVt, tt, cj0, phi0, mj, bv, ibv, has_bv = self._diode_params(el.model)
                if tt > 0.0 or cj0 > 0.0:
                    vd = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                    self._stamp_g(C_ac, el.nodes[0], el.nodes[1], fns["diode_c_z"](vd, Is, nVt, tt, cj0, phi0, mj, bv, ibv, has_bv))
            elif el.kind == "M":
                nd, ng, ns, nb = el.nodes
                pol, _, _, charge, cgs, cgd, cbd = self._mos_params(el)
                if charge:
                    qc, at = fns["ekv_charge"](*self._mos_bias(el, x_op, pol), *charge), (ng, nd, ns, nb)
                    for i, n in enumerate(at):
                        for j, c in enumerate(at):
                            self._stamp_gm(C_ac, n, "0", c, "0", qc[4 + 4 * i + j])
                if cgs > 0: self._stamp_g(C_ac, ng, ns, cgs)
                if cgd > 0: self._stamp_g(C_ac, ng, nd, cgd)
                if cbd[0] > 0:
                    vbd = pol * (self.v_node(x_op, nb) - self.v_node(x_op, nd))
                    self._stamp_g(C_ac, nb, nd, fns["diode_c"](vbd, 0.0, 1.0, 0.0, *cbd))
            elif el.kind == "J":
                pol = self._jfet_params(el.model)[0]
                for n1, n2, Is, cj0, pb in self._jfet_gate(el):
                    if cj0 > 0:
                        vj = pol * (self.v_node(x_op, n1) - self.v_node(x_op, n2))
                        self._stamp_g(C_ac, n1, n2, fns["diode_c"](vj, Is, VT_NOM, 0.0, cj0, pb, 0.5))
            elif el.kind == "Q":
                nc, nb, ne = el.nodes
                pol, _, be, bc = self._bjt_params(el.model)
                v = self._bjt_bias(el, x_op, pol)
                if be:
                    _, c_be, c_bc = fns["bjt_base_charge"](*v, *be)
                    self._stamp_gm(C_ac, nb, ne, nb, ne, c_be)
                    self._stamp_gm(C_ac, nb, ne, nb, nc, c_bc)
                if bc:
                    self._stamp_g(C_ac, nb, nc, fns["diode_c"](v[1], *bc))
            elif el.kind == "V" and el.ac_mag != 0.0:
                b_ac[self.branch_idx[el.name]] += el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
            elif el.kind == "I" and el.ac_mag != 0.0:
                ph = el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                if i1 >= 0: b_ac[i1] -= ph
                if i2 >= 0: b_ac[i2] += ph
        for k_el in self.couplings:
            l1, l2 = self.elem_by_name[k_el.ref], self.elem_by_name[k_el.ref2]
            m_val = k_el.val * math.sqrt(max(0.0, l1.val * l2.val))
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
                si = 4.0 * BOLTZMANN_K * TEMP_K / max(1e-15, el.val)
                noise_sources.append((at(el.nodes[0]), at(el.nodes[1]), si, 0.0, 1.0))
            elif el.kind == "D":
                Is, nVt, _, _, _, _, bv, ibv, has_bv = self._diode_params(el.model)
                vd = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                id_dc = abs(fns["diode_i_z"](vd, Is, nVt, bv, ibv, has_bv, 0.0))
                noise_sources.append((at(el.nodes[0]), at(el.nodes[1]), 2.0 * Q_ELEM * id_dc, *self._flicker(el, id_dc)))
            elif el.kind == "M":
                nd, _, ns, _ = el.nodes
                noise_sources.append((at(nd), at(ns), *self._mos_noise(el, x_op)))
            elif el.kind == "J":
                nd, ng, ns = el.nodes
                pol, vto, beta, lam = self._jfet_params(el.model)
                a = (pol * (self.v_node(x_op, ng) - self.v_node(x_op, ns)), pol * (self.v_node(x_op, nd) - self.v_node(x_op, ns)), vto, beta, lam, 0.0)
                noise_sources.append((at(nd), at(ns), (8.0 / 3.0) * BOLTZMANN_K * TEMP_K * abs(fns["jfet_gm"](*a)), *self._flicker(el, fns["jfet_ids"](*a))))
            elif el.kind == "Q":
                nc, nb, ne = el.nodes
                pol, currents, *_ = self._bjt_params(el.model)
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
                df_dp = -dv / (el.val ** 2)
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
                Is, nVt, _, _, _, _, bv, ibv, has_bv = self._diode_params(el.model)
                vd = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                id_only = fns["diode_i_z"](vd, Is, nVt, *NO_BREAKDOWN, 0.0)
                df_dIs = id_only / max(1e-30, Is)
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

    def run_tran(self, tstep: float, tstop: float) -> dict[str, Any]:
        """Transient with the step set by local truncation error; samples land on multiples of tstep.

        Between source corners the rule is trapezoidal, or Gear-2 (variable-step BDF2, which damps
        what the trapezoidal rule lets ring) under `.option method=gear`. Either is entered by one
        Backward-Euler step because currents jump at a corner. The error of a step is Milne's: the
        corrector's charge (or flux) minus what the previous three points predict, scaled to the
        rule's own truncation error.
        `.option step=fixed` turns the control off and never steps past an output.
        """
        n = max(1, math.ceil(tstop / tstep - 1e-9))
        dt = tstop / n
        tiny, h_min = 1e-9 * dt, 1e-6 * dt
        fixed = self.deck.options.get("step") == "fixed"
        gear = self.deck.options.get("method", "trap") == "gear"
        h_max = dt if fixed else max(dt, tstop / 50.0)

        x, state, worst, _ = self.solve_nr(t=0.0, apply_ic=bool(self.deck.ic))
        out = np.zeros((n + 1, self.dim))
        out[0] = x
        q_keys = [k for k in state if k.startswith(("q:", "phi:"))]
        charges = lambda st: np.array([st[k] for k in q_keys])
        rates = lambda st: np.array([st["v:" + k[4:] if k.startswith("phi:") else "i:" + k[2:]] for k in q_keys])     # dq/dt, dphi/dt
        q_max = np.maximum(Q_FLOOR, np.abs(charges(state)))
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
            h, land = dt / 256.0, fixed
            while mark - t > tiny:
                end = nxt * dt if land and nxt <= n and nxt * dt < mark - tiny else mark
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
                ctx = dict(ag0=ag0, hist=dict(zip(q_keys, hist.tolist())))
                try:
                    x_new, st_new, kcl, _ = self.solve_nr(x_init=x, t=t_new, tran_ctx=ctx)
                except Drift:
                    if fixed or h_now <= h_min:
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
                    err_q = float(np.max(c * np.abs(d) / (TRAN_RELTOL * np.maximum(q_max, np.abs(q_new)))))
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
                q_max, x_max = np.maximum(q_max, np.abs(q_new)), np.maximum(x_max, np.abs(x_new))
                t, x, state, worst = t_new, x_new, st_new, max(worst, kcl)

                grow = 2.0 if fixed or len(qs) == 2 else min(2.0, 0.8 / math.cbrt(max(1e-9, err_q)))
                if h_now == left and not first and grow >= 1.0:
                    h = min(h_max, max(h, grow * h_now))    # cut short by a mark: that says nothing against h
                else:
                    h = min(h_max, max(h_min, h_now * max(0.5, grow)))

        labels = [*(f"v({k})" for k in self.node_idx), *(f"i({el.name})" for el in self.branch_elems)]
        return dict(kind="tran", time=np.arange(n + 1) * dt, traces={k: out[:, i].copy() for i, k in enumerate(labels) if "#" not in k},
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
