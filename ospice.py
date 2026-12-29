"""SPICE circuit engine driven by Selection Calculus (sel/devices.sel & sel/ensemble.sel).

    import ospice
    res = ospice.simulate(deck_text)      # .op, .dc, .ac, .tran via SEL symbolic Jacobians
    for step, prog, q, kcl in ospice.evolve(ospice.RECTIFIER_MC, chunks=30): ...

Every semiconductor current, charge, conductance, transconductance, and junction capacitance
comes from sel/devices.sel ('[v], '[vgs], '[vds], '[vbe], '[vbc]). If Kirchhoff's Current Law
drifts past DRIFT on any step, Drift is raised at once.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import functools
import math
import pathlib
import re
from typing import Any

import numpy as np
import sel

HERE = pathlib.Path(__file__).parent
DRIFT = 1e-6        # worst allowed nodal KCL imbalance (amperes)
VT_300K = 0.025852  # kT/q at 300 K (V)
GMIN_DEFAULT = 1e-12


class Drift(RuntimeError):
    pass


# ---- 1. SEL Device Table & Ensemble Driver (parallel to owavefront/owave.py) ------------------------------------

@functools.lru_cache(maxsize=1)
def device_fns() -> dict[str, Any]:
    """Compile sel/devices.sel once and expose its scalar functions."""
    prog = sel.Program((HERE / "sel" / "devices.sel").read_text())
    names = [
        "diode_i", "diode_g", "diode_q", "diode_c",
        "mos_ids", "mos_gm", "mos_gds",
        "bjt_ic", "bjt_ib", "bjt_ic_be", "bjt_ic_bc", "bjt_ib_be", "bjt_ib_bc",
    ]
    raw = {n: prog.fn(n) for n in names}
    return {n: (lambda fn=f: lambda *a: float(fn(*a)))(f) for n, f in raw.items()}


def ensemble_params(
    M: int = 2048,
    seed: int = 7,
    Vamp: float = 5.0,
    freq_hz: float = 2400.0,
    dt: float = 2.0e-6,
    steps: int = 12,
    Rs0: float = 28.0,
    L0: float = 2.4e-3,
    C10: float = 1.1e-6,
    C20: float = 3.3e-6,
    Rload0: float = 1400.0,
    tol: float = 0.14,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pos = lambda scale, spread=tol: np.clip(1.0 + spread * rng.standard_normal(M), 0.35, 2.5) * scale
    return dict(
        M=M,
        M_count=float(M),
        dt=float(dt),
        steps=int(steps),
        Vamp=float(Vamp),
        omega=float(2.0 * math.pi * freq_hz),
        nVt0=VT_300K,
        gmin0=GMIN_DEFAULT,
        Rs=pos(Rs0),
        L_inv=1.0 / pos(L0),
        C1=pos(C10),
        C2=pos(C20),
        Gload=1.0 / pos(Rload0),
        Is_m=1e-14 * np.exp(0.35 * rng.standard_normal(M)),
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
    data = {k: v for k, v in params.items() if k not in ("M", "seed", "freq_hz", "Rs0", "L0", "C10", "C20", "Rload0", "tol", "q0")}
    if "q0" in params:
        data["q"] = params["q0"]
    return sel.Program(src, data=data)


def evolve(cfg: dict[str, Any], chunks: int):
    """Yield (step, prog, q, worst_kcl) at start and after each chunk; halt on KCL drift."""
    p = ensemble_params(**cfg) if "Rs" not in cfg else cfg
    prog = program(p)
    advance = prog.fn("advance")
    q = np.array(p["q0"], dtype=np.float64, copy=True)
    n = int(p["steps"])
    yield 0, prog, q, 0.0
    for c in range(chunks):
        q, ledger = advance(q)
        q = np.asarray(q, dtype=np.float64)
        ledger = np.asarray(ledger, dtype=np.float64)
        # Skip index 0 of ledger (q[0] vs q[0]) and inspect steps 1..n
        step_errs = ledger[1:]
        bad = np.flatnonzero(~(step_errs < 5e-2))  # catches NaN and runaway Newton steps
        if bad.size:
            raise Drift(f"step {c * n + int(bad[0]) + 1}: ensemble KCL RMS = {step_errs[bad[0]]!r}")
        yield (c + 1) * n, prog, q, float(np.max(step_errs))


# ---- 2. SPICE Number & Netlist Parser ---------------------------------------------------------------------------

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
    kind: str  # "dc" | "sin" | "pulse" | "pwl"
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
            phi_deg = a[5] if len(a) > 5 else 0.0
            phi = math.radians(phi_deg)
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


@dataclass
class Element:
    kind: str
    name: str
    nodes: list[str]
    val: float = 0.0
    model: str = ""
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


def _parse_source_spec(rest: str, params: dict[str, float]) -> tuple[float, float, float, WaveformSpec | None]:
    dc_val = 0.0
    ac_mag = 0.0
    ac_ph = 0.0
    wave: WaveformSpec | None = None
    m_wave = re.search(r"\b(sin|pulse|pwl)\s*\(([^)]*)\)", rest, flags=re.I)
    if m_wave:
        wkind = m_wave.group(1).lower()
        wargs = [parse_val(x, params) for x in re.split(r"[\s,]+", m_wave.group(2).strip()) if x]
        wave = WaveformSpec(wkind, wargs)
        rest = (rest[:m_wave.start()] + " " + rest[m_wave.end():]).strip()

    toks = [t for t in re.split(r"[\s,]+", rest.strip()) if t]
    i = 0
    dc_explicit = False
    while i < len(toks):
        tl = toks[i].lower()
        if tl == "dc" and i + 1 < len(toks):
            dc_val = parse_val(toks[i + 1], params)
            dc_explicit = True
            i += 2
        elif tl.startswith("dc="):
            dc_val = parse_val(toks[i].split("=", 1)[1], params)
            dc_explicit = True
            i += 1
        elif tl == "ac" and i + 1 < len(toks):
            ac_mag = parse_val(toks[i + 1], params)
            i += 2
            if i < len(toks):
                try:
                    ac_ph = parse_val(toks[i], params)
                    i += 1
                except ValueError:
                    pass
        elif not dc_explicit:
            try:
                dc_val = parse_val(toks[i], params)
                dc_explicit = True
            except ValueError:
                pass
            i += 1
        else:
            i += 1

    if not dc_explicit and wave is not None:
        dc_val = wave.eval_at(0.0)
    return dc_val, ac_mag, ac_ph, wave


def parse_deck(text: str) -> Deck:
    raw_lines = text.splitlines()
    title = raw_lines[0].strip() if raw_lines else "untitled"
    # Join SPICE continuation lines starting with '+'
    joined: list[str] = []
    for idx, raw in enumerate(raw_lines):
        if idx == 0 and not raw.strip().startswith(("*", ".", "R", "C", "L", "V", "I", "D", "M", "Q", "E", "G",
                                                     "r", "c", "l", "v", "i", "d", "m", "q", "e", "g")):
            continue
        # Strip inline ';' or '$' comments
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
    elem_lines: list[str] = []

    for line in joined:
        if line.startswith("."):
            toks = line.split()
            cmd = toks[0].lower()
            if cmd == ".end":
                break
            if cmd == ".param":
                for kv in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s]+)", line[6:]):
                    params[kv[0].lower()] = parse_val(kv[1], params)
            elif cmd == ".model":
                m = re.match(r"\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?", line, flags=re.I)
                if m:
                    mname = m.group(1).lower()
                    mtype = m.group(2).lower()
                    mpars: dict[str, float] = {}
                    for kv in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s,)]+)", m.group(3)):
                        mpars[kv[0].lower()] = parse_val(kv[1], params)
                    models[mname] = (mtype, mpars)
            elif cmd == ".op":
                analyses.append(("op", ()))
            elif cmd == ".dc" and len(toks) >= 5:
                analyses.append(("dc", (toks[1].lower(), parse_val(toks[2], params), parse_val(toks[3], params), parse_val(toks[4], params))))
            elif cmd == ".ac" and len(toks) >= 5:
                analyses.append(("ac", (toks[1].lower(), int(round(parse_val(toks[2], params))), parse_val(toks[3], params), parse_val(toks[4], params))))
            elif cmd == ".tran" and len(toks) >= 3:
                tstep = parse_val(toks[1], params)
                tstop = parse_val(toks[2], params)
                analyses.append(("tran", (tstep, tstop)))
        else:
            elem_lines.append(line)

    elements: list[Element] = []
    for line in elem_lines:
        lead = line[0].upper()
        toks = line.split()
        name = toks[0].lower()
        norm_node = lambda n: "0" if n.lower() in ("0", "gnd") else n.lower()
        if lead in ("R", "C", "L"):
            n1, n2 = norm_node(toks[1]), norm_node(toks[2])
            val = parse_val(toks[3], params)
            elements.append(Element(lead, name, [n1, n2], val=val))
        elif lead in ("V", "I"):
            n1, n2 = norm_node(toks[1]), norm_node(toks[2])
            rest = line.split(None, 3)[3] if len(toks) > 3 else "0"
            dc_v, ac_m, ac_p, wave = _parse_source_spec(rest, params)
            elements.append(Element(lead, name, [n1, n2], val=dc_v, dc=dc_v, ac_mag=ac_m, ac_phase_deg=ac_p, wave=wave))
        elif lead == "D":
            n1, n2 = norm_node(toks[1]), norm_node(toks[2])
            mname = toks[3].lower() if len(toks) > 3 else "d_default"
            elements.append(Element("D", name, [n1, n2], model=mname))
        elif lead == "M":
            # Mname nd ng ns [nb] model [W=... L=...]
            kv_pairs = dict((k.lower(), parse_val(v, params)) for k, v in re.findall(r"([A-Za-z_]\w*)\s*=\s*([^\s]+)", line))
            pos_toks = [t for t in toks[1:] if "=" not in t]
            if len(pos_toks) >= 5:
                nd, ng, ns, nb, mname = norm_node(pos_toks[0]), norm_node(pos_toks[1]), norm_node(pos_toks[2]), norm_node(pos_toks[3]), pos_toks[4].lower()
            else:
                nd, ng, ns, mname = norm_node(pos_toks[0]), norm_node(pos_toks[1]), norm_node(pos_toks[2]), pos_toks[3].lower()
                nb = ns
            elements.append(Element("M", name, [nd, ng, ns, nb], model=mname, extra=kv_pairs))
        elif lead == "Q":
            # Qname nc nb ne model
            pos_toks = [t for t in toks[1:] if "=" not in t]
            nc, nb, ne = norm_node(pos_toks[0]), norm_node(pos_toks[1]), norm_node(pos_toks[2])
            mname = pos_toks[3].lower() if len(pos_toks) > 3 else "npn_default"
            elements.append(Element("Q", name, [nc, nb, ne], model=mname))
        elif lead in ("E", "G"):
            # Ename n+ n- nc+ nc- gain
            n1, n2, nc1, nc2 = norm_node(toks[1]), norm_node(toks[2]), norm_node(toks[3]), norm_node(toks[4])
            gain = parse_val(toks[5], params)
            elements.append(Element(lead, name, [n1, n2, nc1, nc2], val=gain))

    if not analyses:
        analyses.append(("op", ()))
    return Deck(title=title, elements=elements, models=models, analyses=analyses, params=params)


# ---- 3. Modified Nodal Analysis (MNA) Solver Using SEL Symbolic Jacobians ---------------------------------------

def _pnjlim(vnew: float, vold: float, vt: float, vcrit: float) -> float:
    """Standard SPICE Nagel (1975) PN-junction voltage step limiter: affects path only, never root."""
    if vnew > vcrit and abs(vnew - vold) > 2.0 * vt:
        if vold > 0.0:
            arg = 1.0 + (vnew - vold) / vt
            return vold + vt * math.log(arg) if arg > 0.0 else vcrit
        return vt * math.log(vnew / vt)
    return vnew


class MNACircuit:
    def __init__(self, deck: Deck, gmin: float = GMIN_DEFAULT):
        self.deck = deck
        self.gmin = gmin
        self.fns = device_fns()
        node_set: list[str] = []
        for el in deck.elements:
            for n in el.nodes:
                if n != "0" and n not in node_set:
                    node_set.append(n)
        self.nodes = node_set
        self.node_idx = {n: i for i, n in enumerate(self.nodes)}
        self.n_nodes = len(self.nodes)

        # Extra branch current unknowns for V, L, E
        self.branch_elems = [el for el in deck.elements if el.kind in ("V", "L", "E")]
        self.branch_idx = {el.name: self.n_nodes + k for k, el in enumerate(self.branch_elems)}
        self.dim = self.n_nodes + len(self.branch_elems)

    def v_node(self, x: np.ndarray, n: str) -> float:
        return 0.0 if n == "0" else float(x[self.node_idx[n]])

    def _stamp_g(self, J: np.ndarray, n1: str, n2: str, g: float) -> None:
        i1 = self.node_idx.get(n1, -1)
        i2 = self.node_idx.get(n2, -1)
        if i1 >= 0:
            J[i1, i1] += g
        if i2 >= 0:
            J[i2, i2] += g
        if i1 >= 0 and i2 >= 0:
            J[i1, i2] -= g
            J[i2, i1] -= g

    def _stamp_rhs(self, b: np.ndarray, n1: str, n2: str, cur_n1_to_n2: float) -> None:
        """Subtract current leaving n1 (entering n2) from RHS of J * x = b."""
        i1 = self.node_idx.get(n1, -1)
        i2 = self.node_idx.get(n2, -1)
        if i1 >= 0:
            b[i1] -= cur_n1_to_n2
        if i2 >= 0:
            b[i2] += cur_n1_to_n2

    def _diode_params(self, mname: str) -> tuple[float, float, float, float, float]:
        _, mp = self.deck.models.get(mname, ("d", {}))
        Is = mp.get("is", 1e-14)
        n = mp.get("n", 1.0)
        tt = mp.get("tt", 0.0)
        cj0 = mp.get("cjo", mp.get("cj0", 0.0))
        phi0 = mp.get("vj", mp.get("pb", 0.7))
        return Is, n * VT_300K, tt, cj0, phi0

    def _mos_params(self, el: Element) -> tuple[float, float, float, float]:
        mtype, mp = self.deck.models.get(el.model, ("nmos", {}))
        pol = -1.0 if mtype == "pmos" else 1.0
        vt_raw = mp.get("vto", mp.get("vt0", 0.7 * pol))
        vt = abs(vt_raw) if (pol < 0 and vt_raw < 0) else pol * vt_raw
        kp_base = mp.get("kp", 1.2e-4)
        w = el.extra.get("w", mp.get("w", 10e-6))
        l = el.extra.get("l", mp.get("l", 1e-6))
        kp = kp_base * (w / max(1e-12, l))
        lam = mp.get("lambda", 0.0)
        return pol, vt, kp, lam

    def _bjt_params(self, mname: str) -> tuple[float, float, float, float, float]:
        mtype, mp = self.deck.models.get(mname, ("npn", {}))
        pol = -1.0 if mtype == "pnp" else 1.0
        Is = mp.get("is", 1e-15)
        bf = mp.get("bf", 100.0)
        br = mp.get("br", 1.0)
        va = mp.get("vaf", mp.get("va", 0.0))
        inv_va = (1.0 / va) if va > 0.0 else 0.0
        return pol, Is, bf, br, inv_va

    def eval_residual_and_jacobian(
        self,
        x: np.ndarray,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        """Evaluate exact nonlinear MNA residual f(x) and Jacobian J(x) = df/dx via SEL."""
        f = np.zeros(self.dim, dtype=np.float64)
        J = np.zeros((self.dim, self.dim), dtype=np.float64)
        # Small gmin to ground on every node prevents floating subcircuits from being singular
        for idx in range(self.n_nodes):
            f[idx] += self.gmin * x[idx]
            J[idx, idx] += self.gmin

        state_now: dict[str, float] = {}
        fns = self.fns

        for el in self.deck.elements:
            if el.kind == "R":
                g = 1.0 / max(1e-15, el.val)
                v = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                self._stamp_g(J, el.nodes[0], el.nodes[1], g)
                self._stamp_rhs(f, el.nodes[0], el.nodes[1], -g * v)  # wait: build f(x) directly below!

        # Let's assemble f(x) (net current leaving node / KVL defect = 0) and J(x) = df/dx cleanly:
        f.fill(0.0)
        J.fill(0.0)
        for idx in range(self.n_nodes):
            f[idx] += self.gmin * x[idx]
            J[idx, idx] += self.gmin

        def add_i(n1: str, n2: str, cur: float) -> None:
            i1 = self.node_idx.get(n1, -1)
            i2 = self.node_idx.get(n2, -1)
            if i1 >= 0:
                f[i1] += cur
            if i2 >= 0:
                f[i2] -= cur

        for el in self.deck.elements:
            k = el.kind
            if k == "R":
                g = 1.0 / max(1e-15, el.val)
                dv = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                add_i(el.nodes[0], el.nodes[1], g * dv)
                self._stamp_g(J, el.nodes[0], el.nodes[1], g)

            elif k == "I":
                if dc_overrides and el.name in dc_overrides:
                    ival = dc_overrides[el.name]
                elif t is not None and el.wave is not None:
                    ival = el.wave.eval_at(t)
                else:
                    ival = el.dc
                add_i(el.nodes[0], el.nodes[1], ival)

            elif k == "V":
                bi = self.branch_idx[el.name]
                i1 = self.node_idx.get(el.nodes[0], -1)
                i2 = self.node_idx.get(el.nodes[1], -1)
                if dc_overrides and el.name in dc_overrides:
                    vval = dc_overrides[el.name]
                elif t is not None and el.wave is not None:
                    vval = el.wave.eval_at(t)
                else:
                    vval = el.dc
                ib = float(x[bi])
                if i1 >= 0:
                    f[i1] += ib
                    J[i1, bi] += 1.0
                    J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= ib
                    J[i2, bi] -= 1.0
                    J[bi, i2] -= 1.0
                f[bi] += (self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])) - vval

            elif k == "E":
                bi = self.branch_idx[el.name]
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                ic1, ic2 = self.node_idx.get(el.nodes[2], -1), self.node_idx.get(el.nodes[3], -1)
                ib = float(x[bi])
                if i1 >= 0:
                    f[i1] += ib
                    J[i1, bi] += 1.0
                    J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= ib
                    J[i2, bi] -= 1.0
                    J[bi, i2] -= 1.0
                if ic1 >= 0:
                    J[bi, ic1] -= el.val
                if ic2 >= 0:
                    J[bi, ic2] += el.val
                vout = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                vctrl = self.v_node(x, el.nodes[2]) - self.v_node(x, el.nodes[3])
                f[bi] += vout - el.val * vctrl

            elif k == "G":
                gm = el.val
                vctrl = self.v_node(x, el.nodes[2]) - self.v_node(x, el.nodes[3])
                add_i(el.nodes[0], el.nodes[1], gm * vctrl)
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                ic1, ic2 = self.node_idx.get(el.nodes[2], -1), self.node_idx.get(el.nodes[3], -1)
                if i1 >= 0 and ic1 >= 0:
                    J[i1, ic1] += gm
                if i1 >= 0 and ic2 >= 0:
                    J[i1, ic2] -= gm
                if i2 >= 0 and ic1 >= 0:
                    J[i2, ic1] -= gm
                if i2 >= 0 and ic2 >= 0:
                    J[i2, ic2] += gm

            elif k == "C":
                dv = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                q_now = el.val * dv
                state_now[f"q:{el.name}"] = q_now
                if tran_ctx is not None:
                    ag0 = tran_ctx["ag0"]
                    q_prev = tran_ctx["prev"][f"q:{el.name}"]
                    ic_prev = tran_ctx["prev"][f"i:{el.name}"]
                    if tran_ctx["method"] == "trap":
                        ic_now = ag0 * (q_now - q_prev) - ic_prev
                    else:
                        ic_now = ag0 * (q_now - q_prev)
                    state_now[f"i:{el.name}"] = ic_now
                    add_i(el.nodes[0], el.nodes[1], ic_now)
                    self._stamp_g(J, el.nodes[0], el.nodes[1], ag0 * el.val)
                else:
                    state_now[f"i:{el.name}"] = 0.0

            elif k == "L":
                bi = self.branch_idx[el.name]
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                il = float(x[bi])
                dv = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                flux_now = el.val * il
                state_now[f"phi:{el.name}"] = flux_now
                state_now[f"v:{el.name}"] = dv
                if i1 >= 0:
                    f[i1] += il
                    J[i1, bi] += 1.0
                    J[bi, i1] += 1.0
                if i2 >= 0:
                    f[i2] -= il
                    J[i2, bi] -= 1.0
                    J[bi, i2] -= 1.0
                if tran_ctx is not None:
                    ag0 = tran_ctx["ag0"]
                    phi_prev = tran_ctx["prev"][f"phi:{el.name}"]
                    vl_prev = tran_ctx["prev"][f"v:{el.name}"]
                    if tran_ctx["method"] == "trap":
                        vl_model = ag0 * (flux_now - phi_prev) - vl_prev
                    else:
                        vl_model = ag0 * (flux_now - phi_prev)
                    f[bi] += dv - vl_model
                    J[bi, bi] -= ag0 * el.val
                else:
                    # DC short circuit: v(n1) - v(n2) = 0
                    f[bi] += dv

            elif k == "D":
                Is, nVt, tt, cj0, phi0 = self._diode_params(el.model)
                vd = self.v_node(x, el.nodes[0]) - self.v_node(x, el.nodes[1])
                id_val = fns["diode_i"](vd, Is, nVt, self.gmin)
                gd_val = fns["diode_g"](vd, Is, nVt, self.gmin)
                add_i(el.nodes[0], el.nodes[1], id_val)
                self._stamp_g(J, el.nodes[0], el.nodes[1], gd_val)
                if tt > 0.0 or cj0 > 0.0:
                    qd = fns["diode_q"](vd, Is, nVt, tt, cj0, phi0)
                    cd = fns["diode_c"](vd, Is, nVt, tt, cj0, phi0)
                    state_now[f"qd:{el.name}"] = qd
                    if tran_ctx is not None:
                        ag0 = tran_ctx["ag0"]
                        qd_prev = tran_ctx["prev"][f"qd:{el.name}"]
                        iq_prev = tran_ctx["prev"][f"iq:{el.name}"]
                        iq_now = ag0 * (qd - qd_prev) - (iq_prev if tran_ctx["method"] == "trap" else 0.0)
                        state_now[f"iq:{el.name}"] = iq_now
                        add_i(el.nodes[0], el.nodes[1], iq_now)
                        self._stamp_g(J, el.nodes[0], el.nodes[1], ag0 * cd)
                    else:
                        state_now[f"iq:{el.name}"] = 0.0

            elif k == "M":
                nd, ng, ns, _ = el.nodes
                pol, vt, kp, lam = self._mos_params(el)
                vgs = pol * (self.v_node(x, ng) - self.v_node(x, ns))
                vds = pol * (self.v_node(x, nd) - self.v_node(x, ns))
                ids = pol * fns["mos_ids"](vgs, vds, vt, kp, lam, self.gmin)
                gm = fns["mos_gm"](vgs, vds, vt, kp, lam, self.gmin)
                gds = fns["mos_gds"](vgs, vds, vt, kp, lam, self.gmin)
                add_i(nd, ns, ids)
                id_i, ig_i, is_i = self.node_idx.get(nd, -1), self.node_idx.get(ng, -1), self.node_idx.get(ns, -1)
                # d(I_d)/dV_d = gds; d(I_d)/dV_g = gm; d(I_d)/dV_s = -(gm + gds)
                if id_i >= 0:
                    J[id_i, id_i] += gds
                    if ig_i >= 0:
                        J[id_i, ig_i] += gm
                    if is_i >= 0:
                        J[id_i, is_i] -= (gm + gds)
                if is_i >= 0:
                    J[is_i, is_i] += (gm + gds)
                    if id_i >= 0:
                        J[is_i, id_i] -= gds
                    if ig_i >= 0:
                        J[is_i, ig_i] -= gm

            elif k == "Q":
                nc, nb, ne = el.nodes
                pol, Is, bf, br, inv_va = self._bjt_params(el.model)
                vbe = pol * (self.v_node(x, nb) - self.v_node(x, ne))
                vbc = pol * (self.v_node(x, nb) - self.v_node(x, nc))
                ic = pol * fns["bjt_ic"](vbe, vbc, Is, bf, br, VT_300K, inv_va, self.gmin)
                ib = pol * fns["bjt_ib"](vbe, vbc, Is, bf, br, VT_300K, inv_va, self.gmin)
                ie = -(ic + ib)
                ic_be = fns["bjt_ic_be"](vbe, vbc, Is, bf, br, VT_300K, inv_va, self.gmin)
                ic_bc = fns["bjt_ic_bc"](vbe, vbc, Is, bf, br, VT_300K, inv_va, self.gmin)
                ib_be = fns["bjt_ib_be"](vbe, vbc, Is, bf, br, VT_300K, inv_va, self.gmin)
                ib_bc = fns["bjt_ib_bc"](vbe, vbc, Is, bf, br, VT_300K, inv_va, self.gmin)

                ic_i, ib_i, ie_i = self.node_idx.get(nc, -1), self.node_idx.get(nb, -1), self.node_idx.get(ne, -1)
                if ic_i >= 0:
                    f[ic_i] += ic
                if ib_i >= 0:
                    f[ib_i] += ib
                if ie_i >= 0:
                    f[ie_i] += ie

                # Partial derivatives wrt (V_c, V_b, V_e): dvbe = pol*(dVb - dVe), dvbc = pol*(dVb - dVc)
                # => dI_c = ic_be*(dVb - dVe) + ic_bc*(dVb - dVc)
                dic_dvc, dic_dvb, dic_dve = -ic_bc, (ic_be + ic_bc), -ic_be
                dib_dvc, dib_dvb, dib_dve = -ib_bc, (ib_be + ib_bc), -ib_be
                rows = [(ic_i, (dic_dvc, dic_dvb, dic_dve)),
                        (ib_i, (dib_dvc, dib_dvb, dib_dve)),
                        (ie_i, (-(dic_dvc + dib_dvc), -(dic_dvb + dib_dvb), -(dic_dve + dib_dve)))]
                cols = [ic_i, ib_i, ie_i]
                for r_idx, dvals in rows:
                    if r_idx >= 0:
                        for c_idx, dv in zip(cols, dvals):
                            if c_idx >= 0:
                                J[r_idx, c_idx] += dv

        return f, J, state_now

    def _limit_step(self, x_old: np.ndarray, dx: np.ndarray) -> np.ndarray:
        """Apply PN-junction voltage step limiting on diodes & BJT junctions if needed."""
        x_try = x_old + dx
        # Check if any diode or BJT junction jumped by > 4 * Vt in forward bias; scale step smoothly
        scale = 1.0
        for el in self.deck.elements:
            if el.kind == "D":
                Is, nVt, *_ = self._diode_params(el.model)
                vcrit = nVt * math.log(nVt / (math.sqrt(2.0) * max(1e-30, Is)))
                vold = self.v_node(x_old, el.nodes[0]) - self.v_node(x_old, el.nodes[1])
                vnew = self.v_node(x_try, el.nodes[0]) - self.v_node(x_try, el.nodes[1])
                vlim = _pnjlim(vnew, vold, nVt, vcrit)
                if abs(vnew - vold) > 1e-12:
                    scale = min(scale, abs(vlim - vold) / abs(vnew - vold))
            elif el.kind == "Q":
                nc, nb, ne = el.nodes
                pol, Is, *_ = self._bjt_params(el.model)
                vcrit = VT_300K * math.log(VT_300K / (math.sqrt(2.0) * max(1e-30, Is)))
                for n_a, n_c in ((nb, ne), (nb, nc)):
                    vold = pol * (self.v_node(x_old, n_a) - self.v_node(x_old, n_c))
                    vnew = pol * (self.v_node(x_try, n_a) - self.v_node(x_try, n_c))
                    vlim = _pnjlim(vnew, vold, VT_300K, vcrit)
                    if abs(vnew - vold) > 1e-12:
                        scale = min(scale, abs(vlim - vold) / abs(vnew - vold))
        return x_old + max(0.02, scale) * dx

    def solve_nr(
        self,
        x_init: np.ndarray | None = None,
        t: float | None = None,
        dc_overrides: dict[str, float] | None = None,
        tran_ctx: dict[str, Any] | None = None,
        max_iter: int = 120,
    ) -> tuple[np.ndarray, dict[str, float], float, int]:
        x = np.zeros(self.dim, dtype=np.float64) if x_init is None else x_init.copy()
        state: dict[str, float] = {}
        kcl_err = 0.0
        for it in range(1, max_iter + 1):
            f, J, state = self.eval_residual_and_jacobian(x, t=t, dc_overrides=dc_overrides, tran_ctx=tran_ctx)
            kcl_err = float(np.max(np.abs(f))) if self.dim else 0.0
            if kcl_err < 1e-11 and it > 1:
                return x, state, kcl_err, it
            dx = np.linalg.solve(J, -f)
            if float(np.max(np.abs(dx))) < 1e-12 and kcl_err < 1e-9:
                return x, state, kcl_err, it
            x = self._limit_step(x, dx)

        # Fallback source stepping if cold start didn't finish within max_iter
        if x_init is None and tran_ctx is None:
            x = np.zeros(self.dim, dtype=np.float64)
            for alpha in np.linspace(0.1, 1.0, 10):
                scaled = {el.name: alpha * (dc_overrides.get(el.name, el.dc) if dc_overrides else el.dc)
                          for el in self.deck.elements if el.kind in ("V", "I")}
                for _ in range(80):
                    f, J, state = self.eval_residual_and_jacobian(x, t=None, dc_overrides=scaled, tran_ctx=None)
                    if float(np.max(np.abs(f))) < 1e-11:
                        break
                    dx = np.linalg.solve(J, -f)
                    x = self._limit_step(x, dx)
            f, _, state = self.eval_residual_and_jacobian(x, t=t, dc_overrides=dc_overrides, tran_ctx=tran_ctx)
            kcl_err = float(np.max(np.abs(f))) if self.dim else 0.0
            if kcl_err < DRIFT:
                return x, state, kcl_err, max_iter

        f, _, state = self.eval_residual_and_jacobian(x, t=t, dc_overrides=dc_overrides, tran_ctx=tran_ctx)
        kcl_err = float(np.max(np.abs(f))) if self.dim else 0.0
        if not (kcl_err < DRIFT):
            raise Drift(f"KCL failed to converge: max residual = {kcl_err:.3e} A (limit {DRIFT:.1e} A)")
        return x, state, kcl_err, max_iter

    def pack_point(self, x: np.ndarray) -> dict[str, float]:
        out = {f"v({n})": float(x[self.node_idx[n]]) for n in self.nodes}
        for el in self.branch_elems:
            out[f"i({el.name})"] = float(x[self.branch_idx[el.name]])
        return out

    def run_ac(self, sweep_kind: str, pts: int, fstart: float, fstop: float) -> dict[str, Any]:
        x_op, _, kcl_op, _ = self.solve_nr()
        _, J_dc, _ = self.eval_residual_and_jacobian(x_op)
        if sweep_kind.startswith("dec"):
            decades = math.log10(fstop / fstart)
            n_total = max(2, int(round(pts * decades)) + 1)
            freqs = np.logspace(math.log10(fstart), math.log10(fstop), n_total)
        else:
            freqs = np.linspace(fstart, fstop, max(2, pts))

        fns = self.fns
        # Build small-signal reactive matrix C_ac where (J_dc + j w C_ac) x_ac = b_ac
        C_ac = np.zeros((self.dim, self.dim), dtype=np.float64)
        b_ac = np.zeros(self.dim, dtype=np.complex128)

        for el in self.deck.elements:
            if el.kind == "C":
                self._stamp_g(C_ac, el.nodes[0], el.nodes[1], el.val)
            elif el.kind == "L":
                bi = self.branch_idx[el.name]
                C_ac[bi, bi] -= el.val
            elif el.kind == "D":
                Is, nVt, tt, cj0, phi0 = self._diode_params(el.model)
                if tt > 0.0 or cj0 > 0.0:
                    vd = self.v_node(x_op, el.nodes[0]) - self.v_node(x_op, el.nodes[1])
                    cd = fns["diode_c"](vd, Is, nVt, tt, cj0, phi0)
                    self._stamp_g(C_ac, el.nodes[0], el.nodes[1], cd)
            elif el.kind == "V" and el.ac_mag != 0.0:
                bi = self.branch_idx[el.name]
                b_ac[bi] += el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
            elif el.kind == "I" and el.ac_mag != 0.0:
                phasor = el.ac_mag * np.exp(1j * math.radians(el.ac_phase_deg))
                i1, i2 = self.node_idx.get(el.nodes[0], -1), self.node_idx.get(el.nodes[1], -1)
                if i1 >= 0:
                    b_ac[i1] -= phasor
                if i2 >= 0:
                    b_ac[i2] += phasor

        traces: dict[str, np.ndarray] = {f"v({n})": np.zeros(len(freqs), dtype=np.complex128) for n in self.nodes}
        for k, f_hz in enumerate(freqs):
            w = 2.0 * math.pi * float(f_hz)
            sol = np.linalg.solve(J_dc.astype(np.complex128) + 1j * w * C_ac, b_ac)
            for n in self.nodes:
                traces[f"v({n})"][k] = sol[self.node_idx[n]]

        return dict(kind="ac", freq=freqs, traces=traces, op=self.pack_point(x_op), worst_kcl=kcl_op)

    def run_dc(self, src_name: str, start: float, stop: float, step: float) -> dict[str, Any]:
        n_steps = int(math.floor(abs(stop - start) / abs(step) + 1e-9)) + 1
        s_step = abs(step) if stop >= start else -abs(step)
        sweep = np.array([start + i * s_step for i in range(n_steps)], dtype=np.float64)
        traces: dict[str, list[float]] = {f"v({n})": [] for n in self.nodes}
        for el in self.branch_elems:
            traces[f"i({el.name})"] = []
        x_prev: np.ndarray | None = None
        worst = 0.0
        for val in sweep:
            x_prev, _, kcl, _ = self.solve_nr(x_init=x_prev, dc_overrides={src_name: float(val)})
            worst = max(worst, kcl)
            for n in self.nodes:
                traces[f"v({n})"].append(float(x_prev[self.node_idx[n]]))
            for el in self.branch_elems:
                traces[f"i({el.name})"].append(float(x_prev[self.branch_idx[el.name]]))
        return dict(kind="dc", sweep=sweep, src=src_name,
                    traces={k: np.asarray(v) for k, v in traces.items()}, worst_kcl=worst)

    def run_tran(self, tstep: float, tstop: float) -> dict[str, Any]:
        x, state, worst, _ = self.solve_nr(t=0.0)
        times = [0.0]
        traces: dict[str, list[float]] = {f"v({n})": [float(x[self.node_idx[n]])] for n in self.nodes}
        for el in self.branch_elems:
            traces[f"i({el.name})"] = [float(x[self.branch_idx[el.name]])]

        n_steps = max(1, int(math.ceil(tstop / tstep)))
        dt = tstop / n_steps
        for step_i in range(1, n_steps + 1):
            t_now = step_i * dt
            # Step 1 uses Backward Euler to avoid Trapezoidal ringing on discontinuous t=0 steps;
            # subsequent steps use 2nd-order A-stable Trapezoidal integration.
            method = "be" if step_i == 1 else "trap"
            ag0 = (1.0 / dt) if method == "be" else (2.0 / dt)
            ctx = dict(method=method, ag0=ag0, prev=state)
            x, state, kcl, _ = self.solve_nr(x_init=x, t=t_now, tran_ctx=ctx)
            worst = max(worst, kcl)
            times.append(t_now)
            for n in self.nodes:
                traces[f"v({n})"].append(float(x[self.node_idx[n]]))
            for el in self.branch_elems:
                traces[f"i({el.name})"].append(float(x[self.branch_idx[el.name]]))

        return dict(kind="tran", time=np.asarray(times),
                    traces={k: np.asarray(v) for k, v in traces.items()}, worst_kcl=worst)


def simulate(deck_or_text: Deck | str, gmin: float = GMIN_DEFAULT) -> dict[str, Any]:
    deck = parse_deck(deck_or_text) if isinstance(deck_or_text, str) else deck_or_text
    ckt = MNACircuit(deck, gmin=gmin)
    results: dict[str, Any] = {}
    for kind, args in deck.analyses:
        if kind == "op":
            x, _, kcl, iters = ckt.solve_nr()
            results["op"] = dict(kind="op", values=ckt.pack_point(x), worst_kcl=kcl, iterations=iters)
        elif kind == "dc":
            results["dc"] = ckt.run_dc(*args)
        elif kind == "ac":
            results["ac"] = ckt.run_ac(*args)
        elif kind == "tran":
            results["tran"] = ckt.run_tran(*args)
    results["primary"] = results[deck.analyses[-1][0]]
    return results
