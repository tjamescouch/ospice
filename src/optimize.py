""".optimize: size the parts of a deck so that it meets targets.

    .optimize R1(100..100k) C1(1p..1u) M1.W(1u..100u)
    + target ac_db(v(out), 1k)=0 ac_db(v(out), 10k)<-20 pm(v(out))>60

Parts: the value of R, C, L, E, F, G, H; the DC value of V, I; M1.W and M1.L of a MOSFET.
Targets, each with =, < or >:
    ac_db(v(n), f)  ac_phase(v(n), f)     gain in dB, phase in degrees
    ugf(v(n))  pm(v(n))                   unity-gain frequency, phase margin in degrees
    dc(v(n))  tran(v(n), t)               operating point, voltage at a time inside the deck's .tran

The minimiser is L-BFGS-B, which is also what SEL's `via lbfgs` runs when there are bounds. All but
tran have exact gradients: one transpose solve per frequency gives d(out)/d(matrix), and the matrix
itself is differenced along each part, moving the operating point with it. tran is differenced whole,
at a fixed step so that both runs take the same steps. viewer/optimize.mjs is the browser's copy.
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import minimize

import ospice

STARTS = 8          # the deck's own values, then points spread over the whole range
DIFF = 1e-5         # half-width of the central differences, relative
DIFF_TRAN = 1e-4
MARGIN = 0.05       # aim this far inside an inequality, in units of miss
PARTS, TARGETS = "RCLEFGHVI", ("ac_db", "ac_phase", "ugf", "pm", "dc", "tran")


class Part(NamedTuple):
    name: str        # "r1", "m1.w"
    lo: float
    hi: float


class Target(NamedTuple):
    kind: str
    node: str
    at: float | None  # frequency or time
    op: str
    want: float

    @property
    def label(self) -> str:
        return f"{self.kind}(v({self.node}){'' if self.at is None else f', {self.at:g}'}){self.op}{self.want:g}"

    def miss(self, got: float) -> tuple[float, float]:
        """(got - want) in units of 1 dB, 5 degrees, 10 % of a frequency or 1 % of a voltage, and its derivative."""
        if self.kind == "ugf":
            return math.log(got / self.want) / 0.1, 1.0 / (0.1 * got)
        unit = 1.0 if self.kind == "ac_db" else 5.0 if self.kind in ("ac_phase", "pm") else 0.01 * abs(self.want) or 0.01
        d = got - self.want
        return (((d + 180.0) % 360.0 - 180.0) if self.kind == "ac_phase" else d) / unit, 1.0 / unit

    def penalty(self, got: float) -> tuple[float, float]:
        """Squared miss, and its derivative. An inequality costs nothing once it holds with a little to spare."""
        m, dm = self.miss(got)
        if self.op != "=":
            m = max(0.0, m + MARGIN) if self.op == "<" else min(0.0, m - MARGIN)
        return m * m, 2.0 * m * dm

    def met(self, got: float) -> bool:
        m = self.miss(got)[0]
        return bool(abs(m) <= 0.1 if self.op == "=" else m <= 0.0 if self.op == "<" else m >= 0.0)


def parse(line: str, params: dict[str, float]) -> tuple[list[Part], list[Target]]:
    m = re.match(r"\.optimi[sz]e\s+(.*?)\s+targets?\s+(.*)$", line, flags=re.I)
    if not m:
        raise ValueError(".optimize needs parts and targets: .optimize R1(100..100k) target ac_db(v(out), 1k)=0")
    val = lambda s: ospice.parse_val(s, params)
    part_re = r"([A-Za-z][\w.#]*)\(\s*([^().]*(?:\.[^().]+)?)\s*\.\.\s*([^()]+?)\s*\)"
    target_re = r"(\w+)\(\s*v\(\s*([^()\s]+)\s*\)\s*(?:,\s*([^()]+?)\s*)?\)\s*([<>]?=?)\s*([^\s,()]+)"
    for text, pattern in ((m[1], part_re), (m[2], target_re)):
        rest = re.sub(pattern, "", text).strip(" ,\t")
        if rest:
            raise ValueError(f".optimize cannot read {rest!r}")
    parts = [Part(n.lower(), val(a), val(b)) for n, a, b in re.findall(part_re, m[1])]
    targets = [Target(k.lower(), ospice._norm_node(n), val(at) if at else None, op[0], val(w))
               for k, n, at, op, w in re.findall(target_re, m[2])]
    for p in parts:
        if not p.lo < p.hi:
            raise ValueError(f".optimize {p.name}: the range {p.lo:g}..{p.hi:g} is empty")
    for t in targets:
        if t.kind not in TARGETS:
            raise ValueError(f".optimize has no target {t.kind!r}; it knows {', '.join(TARGETS)}")
        if (t.at is None) != (t.kind in ("ugf", "pm", "dc")):
            raise ValueError(f".optimize {t.kind}: {'needs a frequency or time' if t.at is None else 'takes only a node'}")
        if t.kind == "ugf" and not t.want > 0.0:
            raise ValueError(".optimize ugf: needs a positive frequency")
    return parts, targets


class Problem:
    """The deck as a function of its parts. u is ln(value), or the fraction of the range if that reaches zero."""

    def __init__(self, deck: ospice.Deck, parts: list[Part], targets: list[Target]):
        deck = dataclasses.replace(deck, elements=[dataclasses.replace(e, extra=dict(e.extra)) for e in deck.elements])
        self.deck, self.parts, self.targets = deck, parts, targets
        self.ckt = ospice.MNACircuit(deck)
        self.slots = [self._slot(p) for p in parts]
        self.log = [p.lo > 0.0 for p in parts]
        self.bounds = [(math.log(p.lo), math.log(p.hi)) if g else (0.0, 1.0) for p, g in zip(parts, self.log)]
        self.start = np.array([self._u(k, self._get(k)) for k in range(len(parts))])
        self.evals = 0
        for t in targets:
            if t.node not in self.ckt.node_idx:
                raise ValueError(f".optimize: no node {t.node!r}")
        sweeps = [a for k, a in deck.analyses if k == "ac"]
        self.span = (sweeps[0][2], sweeps[0][3]) if sweeps else (1.0, 1e10)   # where ugf and pm look
        trans = [a for k, a in deck.analyses if k == "tran"]
        self.tran, self.fixed = trans[0] if trans else None, None
        if any(t.kind == "tran" for t in targets):
            if not self.tran or any(t.kind == "tran" and not 0.0 <= t.at <= self.tran[1] for t in targets):
                raise ValueError(".optimize tran: needs a .tran that covers the time")
            self.fixed = ospice.MNACircuit(dataclasses.replace(deck, options={**deck.options, "step": "fixed"}))

    def _slot(self, p: Part) -> tuple[ospice.Element, str]:
        by_name = {e.name: e for e in self.deck.elements}
        el, (stem, _, field) = by_name.get(p.name), p.name.rpartition(".")
        if el and el.kind in PARTS:
            return el, "dc" if el.kind in "VI" else "val"
        if field in ("w", "l") and by_name.get(stem) and by_name[stem].kind == "M":
            return by_name[stem], field
        raise ValueError(f".optimize: no part {p.name!r}")

    def _get(self, k: int) -> float:
        el, f = self.slots[k]
        return self.ckt._mos_size(el)["wl".index(f)] if f in "wl" else getattr(el, f)

    def _u(self, k: int, v: float) -> float:
        p = self.parts[k]
        v = min(p.hi, max(p.lo, v))
        return math.log(v) if self.log[k] else (v - p.lo) / (p.hi - p.lo)

    def value(self, k: int, u: float) -> float:
        p = self.parts[k]
        return math.exp(u) if self.log[k] else p.lo + u * (p.hi - p.lo)

    def set(self, k: int, v: float) -> None:
        el, f = self.slots[k]
        if f in "wl":
            el.extra[f] = v
        else:
            setattr(el, f, v)
        for ckt in (self.ckt, self.fixed):
            if ckt:
                ckt.reset()

    def _response(self, G: np.ndarray, C: np.ndarray, b: np.ndarray, node: str, f: float) -> complex:
        return np.linalg.solve(G + 2j * math.pi * f * C, b)[self.ckt.node_idx[node]]

    def _crossing(self, G: np.ndarray, C: np.ndarray, b: np.ndarray, node: str) -> tuple[float, float]:
        """Where the gain first falls through 1, and the phase margin there."""
        n = max(2, math.ceil(20 * math.log10(self.span[1] / self.span[0])))
        fs = np.geomspace(*self.span, n + 1)
        H = np.array([self._response(G, C, b, node, f) for f in fs])
        down = np.flatnonzero((np.abs(H[:-1]) >= 1.0) & (np.abs(H[1:]) < 1.0))
        if not len(down):
            raise ospice.Drift(f"the gain at v({node}) never falls through 1")
        k = int(down[0])
        lo, hi = math.log(fs[k]), math.log(fs[k + 1])
        while hi - lo > 1e-14 * abs(hi) + 1e-15:
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            lo, hi = (mid, hi) if abs(self._response(G, C, b, node, math.exp(mid))) >= 1.0 else (lo, mid)
        f = math.exp(lo)
        ph = np.degrees(np.unwrap(np.angle([*H[:k + 1], self._response(G, C, b, node, f)])))
        return f, float(180.0 + ph[-1] - 180.0 * round(ph[0] / 180.0))      # an inverting amplifier starts at 180

    def measure(self, u: np.ndarray, grad: bool = False, search: bool = False) -> tuple[list[float], np.ndarray]:
        """Every target's value, and its derivative by u (one row per target)."""
        self.evals += 1
        ckt, idx, n = self.ckt, self.ckt.node_idx, len(self.parts)
        vals = [self.value(k, x) for k, x in enumerate(u)]
        for k, v in enumerate(vals):
            self.set(k, v)
        got, dgot = [], np.zeros((len(self.targets), n))
        x_op, *_ = ckt.solve_nr()
        G = ckt.eval_residual_and_jacobian(x_op)[1]
        C, b = ckt._build_ac_reactive(x_op)
        moves = []
        if grad and any(t.kind != "tran" for t in self.targets):
            for k in range(n):
                near = [self.value(k, u[k] + s * DIFF) for s in (1, -1)]
                f = []
                for v in near:
                    self.set(k, v)
                    f.append(ckt.eval_residual_and_jacobian(x_op)[0])
                dx = np.linalg.solve(G, -(f[0] - f[1]) / (2 * DIFF))
                ends = []
                for v, s in zip(near, (1, -1)):
                    self.set(k, v)
                    x = x_op + s * DIFF * dx
                    ends.append((ckt.eval_residual_and_jacobian(x)[1], ckt._build_ac_reactive(x)[0]))
                self.set(k, vals[k])
                moves.append((dx, *((p - m) / (2 * DIFF) for p, m in zip(*ends))))
        runs = None
        for i, t in enumerate(self.targets):
            if t.kind == "dc":
                got.append(float(x_op[idx[t.node]]))
                dgot[i] = [m[0][idx[t.node]] for m in moves] if grad else 0.0
            elif t.kind == "tran":
                if runs is None:
                    runs = self._transients(u, vals, grad, search)
                at = lambda r: float(np.interp(t.at, r["time"], r["traces"][f"v({t.node})"]))
                got.append(at(runs[0]))
                if grad:
                    dgot[i] = [(at(runs[1 + 2 * k]) - at(runs[2 + 2 * k])) / (2 * DIFF_TRAN) for k in range(n)]
            else:
                f, pm = self._crossing(G, C, b, t.node) if t.kind in ("ugf", "pm") else (t.at, 0.0)
                jw = 2j * math.pi * f
                A = G + jw * C
                x = np.linalg.solve(A, b)
                H = x[idx[t.node]]
                if H == 0.0:
                    raise ospice.Drift(f"no signal at v({t.node})")
                deg = math.degrees(np.angle(H))
                got.append({"ac_db": 20.0 * math.log10(abs(H)), "ac_phase": deg, "ugf": f, "pm": pm}[t.kind])
                if grad:
                    e = np.zeros(ckt.dim)
                    e[idx[t.node]] = 1.0
                    lam = np.linalg.solve(A.T, e)
                    dln = np.array([-(lam @ (dG + jw * dC) @ x) / H for _, dG, dC in moves])       # d ln H
                    if t.kind in ("ugf", "pm"):
                        slope = -(lam @ (jw * C) @ x) / H                                           # by ln f
                        dlnf = -dln.real / slope.real                                               # |H| stays 1
                        dgot[i] = f * dlnf if t.kind == "ugf" else np.degrees(dln.imag + slope.imag * dlnf)
                    else:
                        dgot[i] = 20.0 / math.log(10.0) * dln.real if t.kind == "ac_db" else np.degrees(dln.imag)
        return got, dgot

    def _transients(self, u: np.ndarray, vals: list[float], grad: bool, search: bool) -> list[dict[str, Any]]:
        ckt = self.fixed if grad or search else self.ckt
        runs = [ckt.run_tran(*self.tran)]
        for k in range(len(self.parts)) if grad else ():
            for s in (1, -1):
                self.set(k, self.value(k, u[k] + s * DIFF_TRAN))
                runs.append(ckt.run_tran(*self.tran))
            self.set(k, vals[k])
        return runs

    def cost(self, u: np.ndarray) -> tuple[float, np.ndarray]:
        try:
            got, dgot = self.measure(u, grad=True, search=True)
        except (ospice.Drift, np.linalg.LinAlgError):
            return 1e12, np.zeros(len(u))        # no operating point, or no crossing: the line search backs off
        pens = [t.penalty(g) for t, g in zip(self.targets, got)]
        return sum(p for p, _ in pens), np.array([d for _, d in pens]) @ dgot


def halton(i: int, base: int) -> float:
    f, r = 1.0, 0.0
    while i:
        f /= base
        i, digit = divmod(i, base)
        r += f * digit
    return r


def _primes(n: int) -> list[int]:
    out, c = [], 2
    while len(out) < n:
        if all(c % p for p in out):
            out.append(c)
        c += 1
    return out


def optimize(deck: ospice.Deck) -> tuple[ospice.Deck, dict[str, Any]]:
    """The deck with its parts sized, and what came of it. The parts are rounded to six digits first."""
    prob = Problem(deck, *deck.optimize)
    best = None
    lo, hi = np.array(prob.bounds).T
    for s in range(STARTS):
        u0 = prob.start if s == 0 else lo + (hi - lo) * np.array([halton(s, p) for p in _primes(len(lo))])
        r = minimize(prob.cost, u0, jac=True, method="L-BFGS-B", bounds=prob.bounds,
                     options=dict(maxiter=500, maxcor=20, ftol=1e-13, gtol=1e-9))
        vals = [min(p.hi, max(p.lo, float(f"{prob.value(k, x):.6g}"))) for k, (p, x) in enumerate(zip(prob.parts, r.x))]
        try:
            got, _ = prob.measure(np.array([prob._u(k, v) for k, v in enumerate(vals)]))
        except (ospice.Drift, np.linalg.LinAlgError):
            continue
        met = [t.met(g) for t, g in zip(prob.targets, got)]
        rank = (-sum(met), sum(t.penalty(g)[0] for t, g in zip(prob.targets, got)))
        if best is None or rank < best[0]:
            best = rank, vals, got, met, s + 1
        if all(met):
            break
    if best is None:
        raise ospice.Drift(".optimize: the circuit could not be solved at any starting point")
    _, vals, got, met, starts = best
    for k, v in enumerate(vals):
        prob.set(k, v)
    return prob.deck, dict(
        kind="optimize", values={p.name: v for p, v in zip(prob.parts, vals)}, met=all(met), starts=starts, evaluations=prob.evals,
        targets=[dict(target=t.label, got=g, met=m) for t, g, m in zip(prob.targets, got, met)])
