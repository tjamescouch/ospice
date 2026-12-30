"""The circuit equations f(x) = 0 and their Jacobian, as arrays.

Every linear element is one or more flows g * (x[c1] - x[c2]) that enter row r1 and leave row r2, and
every device law is evaluated once per Newton iteration for all the devices that follow it. The ground
node and the rows of nothing are index `dim`, one past the unknowns, and are dropped on assembly.
"""
from __future__ import annotations

import decimal
import functools
import math
import warnings
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg

import models as cards

NO_BREAKDOWN = (100.0, 0.0, 0.0)  # bv, ibv, hasBv for diode_i_z
# An entry of the matrix this many roundings of its terms in size, or less, is worked out again from those terms.
DOUBTFUL = 8e3
LOST = 64.0                  # and one this many roundings of those in size, or less, may be nothing but rounding
ROUNDINGS = 4.0              # a circuit is singular if errors of this many roundings in its values could make it so
# What each law of sel/devices.sel returns, as (output, [(output, k), ...]): a current or charge, and its
# slopes by the k-th control voltage. First the currents, then the charges.
LAWS: dict[str, tuple[list, list]] = {
    "diode_all": ([(0, [(1, 0)])], [(2, [(3, 0)])]),
    "diode_iv": ([(0, [(1, 0)])], []),
    "diode_qc": ([], [(0, [(1, 0)])]),
    "mos_channel": ([(0, [(1, 0), (2, 1), (3, 2)])], []),
    "ekv_channel": ([(0, [(1, 0), (2, 1), (3, 2), (4, 3)])], []),
    "ekv_charge": ([], [(i, [(4 + 4 * i + j, j) for j in range(4)]) for i in range(4)]),
    "jfet_channel": ([(0, [(1, 0), (2, 1)])], []),
    "bjt_currents": ([(0, [(2, 0), (3, 1)]), (1, [(4, 0), (5, 1)])], []),
    "bjt_base_charge": ([], [(0, [(1, 0), (2, 1)])]),
}


def settled(kcl: Any, step: Any) -> Any:
    """Whether Newton is done. A small residual alone is not enough: 1e-11 A into 100 kohm is still 1 uV."""
    return ((kcl < 1e-11) & (step < 1e-10)) | ((kcl < 1e-9) & (step < 1e-12))


class Use(NamedTuple):
    """One device's use of a law: polarity, control voltages as (from, to), parameters, and where each output goes."""
    pol: float
    volts: list[tuple[int, int]]
    params: tuple[float, ...]
    ends: list[tuple[int, int]]       # (r1, r2) of each current, then of each charge
    charges: list[int]                # which charge each charge output adds to


class Junction(NamedTuple):
    """A junction whose voltage Newton may only move so far at once."""
    a: int
    b: int
    pol: float
    ut: float
    crit: float
    bv: float                         # 0 without breakdown
    crit_bv: float


class State:
    """What a solution holds: the charges, and what the next time step needs to know about them."""

    def __init__(self, eq: "Equations", xp: np.ndarray, vals: np.ndarray, q: np.ndarray, current: np.ndarray, meyer: tuple[np.ndarray, np.ndarray]):
        self.eq, self.xp, self.vals, self.q, self.current, self.meyer = eq, xp, vals, q, current, meyer

    @property
    def rate(self) -> np.ndarray:
        """dq/dt, or dphi/dt for an inductor: the voltage across it."""
        eq, out = self.eq, self.current.copy()
        if len(eq.coil):
            out[eq.coil] = self.xp[eq.coil_a] - self.xp[eq.coil_b]
        return out

    @functools.cached_property
    def curved(self) -> tuple[np.ndarray, np.ndarray]:
        """Of each charge that is not a plain capacitor's: its capacitances added up, and the size of its voltage."""
        eq = self.eq
        total = eq.fixed_cap + np.bincount(eq.cap_charge, np.abs(self.vals[eq.cap_out]), eq.n_charges)
        return total[eq.curved], np.abs(self.xp[eq.curved_a] - self.xp[eq.curved_b])


class Equations:
    def __init__(self, ckt: Any):
        self.ckt, self.dim = ckt, ckt.dim
        n = self.dim
        self.flows: list[tuple[int, int, int, int, float]] = []       # r1, r2, c1, c2, g
        self.stores: list[tuple[int, int, int, float]] = []           # charge, c1, c2, capacitance (or inductance)
        self.charge_ends: list[tuple[int, int]] = []                  # r1, r2 of each charge's current
        self.charge_of: dict[str, int] = {}
        self.uses: dict[tuple[str, bool], list[Use]] = {}
        self.meyers: list[tuple[Use, int]] = []                       # with the first of its three charges
        self.junctions: list[Junction] = []
        self.switches: list[tuple[int, Any]] = []
        self.sources = [el for el in ckt.deck.elements if el.kind in "VI"]
        self.exprs = [el for el in ckt.deck.elements if el.kind == "B"]
        curved: list[tuple[int, int, int]] = []
        coils: list[tuple[int, int, int]] = []
        self._curved, self._coils = curved, coils
        for i in ckt.leaky:
            self.flows.append((i, n, i, n, ckt.gmin))
        for el in ckt.deck.elements:
            self._add(el)
        for k_el in ckt.couplings:
            l1, l2 = ckt.elem_by_name[k_el.ref], ckt.elem_by_name[k_el.ref2]
            mutual = k_el.val * math.sqrt(max(0.0, ckt._value(l1) * ckt._value(l2)))
            for one, other in ((l1, l2), (l2, l1)):
                self.stores.append((self.charge_of[one.name], ckt.branch_idx[other.name], n, mutual))
        self._compile()

    # ---- what each element contributes ----

    def _at(self, node: str) -> int:
        return self.ckt.node_idx.get(node, self.dim)

    def _charge(self, name: str, r1: int, r2: int, curved: bool = False) -> int:
        k = len(self.charge_ends)
        self.charge_ends.append((r1, r2))
        self.charge_of[name] = k
        if curved:
            self._curved.append((k, r1, r2))
        return k

    def _capacitor(self, name: str, a: int, b: int, c: float, curved: bool = False) -> None:
        if c > 0.0:
            self.stores.append((self._charge(name, a, b, curved), a, b, c))

    def _use(self, law: str, pol: float, volts: list, params: tuple, ends: list, charges: list[int] = [], stores: bool = True) -> None:
        self.uses.setdefault((law, stores), []).append(Use(pol, volts, tuple(params), ends, charges))

    def _junction(self, a: int, b: int, pol: float, Is: float, ut: float, bv: float = 0.0, ibv: float = 0.0) -> None:
        crit = lambda i: ut * math.log(ut / (math.sqrt(2.0) * max(1e-30, i)))
        self.junctions.append(Junction(a, b, pol, ut, crit(Is), bv, crit(ibv) if bv else 0.0))

    def _add(self, el: Any) -> None:
        ckt, n, k, gmin = self.ckt, self.dim, el.kind, self.ckt.gmin
        at = [self._at(m) for m in el.nodes]
        a, b = at[:2] if len(at) > 1 else (n, n)
        bi = ckt.branch_idx.get(el.name, n)
        flow = lambda *f: self.flows.append(f)
        if bi != n:                                      # its current, and the voltage across it in its own row
            flow(a, b, bi, n, 1.0)
            flow(bi, n, a, b, 1.0)
        if k == "R":
            flow(a, b, a, b, 1.0 / cards.ohms(ckt._value(el)))
        elif k == "S":
            self.switches.append((len(self.flows), el))
            flow(a, b, a, b, 0.0)
        elif k == "E":
            flow(bi, n, at[2], at[3], -el.val)
        elif k == "G":
            flow(a, b, at[2], at[3], el.val)
        elif k == "F":
            flow(a, b, ckt.branch_idx[el.ref], n, el.val)
        elif k == "H":
            flow(bi, n, ckt.branch_idx[el.ref], n, -el.val)
        elif k == "C":
            self._capacitor(el.name, a, b, ckt._value(el))
        elif k == "L":
            q = self._charge(el.name, n, bi)
            self.stores.append((q, bi, n, ckt._value(el)))
            self._coils.append((q, a, b))
        elif k == "D":
            p = ckt._diode(el)
            Is, ut, bv, ibv, has_bv = p.junction
            self._junction(a, b, 1.0, Is, ut, bv if has_bv > 0.5 else 0.0, ibv)
            charges = [self._charge(el.name, a, b, True)] if p.charged else []
            self._use("diode_all", 1.0, [(a, b)], (*p.junction, gmin, *p.rest), [(a, b)] * (1 + len(charges)), charges, p.charged)
        elif k == "M":
            self._add_mos(el, *at)
        elif k == "J":
            pol, channel, (Is, ut, cgs, cgd, pb) = ckt._jfet(el)
            d, g, s = at
            self._use("jfet_channel", pol, [(g, s), (d, s)], (*channel, 0.0), [(d, s)])
            for tag, m, cj in (("gs", s, cgs), ("gd", d, cgd)):
                self._junction(g, m, pol, Is, ut)
                self._use("diode_iv", pol, [(g, m)], (Is, ut, *NO_BREAKDOWN, gmin), [(g, m)])
                if cj > 0.0:
                    self._use("diode_qc", pol, [(g, m)], (Is, ut, 0.0, cj, pb, 0.5), [(g, m)], [self._charge(f"{el.name}:{tag}", g, m, True)])
        elif k == "Q":
            self._add_bjt(el, *at)

    def _add_mos(self, el: Any, d: int, g: int, s: int, b: int) -> None:
        ckt, n = self.ckt, self.dim
        pol, ekv, channel, charge, cgs, cgd, cgb, bulk = ckt._mos_params(el)
        absolute, relative = [(m, n) for m in (g, d, s, b)], [(g, s), (d, s), (b, s)]
        self._use("ekv_channel" if ekv else "mos_channel", pol, absolute if ekv else relative, channel, [(d, s)])
        for tag, m, (Is, ut, bottom, pb, mj, side, mjsw) in zip(("bd", "bs"), (d, s), bulk):
            if m == b:                                   # both ends on one node: nothing flows
                continue
            if Is > 0.0:
                self._junction(b, m, pol, Is, ut)
            self._use("diode_iv", pol, [(b, m)], (Is, ut, *NO_BREAKDOWN, ckt.gmin), [(b, m)])      # as in SPICE, with gmin across each
            parts = [(cj, mm) for cj, mm in ((bottom, mj), (side, mjsw)) if cj > 0.0]
            if parts:
                q = self._charge(f"{el.name}:{tag}", b, m, True)
                for cj, mm in parts:
                    self._use("diode_qc", pol, [(b, m)], (0.0, 1.0, 0.0, cj, pb, mm), [(b, m)], [q])
        if charge and ekv:
            self._use("ekv_charge", pol, absolute, charge, absolute, [self._charge(f"{el.name}:q{t}", m, n, True) for t, (m, _) in zip("gdsb", absolute)])
        elif charge:
            ends = [(g, s), (g, d), (g, b)]
            first = [self._charge(f"{el.name}:{t}", *e, True) for t, e in zip(("mgs", "mgd", "mgb"), ends)][0]
            self.meyers.append((Use(pol, relative, charge, ends, []), first))
        for tag, m, c in (("gs", s, cgs), ("gd", d, cgd), ("gb", b, cgb)):
            self._capacitor(f"{el.name}:{tag}", g, m, c)

    def _add_bjt(self, el: Any, c: int, b: int, e: int, *more: int) -> None:
        ckt, n = self.ckt, self.dim
        p = ckt._bjt(el)
        Is, ut_be, ut_bc, *_ = p.currents
        self._junction(b, e, p.pol, Is, ut_be)
        self._junction(b, c, p.pol, Is, ut_bc)
        both = [(b, e), (b, c)]
        self._use("bjt_currents", p.pol, both, (*p.currents, ckt.gmin), [(c, e), (b, e)])
        sub, body = more[0] if more else n, b if p.lateral else c
        self.flows.append((sub, body, sub, body, ckt.gmin))
        if p.base_charge:
            self._use("bjt_base_charge", p.pol, both, p.base_charge, [(b, e)], [self._charge(f"{el.name}:be", b, e, True)])
        for tag, m1, m2, a in (("bc", b, c, p.collector_charge), ("bx", more[1] if len(more) > 1 else b, c, p.outer), ("cs", sub, body, p.substrate)):
            if a and tag == "cs" and a[5] == 0.0:        # MJS = 0: a plain capacitor
                self._capacitor(f"{el.name}:{tag}", m1, m2, a[3], True)
            elif a:
                pol = -p.pol if tag == "cs" and p.lateral else p.pol
                self._use("diode_qc", pol, [(m1, m2)], a, [(m1, m2)], [self._charge(f"{el.name}:{tag}", m1, m2, True)])

    # ---- the same as index arrays ----

    def _compile(self) -> None:
        self._newton: Any = None
        n, ints = self.dim, lambda rows, width: np.array(rows, dtype=np.intp).reshape(-1, width).T
        self.n_charges = nq = len(self.charge_ends)
        r1, r2, self.c1, self.c2 = ints([f[:4] for f in self.flows], 4)
        self.g = np.array([f[4] for f in self.flows])
        self.into = self._incidence(r1, r2)              # row by flow: +1 where it enters, -1 where it leaves
        self.across = self._incidence(self.c1, self.c2)
        self.q_into = self._incidence(*ints(self.charge_ends, 2))
        self.s_charge, self.s1, self.s2 = ints([s[:3] for s in self.stores], 3)
        self.store = np.array([s[3] for s in self.stores])
        self.C_fixed = (self.q_into[:, self.s_charge] * self.store) @ self._incidence(self.s1, self.s2).T
        self.closed: Any = None
        self.coil, self.coil_a, self.coil_b = ints(self._coils, 3)
        self.curved, self.curved_a, self.curved_b = ints(self._curved, 3)
        self.fixed_cap = np.bincount(self.s_charge, self.store, nq)

        # Every output of every law lies in one vector: a law's outputs start at `base`, one row per device.
        self.batches, base = [], 0
        amps, slopes, q_out, q_sign, q_charge, caps, self.cap_charge, self.cap_out = [], [], [], [], [], [], [], []
        # An output o with slopes by (c1, c2) flows from r1 to r2: at most four places in the Jacobian.
        def corners(o: int, ends: tuple[int, int], volt: tuple[int, int]) -> list[tuple[int, int, float]]:
            return [(row * n + col, o, si * sj) for row, si in zip(ends, (1.0, -1.0)) for col, sj in zip(volt, (1.0, -1.0)) if row < n and col < n]

        for (law, stores), uses in self.uses.items():
            currents, charges = LAWS[law]
            width = self.ckt.fns.width(law)
            self.batches.append(self._batch(law, uses))
            for i, u in enumerate(uses):
                o = base + i * width
                for (out, by), ends in zip(currents, u.ends):
                    amps += [(row, o + out, u.pol * s) for row, s in zip(ends, (1.0, -1.0)) if row < n]
                    for slope, volt in by:
                        slopes += corners(o + slope, ends, u.volts[volt])
                for (out, by), ends, q in zip(charges if stores else [], u.ends[len(currents):], u.charges):
                    q_out.append(o + out); q_sign.append(u.pol); q_charge.append(q)
                    for slope, volt in by:
                        caps += corners(o + slope, ends, u.volts[volt])
                        self.cap_charge.append(q); self.cap_out.append(o + slope)
            base += len(uses) * width
        self.meyer = self._batch("mos_meyer", [u for u, _ in self.meyers]) if self.meyers else None
        self.m_charge = np.array([first + j for _, first in self.meyers for j in range(3)], dtype=np.intp)
        self.m_a, self.m_b = ints([e for u, _ in self.meyers for e in u.ends], 2)
        for i, (u, first) in enumerate(self.meyers):     # their capacitances follow the laws' outputs
            for j, ends in enumerate(u.ends):
                caps += corners(base + 3 * i + j, ends, ends)
                self.cap_charge.append(first + j); self.cap_out.append(base + 3 * i + j)
        split = lambda rows: (np.array([r[0] for r in rows], dtype=np.intp), np.array([r[1] for r in rows], dtype=np.intp), np.array([r[2] for r in rows]))
        self.amps, self.slopes, self.caps = split(amps), split(slopes), split(caps)
        self.both = [np.concatenate(pair) for pair in zip(self.slopes, self.caps)]        # the slopes, then the capacitances
        self.ag0: float | None = None
        self.q_out, self.q_sign, self.q_charge = np.array(q_out, dtype=np.intp), np.array(q_sign), np.array(q_charge, dtype=np.intp)
        self.cap_charge, self.cap_out = np.array(self.cap_charge, dtype=np.intp), np.array(self.cap_out, dtype=np.intp)
        self.j_a, self.j_b = ints([j[:2] for j in self.junctions], 2)
        self.j_far = np.array([2.0 * j.ut for j in self.junctions])

    def _incidence(self, plus: np.ndarray, minus: np.ndarray) -> np.ndarray:
        M, k = np.zeros((self.dim + 1, len(plus))), np.arange(len(plus))
        M[plus, k] += 1.0
        M[minus, k] -= 1.0
        return M[:-1]

    def _batch(self, law: str, uses: list[Use]) -> tuple:
        """The arguments of a law for all its devices. The number of rows is a power of two: each size is compiled once."""
        volts = np.array([u.volts for u in uses], dtype=np.intp)
        args = np.zeros((1 << (len(uses) - 1).bit_length(), volts.shape[1] + len(uses[0].params)))
        args[:len(uses), volts.shape[1]:] = [u.params for u in uses]
        args[len(uses):] = args[0]
        return self.ckt.fns.batched(law), args, volts[..., 0], volts[..., 1], np.array([[u.pol] for u in uses]), len(uses), volts.shape[1]

    @staticmethod
    def _evaluate(batch: tuple, xp: np.ndarray) -> np.ndarray:
        fn, args, a, b, pol, count, width = batch
        args[:count, :width] = pol * (xp[a] - xp[b])
        return fn(args)[:count].ravel()

    # ---- evaluation ----

    def _switch(self) -> None:
        closed = dict(self.ckt.closed)
        if closed != self.closed:
            for i, el in self.switches:
                self.g[i] = self.ckt._switch_g(el)
            self.G_fixed = (self.into * self.g) @ self.across.T
            self.closed, self.ag0 = closed, None

    def _step(self, ag0: float) -> None:
        """What stays the same in the Jacobian while a time step's Newton iterates: charges count ag0 times."""
        if ag0 != self.ag0:
            self.ag0 = ag0
            self.J_fixed = self.G_fixed + ag0 * self.C_fixed
            self.weight = np.concatenate([self.slopes[2], ag0 * self.caps[2]])

    def drive(self, t: float | None, overrides: dict[str, float] | None) -> np.ndarray:
        """What the independent sources put into each row, for evaluate(): it stays the same while Newton iterates."""
        out = np.zeros(self.dim + 1)
        for el in self.sources:
            v = overrides[el.name] if overrides and el.name in overrides else el.wave.eval_at(t) if t is not None and el.wave else el.dc
            if el.kind == "V":
                out[self.ckt.branch_idx[el.name]] -= v
            else:
                out[self._at(el.nodes[0])] += v
                out[self._at(el.nodes[1])] -= v
        return out[:-1]

    def evaluate(self, x: np.ndarray, drive: np.ndarray, t: float | None = None, tran: dict[str, Any] | None = None,
                 held: dict[str, float] | None = None) -> tuple[np.ndarray, np.ndarray, State | None]:
        """f, its Jacobian, and in .tran the charges."""
        n, ckt = self.dim, self.ckt
        self._switch()
        xp = np.zeros(n + 1)
        xp[:n] = x
        f = self.into @ (self.g * (xp[self.c1] - xp[self.c2]))
        f += drive
        vals = self._laws(xp)
        if len(vals):
            row, out, sign = self.amps
            f += np.bincount(row, sign * vals[out], n)
        state = None
        if tran is not None:
            self._step(tran["ag0"])
            vals, q, meyer = self._charges(xp, vals, tran["state"])
            current = tran["ag0"] * q
            current += tran["hist"]
            f += self.q_into @ current
            state = State(self, xp, vals, q, current, meyer)
            J, (place, out, _), sign = self.J_fixed, self.both, self.weight
        else:
            if t is not None:                            # only .tran reads the charges
                more, q, meyer = self._charges(xp, vals, None)
                state = State(self, xp, more, q, np.zeros(self.n_charges), meyer)
            J, (place, out, sign) = self.G_fixed, self.slopes
        J = J + np.bincount(place, sign * vals[out], n * n).reshape(n, n) if len(place) else J.copy()

        if ckt.shunt:
            i = np.arange(ckt.n_nodes)
            f[i] += ckt.shunt * x[i]
            J[i, i] += ckt.shunt
        if held:
            for i, v in ((ckt.node_idx[name], v) for name, v in held.items() if name in ckt.node_idx):
                f[i] += 1e6 * (x[i] - v)
                J[i, i] += 1e6
        for el in self.exprs:
            self._stamp_expr(el, x, t, f, J)
        return f, J, state

    def _laws(self, xp: np.ndarray) -> np.ndarray:
        """Every output of every law."""
        outs = [self._evaluate(b, xp) for b in self.batches]
        return outs[0] if len(outs) == 1 else np.concatenate(outs) if outs else np.zeros(0)

    def _charges(self, xp: np.ndarray, vals: np.ndarray, before: State | None) -> tuple[np.ndarray, np.ndarray, tuple]:
        q = np.zeros(self.n_charges)                     # bincount of nothing would be whole numbers
        q += np.bincount(self.s_charge, self.store * (xp[self.s1] - xp[self.s2]), self.n_charges)
        if len(self.q_out):
            q += np.bincount(self.q_charge, self.q_sign * vals[self.q_out], self.n_charges)
        if self.meyer is None:
            return vals, q, ()
        # Not a charge of the voltages: as in SPICE, each step adds the mean capacitance times the change in voltage.
        v, c = xp[self.m_a] - xp[self.m_b], self._evaluate(self.meyer, xp)
        if before is None:
            mean, q[self.m_charge] = c, c * v
        else:
            v0, c0 = before.meyer
            mean = 0.5 * (c + c0)
            q[self.m_charge] = before.q[self.m_charge] + mean * (v - v0)
        return np.concatenate([vals, mean]), q, (v, c)

    def capacitance(self, x: np.ndarray) -> np.ndarray:
        """How the rows' charges change with the unknowns: C of (G + j w C) x = b."""
        xp = np.append(x, 0.0)
        vals, n, (place, out, sign) = self._charges(xp, self._laws(xp), None)[0], self.dim, self.caps
        return self.C_fixed + np.bincount(place, sign * vals[out], n * n).reshape(n, n)

    # ---- a whole Newton solve of one time step, compiled ----

    def newton(self, x: np.ndarray, drive: np.ndarray, tran: dict[str, Any], iters: int) -> tuple[np.ndarray, State, float, int] | None:
        """What evaluate(), a linear solve and x + dx come to when repeated until settled(), in one call.

        None if that does not settle, or if limit() would have a say: then the loop in ospice.py has to do it.
        It takes a third of the time, but each circuit is compiled for itself (0.3 s): for long transients only.
        """
        if self.exprs:
            return None
        self._switch()
        if self._newton is None:
            self._newton = jax.jit(self._trace_newton)
        was = tran["state"]
        with jax.enable_x64(True):
            out = np.asarray(self._newton(x, drive, tran["ag0"], tran["hist"], self.g, self.G_fixed, was.q, was.meyer, iters))
        n, nq = self.dim, self.n_charges
        kcl, it, ok = out[-3:].tolist()
        if not ok:
            return None
        x, q, current, rest = out[:n], out[n:n + nq], out[n + nq:n + 2 * nq], out[n + 2 * nq:-3]
        meyer = ()
        if self.meyer is not None:
            m = len(self.m_charge)
            rest, meyer = rest[:-2 * m], (rest[-2 * m:-m], rest[-m:])
        return x, State(self, np.append(x, 0.0), rest, q, current, meyer), kcl, int(it)

    def _trace_newton(self, x: Any, drive: Any, ag0: Any, hist: Any, g: Any, G_fixed: Any, q0: Any, meyer0: Any, iters: Any) -> Any:
        n = self.dim
        J_fixed = G_fixed + ag0 * self.C_fixed
        place, source, _ = self.both
        weight = jnp.concatenate([self.slopes[2], ag0 * self.caps[2]])

        def law(name: str, batch: tuple, xp: Any) -> Any:
            _, args, a, b, pol, count, width = batch
            return jax.vmap(self.ckt.fns.traced(name))(jnp.concatenate([pol * (xp[a] - xp[b]), args[:count, width:]], axis=1)).ravel()

        def once(x: Any) -> tuple[Any, Any, Any]:
            xp = jnp.append(x, 0.0)
            vals = jnp.concatenate([law(name, b, xp) for (name, _), b in zip(self.uses, self.batches)]) if self.batches else jnp.zeros(0)
            row, out, sign = self.amps
            f = (self.into @ (g * (xp[self.c1] - xp[self.c2])) + drive).at[row].add(sign * vals[out])
            q = jnp.zeros(self.n_charges).at[self.s_charge].add(self.store * (xp[self.s1] - xp[self.s2]))
            q = q.at[self.q_charge].add(self.q_sign * vals[self.q_out])
            more = []
            if self.meyer is not None:                   # as in _charges()
                (v0, c0), v, c = meyer0, xp[self.m_a] - xp[self.m_b], law("mos_meyer", self.meyer, xp)
                mean = 0.5 * (c + c0)
                q = q.at[self.m_charge].set(q0[self.m_charge] + mean * (v - v0))
                vals, more = jnp.concatenate([vals, mean]), [v, c]
            current = ag0 * q + hist
            J = J_fixed + jnp.zeros(n * n).at[place].add(weight * vals[source]).reshape(n, n)
            return f + self.q_into @ current, J, jnp.concatenate([q, current, vals, *more])

        def body(s: tuple) -> tuple:
            x, it, *_ = s
            f, J, held = once(x)
            dx = jnp.linalg.solve(J, -f)
            kcl, d = jnp.abs(f).max(), jnp.append(dx, 0.0)
            ok = settled(kcl, jnp.abs(dx).max())
            near = jnp.all(jnp.abs(d[self.j_a] - d[self.j_b]) <= self.j_far) & jnp.all(jnp.isfinite(dx))
            return jnp.where(ok, x, x + dx), it + 1, ok, near, kcl, held

        start = (x, 0, False, True, 0.0, jnp.zeros(jax.eval_shape(once, x)[2].shape))
        x, it, ok, _, kcl, held = jax.lax.while_loop(lambda s: ~s[2] & s[3] & (s[1] < iters), body, start)
        return jnp.concatenate([x, held, jnp.array([kcl, it, ok])])

    def _stamp_expr(self, el: Any, x: np.ndarray, t: float | None, f: np.ndarray, J: np.ndarray) -> None:
        val, slopes = self.ckt._expr(el, x, t)
        rows = [(self.ckt.branch_idx[el.name], -1.0)] if el.ref == "v" else [(self._at(el.nodes[0]), 1.0), (self._at(el.nodes[1]), -1.0)]
        for row, sign in rows:
            if row < self.dim:
                f[row] += sign * val
                for col, g in slopes.items():
                    J[row, col] += sign * g

    # ---- whether the equations have one solution ----

    def stamps(self, x: np.ndarray, t: float | None = None, tran: dict[str, Any] | None = None, held: dict[str, float] | None = None) -> tuple[np.ndarray, ...]:
        """The Jacobian at x taken apart: r1, r2, c1, c2, g of every flow g * (x[c1] - x[c2]) from row r1 to row r2.

        A sum of conductances forgets a small one beside a large one, and the terms that cancelled in it. These have it all.
        """
        n, ckt, ag0 = self.dim, self.ckt, tran["ag0"] if tran else 0.0
        self._switch()
        xp = np.append(x, 0.0)
        out = [(r1, r2, c1, c2, g) for (r1, r2, c1, c2, _), g in zip(self.flows, self.g)]
        vals = self._charges(xp, self._laws(xp), tran["state"])[0] if tran else self._laws(xp)

        def law(ends: tuple[int, int], slopes: list[tuple[int, int, float]]) -> None:
            """Slopes by voltages to ground that add up to about nothing are slopes by the voltages between those nodes."""
            c0 = slopes[-1][0]
            if len(slopes) > 1 and all(c2 == n and (c1 < ckt.n_nodes or c1 == n) for c1, c2, _ in slopes):
                slopes = [*((c1, c0, g) for c1, _, g in slopes[:-1]), (c0, n, math.fsum(g for *_, g in slopes))]
            out.extend((*ends, c1, c2, g) for c1, c2, g in slopes)

        base = 0
        for (name, stores), uses in self.uses.items():
            currents, charges = LAWS[name]
            width = ckt.fns.width(name)
            for i, u in enumerate(uses):
                at = base + i * width
                for (_, by), ends in zip(currents, u.ends):
                    law(ends, [(*u.volts[k], vals[at + o]) for o, k in by])
                if tran and stores:
                    for (_, by), ends in zip(charges, u.ends[len(currents):]):
                        law(ends, [(*u.volts[k], ag0 * vals[at + o]) for o, k in by])
            base += len(uses) * width
        if tran:
            out += [(*self.charge_ends[q], c1, c2, ag0 * c) for q, c1, c2, c in self.stores]
            out += [(a, b, a, b, ag0 * c) for a, b, c in zip(self.m_a, self.m_b, vals[base:])]
        for el in self.exprs:
            slopes = [(c, n, g) for c, g in ckt._expr(el, x, t)[1].items()]
            if slopes and el.ref == "v":
                law((ckt.branch_idx[el.name], n), [(c, m, -g) for c, m, g in slopes])
            elif slopes:
                law((self._at(el.nodes[0]), self._at(el.nodes[1])), slopes)
        out += [(ckt.node_idx[m], n, ckt.node_idx[m], n, 1e6) for m in held or {} if m in ckt.node_idx]
        r1, r2, c1, c2 = np.array([f[:4] for f in out], dtype=np.intp).reshape(-1, 4).T
        return r1, r2, c1, c2, np.array([f[4] for f in out], dtype=np.float64)

    def singular(self, x: np.ndarray, t: float | None = None, tran: dict[str, Any] | None = None, held: dict[str, float] | None = None) -> bool:
        """Whether the Jacobian at x is singular but for rounding; singular() in sparse.mjs is the same.

        A few solves clear nearly every circuit. Elimination clears those with a pivot that rounding could not have made,
        worked out again from the stamps, since in the matrix a node that only GMIN holds can look like nothing. What is left
        is settled with 120 digits. Where a part of the circuit has no single solution but is at zero in x, nothing drives it,
        and rounding has made nothing up.
        """
        n, eps = self.dim, np.finfo(float).eps
        r1, r2, c1, c2, g = self.stamps(x, t, tran, held)
        J, size = np.zeros((n + 1, n + 1)), np.zeros((n + 1, n + 1))
        for row, col, sign in ((r1, c1, 1.0), (r1, c2, -1.0), (r2, c1, -1.0), (r2, c2, 1.0)):
            np.add.at(J, (row, col), sign * g)
            np.add.at(size, (row, col), abs(g))
        J, size = J[:n, :n], size[:n, :n]
        if not n or not np.isfinite(J).all():
            return False
        # A matrix this many roundings away from a singular one has max |inverse(J)| . size >= 1 / eps: a few solves show that.
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            lu, most, sign = scipy.linalg.lu_factor(J), np.ones(n), np.where(np.arange(n) % 3 % 2, -1.0, 1.0)
            for _ in range(4):
                most = abs(scipy.linalg.lu_solve(lu, sign * (size @ most), check_finite=False))
                grown = most.max()
                if not grown * DOUBTFUL * eps < 1.0:
                    break
                most /= grown
            else:
                return False

        # Elimination with the largest entry left as the pivot. Row i of A is the rows of J combined as L[i] says,
        # and an entry of A may be wrong by a few eps times that of size.
        A, L, rows, cols = J, np.eye(n, n + 1), [], []
        left, open_ = np.arange(n), np.arange(n)
        while len(left):
            block = abs(A[np.ix_(left, open_)])
            sure = np.where(block > DOUBTFUL * eps * size[np.ix_(left, open_)], block, 0.0)
            if not sure.any():
                V = np.zeros((n + 1, len(open_)))
                V[open_, np.arange(len(open_))] = 1.0
                if cols:
                    V[cols] = scipy.linalg.solve_triangular(A[np.ix_(rows, cols)], -A[np.ix_(rows, open_)])
                shut = ~block.any(axis=0) & ~V[:self.ckt.n_nodes].any(axis=0)
                if shut.any():                           # a loop of sources and inductors: only the current around it is open
                    open_ = open_[~shut]
                    if not len(open_):
                        return False
                    continue
                W, dv = L[left][:, r1] - L[left][:, r2], V[c1] - V[c2]
                pivot, terms = W @ (g[:, None] * dv), abs(W) @ (abs(g)[:, None] * abs(dv))
                sure = np.where(abs(pivot) > LOST * eps * terms, abs(pivot), 0.0)
                if not sure.any():
                    sized = abs(V[:-1])
                    volts = sized[:self.ckt.n_nodes]
                    sized = np.where(volts.any(axis=0), np.pad(volts, ((0, n - len(volts)), (0, 0))), sized)
                    driven = ((sized > 1e-9 * sized.max(axis=0)) & (abs(x) > 1e-9)[:, None]).any()
                    return bool(driven) and self._one_rounding_away(r1, r2, c1, c2, g, n - len(cols) - len(open_))
                A[np.ix_(left, open_)], size[np.ix_(left, open_)] = np.where(sure > 0.0, pivot, 0.0), 0.0
            i, j = np.unravel_index(sure.argmax(), sure.shape)
            p, k = left[i], open_[j]
            left, open_ = np.delete(left, i), np.delete(open_, j)
            rows.append(p)
            cols.append(k)
            m = A[left, k] / A[p, k]
            size[left] += np.outer(abs(m), size[p]) + np.outer(size[left, k] / abs(A[p, k]), abs(A[p]))
            A[left] -= np.outer(m, A[p])
            L[left] -= np.outer(m, L[p])
        return False

    def _one_rounding_away(self, r1: np.ndarray, r2: np.ndarray, c1: np.ndarray, c2: np.ndarray, g: np.ndarray, loops: int) -> bool:
        """Whether errors of ROUNDINGS * eps in the values g could make the matrix singular: the sum of |g * d log(det) / dg| tells.

        Worked out with 120 digits, since no pivot can be trusted here. Loops of sources leave that many unknowns open.
        """
        n, rows = self.dim, self.ckt.n_nodes
        inexact = ~((g == np.round(g)) & ((r1 >= rows) & (r1 < n) | (c1 >= rows) & (c1 < n)))      # a source's 1 or gain of 2 has no rounding
        with decimal.localcontext(decimal.Context(prec=120, Emin=-10**6, Emax=10**6)):
            zero, tiny = decimal.Decimal(0), decimal.Decimal("1e-90")
            stamps = [(*f, decimal.Decimal(v), e) for *f, v, e in zip(r1.tolist(), r2.tolist(), c1.tolist(), c2.tolist(), g.tolist(), inexact.tolist())]
            A: list[dict[int, decimal.Decimal]] = [{} for _ in range(n + 1)]          # sparse rows; column n + 1 + r is column r of the identity

            def add(row: dict[int, decimal.Decimal], c: int, v: decimal.Decimal) -> None:
                old = row.get(c, zero)
                new = old + v
                if abs(new) > tiny * max(abs(old), abs(v)):
                    row[c] = new
                else:
                    row.pop(c, None)
            for a, b, c, d, v, e in stamps:
                for r, w in ((a, v), (b, -v)):
                    add(A[r], c, w)
                    add(A[r], d, -w)
                    if e:
                        A[r][n + 1 + r] = decimal.Decimal(1)
            for row in A:
                row.pop(n, None)
            left, done = set(range(n)), {}
            while left:
                count: dict[int, int] = {}
                for r in left:
                    for c in A[r]:
                        count[c] = count.get(c, 0) + 1
                fill = [((count[c] - 1) * len(A[r]), r, c) for r in left for c in A[r] if c < n]
                if not fill:
                    break
                _, r, c = min(fill)
                left.remove(r)
                done[c] = r
                for q in range(n):
                    if q != r and c in A[q]:
                        m = A[q].pop(c) / A[r][c]
                        for k, v in A[r].items():
                            if k != c:
                                add(A[q], k, -m * v)
            if len(left) > loops:
                return True
            X = lambda c, r: A[done[c]].get(n + 1 + r, zero) / A[done[c]][c] if c in done and r < n else zero
            total = sum((abs(v * (X(c, a) - X(c, b) - X(d, a) + X(d, b))) for a, b, c, d, v, e in stamps if e), zero)
            return total * decimal.Decimal(ROUNDINGS * np.finfo(float).eps) >= 1

    def limit(self, x: np.ndarray, dx: np.ndarray, pnjlim: Any) -> np.ndarray:
        """x + dx, or less of dx where it would take a junction too far, as SPICE's pnjlim has it."""
        if not self.junctions:
            return x + dx
        d = np.zeros(self.dim + 1)
        d[:-1] = dx
        far = (abs(d[self.j_a] - d[self.j_b]) > self.j_far).nonzero()[0]
        if not len(far):
            return x + dx
        scale, old = 1.0, np.append(x, 0.0)
        new = old + d
        for a, b, pol, ut, crit, bv, crit_bv in (self.junctions[i] for i in far):
            v0, v1 = pol * float(old[a] - old[b]), pol * float(new[a] - new[b])
            lim = pnjlim(v1, v0, ut, crit)
            if bv and -v1 - bv > 0.0:                    # past breakdown it conducts the other way
                lim = -(pnjlim(-v1 - bv, -v0 - bv, ut, crit_bv) + bv)
            if abs(v1 - v0) > 1e-12:
                scale = min(scale, abs(lim - v0) / abs(v1 - v0))
        return x + max(1e-9, scale) * dx
