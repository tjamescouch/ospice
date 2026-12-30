"""What a .model card and an element line come to at the element's temperature: the numbers sel/devices.sel takes.

Defaults and temperature laws are SPICE's, as ngspice has them. A parameter that ngspice acts on and ospice does not
is refused here, never dropped: a deck either means what it says or does not run. viewer/models.mjs is the same in
JavaScript.
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple

BOLTZMANN_K = 1.380649e-23
Q_ELEM = 1.602176634e-19
ZERO_C = 273.15
T_REF = 300.15               # where SPICE's built-in constants hold
EKV_LEVEL = 44.0             # .model LEVEL that selects the EKV-style MOSFET; 1 is Shichman-Hodges, and there are no others
EPS_OX = 3.9 * 8.854214871e-12  # SPICE's value, 3e-6 above the physical one
EPS_SI = 11.7 * 8.854214871e-12

# What each kind of model reads.
READ: dict[str, list[str]] = {
    "d": "is n rs bv ibv ikf isr nr cjo cj0 vj pb m mj tt eg xti kf af".split(),
    "q": ("is bf br nf nr vaf va var vb ikf ik ikr ise ne isc nc rb rbm rc re cje vje mje cjc vjc mjc xcjc cjs ccs vjs mjs subs "
          "tf tr xtf vtf itf eg xti xtb kf af").split(),
    "m": ("level vto vt0 kp gamma phi lambda eta ucrit cox tox uo nsub w l ld rd rs rsh is js cbd cbs cj cjsw pb mj mjsw "
          "cgs cgd cgso cgdo cgbo kf af nlev").split(),
    "j": "vto vt0 beta lambda is pb cgs cgd rd rs kf af".split(),
    "sw": "vt vh ron roff".split(), "csw": "it ih ron roff".split(),
}
# Other spellings that ngspice takes for the same parameter.
ALIASES: dict[str, dict[str, str]] = {
    "d": {"cj": "cjo", "ik": "ikf", "vb": "bv", "vrb": "bv", "var": "bv", "ib": "ibv", "isw": "jsw", "nz": "nbv", "tref": "tnom"},
    "q": {"pe": "vje", "me": "mje", "pc": "vjc", "mc": "mjc", "csub": "cjs", "ps": "vjs", "ms": "mjs", "tref": "tnom"},
    "m": {"u0": "uo"}, "j": {}, "sw": {}, "csw": {},
}
# Parameters that ngspice acts on and these models do not have. A value listed beside one is its default, which is harmless.
REFUSED: dict[str, dict[str, float | None]] = {
    "d": {"fc": 0.5, "fcs": 0.5, "nbv": None, "jsw": 0.0, "js": None, "cjp": 0.0, "cjsw": 0.0, "ns": None, "ikr": 0.0, "ikp": 0.0, "tnom": None,
          "area": 1.0, "gap1": 7.02e-4, "gap2": 1108.0, "vp": 0.0, "level": 1.0,
          **dict.fromkeys(("trs trs1 trs2 tm1 tm2 ttt1 ttt2 tcv tbv1 tlev tlevc cta ctc ctp tpb tvj tphp jtun jtunsw rsw pj rth0").split(), 0.0)},
    "q": {"fc": 0.5, "nkf": 0.5, "nk": 0.5, "tnom": None, "level": 1.0, "ibe": None, "ibc": None, "c2": None, "c4": None, "ns": 1.0,
          **dict.fromkeys(("irb ptf rco tlev tlevc iss quasimod ctc cte cts tvjc tvje tvjs trb trc tre").split(), 0.0),
          **{f"t{k}{i}": 0.0 for k in "bf br ikf ikr irb nc ne nf nr rb rc re rm vaf var itf tf tr mje mjc mjs ns is ise isc iss".split() for i in (1, 2)}},
    "m": {"fc": 0.5, "tnom": None, "tpg": 1.0, "nss": 0.0, "gdsnoi": 1.0},
    "j": {"fc": 0.5, "b": 1.0, "n": 1.0, "tnom": None, "level": 1.0, "tcv": 0.0, "vtotc": 0.0, "bex": 0.0, "betatce": 0.0, "xti": None, "eg": None, "nlev": 2.0, "gdsnoi": 1.0},
    "sw": {}, "csw": {},
}
# What changes nothing: ratings, a vendor's notes, and the parameters of an effect that is refused by its own name.
_NOTED = "mfg type vds vgs_max vgd_max vgb_max vds_max vbs_max vbd_max vgsr_max vgdr_max vgbr_max vbsr_max vbdr_max id_max ig_max te_max pd_max".split()
NOTES: dict[str, list[str]] = {
    "d": [*_NOTED, *"iave vpk fv_max bv_max php vjsw mjsw ntun xtitun keg cth0 lm lp wm wp xom xoi xm xp xw".split()],
    "q": [*_NOTED, *"vceo icrating vo gamma qco vg cn d vbe_max vbc_max vce_max ic_max ib_max rth0".split()],
    "m": [*_NOTED, "ron", "qg"], "j": [*_NOTED], "sw": [], "csw": [],
}
# Settings of .options that change what is printed or how hard ngspice tries, never the circuit. ospice keeps its own limits, which are tighter
# than SPICE's defaults.
OPTIONS = ("acct noacct list node nopage nomod opts noinit numdgt post plotwinsize savecurrents reltol abstol vntol chgtol trtol pivtol pivrel "
           "itl1 itl2 itl3 itl4 itl5 itl6 maxord limpts xmu gminsteps srcsteps noopiter klu sparse device timeint voltagelimiterflag").split()
KINDS = {"d": "d", "npn": "q", "pnp": "q", "nmos": "m", "pmos": "m", "njf": "j", "pjf": "j", "sw": "sw", "csw": "csw"}
# What may follow the model's name on an element line. IC only matters under .tran uic, OFF only guides the first guess.
INSTANCE = {"D": {"area", "m", "temp", "dtemp"}, "Q": {"area", "m", "temp", "dtemp"}, "J": {"area", "m", "temp", "dtemp"},
            "M": {"w", "l", "m", "ad", "as", "pd", "ps", "nrd", "nrs", "temp", "dtemp"},
            "R": {"tc1", "tc2", "m", "temp", "dtemp"}, "C": {"ic", "tc1", "tc2", "m", "temp", "dtemp"}, "L": {"ic", "tc1", "tc2", "m", "temp", "dtemp"}}


def card(mtype: str, given: dict[str, str], value: Any) -> dict[str, float]:
    """A .model card's parameters under the names that the models read, without those that change nothing."""
    kind = KINDS.get(mtype)
    if kind is None:                 # refused if anything uses it
        return {}
    return {ALIASES[kind].get(k, k): value(v) for k, v in given.items() if k not in NOTES[kind] or k in READ[kind]}


def check(name: str, mtype: str, mp: dict[str, float]) -> None:
    """Refuse a model whose card asks for physics that is not here."""
    kind = KINDS.get(mtype)
    if kind is None:
        raise ValueError(f"Unsupported .model type {mtype!r} ({name})")
    for k, v in mp.items():
        if k not in READ[kind] and v != REFUSED[kind].get(k):
            raise ValueError(f"Unsupported parameter {k.upper()} in .model {name}")
    if kind == "m" and mp.get("level", 1.0) not in (1.0, EKV_LEVEL):
        raise ValueError(f"Unsupported MOSFET LEVEL {mp['level']:g} in .model {name}: there are 1 and {EKV_LEVEL:g}")
    if kind == "q" and 0.0 <= mp.get("rbm", mp.get("rb", 0.0)) < mp.get("rb", 0.0):
        raise ValueError(f"Unsupported RBM below RB in .model {name}")


def vt(temp: float) -> float:
    return BOLTZMANN_K * temp / Q_ELEM


def _gap(temp: float) -> float:
    return 1.16 - 7.02e-4 * temp * temp / (temp + 1108.0)


def _shift(temp: float) -> float:
    """How far a built-in potential has moved from T_REF, apart from its scaling with temperature."""
    arg = Q_ELEM * (1.1150877 / (2.0 * T_REF) - _gap(temp) / (2.0 * temp)) / BOLTZMANN_K
    return -2.0 * vt(temp) * (1.5 * math.log(temp / T_REF) + arg)


def _potential(phi: float, temp: float, tnom: float) -> tuple[float, float]:
    """A built-in potential given at tnom, at temp and at T_REF."""
    ref = (phi - _shift(tnom)) / (tnom / T_REF)
    return temp / T_REF * ref + _shift(temp), ref


def _junction(phi: float, mj: float, temp: float, tnom: float) -> tuple[float, float]:
    """A junction's potential at temp, and the factor on its zero-bias capacitance."""
    now, ref = _potential(phi, temp, tnom)
    grow = lambda t, p: 1.0 + mj * (4e-4 * (t - T_REF) - (p - ref) / ref)
    return now, grow(temp, now) / grow(tnom, phi)


def _leak(eg: float, xti: float, temp: float, tnom: float) -> float:
    """ln of the factor on a saturation current, before the emission coefficient divides it."""
    return (temp / tnom - 1.0) * eg / vt(temp) + xti * math.log(temp / tnom)


def temperature(extra: dict[str, float], temp: float) -> float:
    return extra["temp"] + ZERO_C if "temp" in extra else temp + extra.get("dtemp", 0.0)


def _size(extra: dict[str, float]) -> float:
    return extra.get("area", 1.0) * extra.get("m", 1.0)


def _first(mp: dict[str, float], names: str, default: float) -> float:
    return next((mp[n] for n in names.split() if n in mp), default)


class Diode(NamedTuple):
    junction: tuple[float, ...]   # Is, n kT/q, bv, ibv, hasBv: the arguments of diode_i_z between v and gmin
    rest: tuple[float, ...]       # the arguments of diode_all after gmin
    charged: bool


def diode(mp: dict[str, float], extra: dict[str, float], temp: float, tnom: float) -> Diode:
    t, size = temperature(extra, temp), _size(extra)
    n, nr, bv = mp.get("n", 1.0), mp.get("nr", 2.0), mp.get("bv", 0.0)
    leak = _leak(mp.get("eg", 1.11), mp.get("xti", 3.0), t, tnom)
    Is = mp.get("is", 1e-14) * size * math.exp(leak / n)
    ibv = mp.get("ibv", 1e-3) * size
    if ibv < Is * bv / vt(t):    # SPICE: too little to be told from the saturation current, which it then starts from
        ibv = Is
    mj = _first(mp, "m mj", 0.5)
    vj, grow = _junction(_first(mp, "vj pb", 1.0), mj, t, tnom)
    cj, tt = _first(mp, "cjo cj0", 0.0) * size * grow, mp.get("tt", 0.0)
    ikf = 1.0 / (mp["ikf"] * size) if mp.get("ikf", 0.0) > 0.0 else 0.0
    isr = mp.get("isr", 0.0) * size * math.exp(leak / nr)
    has = 1.0 if bv > 0.0 else 0.0
    return Diode((Is, n * vt(t), bv if has else 100.0, ibv, has), (ikf, isr, nr * vt(t), tt, cj, vj, mj), tt > 0.0 or cj > 0.0)


class Mos(NamedTuple):
    pol: float
    ekv: bool
    channel: tuple[float, ...]    # model arguments of mos_ids or ekv_ids
    charge: tuple[float, ...]     # model arguments of ekv_q* or mos_meyer, empty without an oxide capacitance
    cgs: float
    cgd: float
    cgb: float
    bulk: tuple[tuple[float, ...], tuple[float, ...]]  # drain and source junctions: Is, kT/q, bottom C, PB, MJ, sidewall C, MJSW


def mos_size(mp: dict[str, float], extra: dict[str, float]) -> tuple[float, float, float]:
    """Width, channel length, and oxide capacitance per area (0 when the model gives none)."""
    w, l = extra.get("w", mp.get("w", 100e-6)), extra.get("l", mp.get("l", 100e-6))
    return w, max(1e-12, l - 2.0 * mp.get("ld", 0.0)), mp.get("cox", EPS_OX / mp["tox"] if mp.get("tox", 0.0) > 0.0 else 0.0)


def _mos_heat(pol: float, vth: float, phi: float, gam: float, kp: float, t: float, tnom: float) -> tuple[float, float, float]:
    """Threshold (its sign that of an NMOS), surface potential and KP at t, by SPICE's laws for level 1."""
    phi_t = _potential(phi, t, tnom)[0]
    vth_t = vth - gam * math.sqrt(phi) + pol * 0.5 * (_gap(tnom) - _gap(t)) + 0.5 * (phi_t - phi) + gam * math.sqrt(phi_t)
    return vth_t, phi_t, kp / (t / tnom) ** 1.5


def mos(mtype: str, mp: dict[str, float], extra: dict[str, float], temp: float, tnom: float) -> Mos:
    pol, t, m, ekv = -1.0 if mtype == "pmos" else 1.0, temperature(extra, temp), extra.get("m", 1.0), mp.get("level", 1.0) == EKV_LEVEL
    w, l, cox = mos_size(mp, extra)
    w *= m
    cap = lambda k: mp.get(k, 0.0) * m
    pb, mj, mjsw = mp.get("pb", 0.8), mp.get("mj", 0.5), mp.get("mjsw", 0.5)
    pb_t, grow = _junction(pb, mj, t, tnom)
    grow_sw = _junction(pb, mjsw, t, tnom)[1]
    leaks = math.exp(_gap(tnom) / vt(tnom) - _gap(t) / vt(t))
    dense = mp.get("js", 0.0) > 0.0 and extra.get("ad", 0.0) > 0.0 and extra.get("as", 0.0) > 0.0
    bulk = []
    for own, area, edge in (("cbd", "ad", "pd"), ("cbs", "as", "ps")):
        Is = (mp["js"] * extra[area] if dense else mp.get("is", 0.0 if ekv else 1e-14)) * m * leaks
        bottom = (mp[own] if own in mp else mp.get("cj", 0.0) * extra.get(area, 0.0)) * m * grow
        bulk.append((Is, vt(t), bottom, pb_t, mj, mp.get("cjsw", 0.0) * extra.get(edge, 0.0) * m * grow_sw, mjsw))
    caps = (cap("cgs") + mp.get("cgso", 0.0) * w, cap("cgd") + mp.get("cgdo", 0.0) * w, mp.get("cgbo", 0.0) * l * m)
    if ekv:
        vto = _first(mp, "vto vt0", 0.7 * pol)
        kp, phi, gam, eta = mp.get("kp", 1.2e-4), mp.get("phi", 0.7), mp.get("gamma", 0.5), mp.get("eta", 0.0)
        ivc = 1.0 / (mp["ucrit"] * l) if mp.get("ucrit", 0.0) > 0.0 else 0.0
        vth, phi, kp = _mos_heat(pol, abs(vto) if pol < 0 and vto < 0 else pol * vto, phi, gam, kp, t, tnom)
        return Mos(pol, True, (vth, phi, gam, kp * w / l, mp.get("lambda", 0.0), eta, ivc, vt(t)), (vth, phi, gam, eta, cox * w * l, vt(t)) if cox > 0.0 else (), *caps, tuple(bulk))
    # What the card leaves out follows from the oxide and the doping, where it gives those.
    phi, gam, kp = mp.get("phi", 0.6), mp.get("gamma", 0.0), mp.get("kp", mp.get("uo", 600.0) * 1e-4 * cox if cox > 0.0 else 2e-5)
    vto = _first(mp, "vto vt0", 0.0)
    if cox > 0.0 and mp.get("nsub", 0.0) > 0.0:
        doping = mp["nsub"] * 1e6
        if doping <= 1.45e16:
            raise ValueError("a MOSFET's NSUB must exceed 1.45e10 per cubic cm")
        phi = mp.get("phi", max(0.1, 2.0 * vt(tnom) * math.log(doping / 1.45e16)))
        gam = mp.get("gamma", math.sqrt(2.0 * EPS_SI * Q_ELEM * doping) / cox)
        # Gate of the opposite doping to the bulk (TPG = 1).
        vto = _first(mp, "vto vt0", -0.5 * pol * _gap(tnom) - 0.5 * pol * phi + pol * (gam * math.sqrt(phi) + phi))
    vth, phi, kp = _mos_heat(pol, pol * vto, phi, gam, kp, t, tnom)
    return Mos(pol, False, (vth, kp * w / l, mp.get("lambda", 0.0), gam, phi), (vth, gam, phi, cox * w * l) if cox > 0.0 else (), *caps, tuple(bulk))


class Jfet(NamedTuple):
    pol: float
    channel: tuple[float, float, float]     # VTO, BETA, LAMBDA
    gate: tuple[float, float, float, float, float]  # Is, kT/q, CGS, CGD, PB


def jfet(mtype: str, mp: dict[str, float], extra: dict[str, float], temp: float, tnom: float) -> Jfet:
    t, size = temperature(extra, temp), _size(extra)
    pb, grow = _junction(mp.get("pb", 1.0), 0.5, t, tnom)
    Is = mp.get("is", 1e-14) * size * math.exp(_leak(1.11, 0.0, t, tnom))
    # SPICE: a negative VTO means depletion for NJF and PJF alike
    return Jfet(-1.0 if mtype == "pjf" else 1.0, (_first(mp, "vto vt0", -2.0), mp.get("beta", 1e-4) * size, mp.get("lambda", 0.0)),
                (Is, vt(t), mp.get("cgs", 0.0) * size * grow, mp.get("cgd", 0.0) * size * grow, pb))


class Bjt(NamedTuple):
    pol: float
    currents: tuple[float, ...]       # model arguments of bjt_ic and bjt_ib
    base_charge: tuple[float, ...]    # model arguments of bjt_qbe, empty without TF or CJE
    collector_charge: tuple[float, ...]  # arguments of diode_q after the voltage, empty without TR or CJC
    outer: tuple[float, ...]          # the same for the part of CJC outside the base resistance (XCJC below 1)
    substrate: tuple[float, ...]      # the same for CJS
    lateral: bool                     # the substrate junction is at the base (SUBS = -1, as in SPICE the default of a PNP), not the collector


def bjt(mtype: str, mp: dict[str, float], extra: dict[str, float], temp: float, tnom: float) -> Bjt:
    t, size = temperature(extra, temp), _size(extra)
    leak, beta = _leak(mp.get("eg", 1.11), mp.get("xti", 3.0), t, tnom), (t / tnom) ** mp.get("xtb", 0.0)
    inverse = lambda *names: next((1.0 / mp[n] for n in names if mp.get(n, 0.0) > 0.0), 0.0)
    ne, nc = mp.get("ne", 1.5), mp.get("nc", 2.0)
    Is, nf, nr = mp.get("is", 1e-16) * size * math.exp(leak), mp.get("nf", 1.0) * vt(t), mp.get("nr", 1.0) * vt(t)
    iva, ivb, ikf, ikr = inverse("vaf", "va"), inverse("var", "vb"), inverse("ikf", "ik") / size, inverse("ikr") / size
    currents = (Is, nf, nr, mp.get("bf", 100.0) * beta, mp.get("br", 1.0) * beta, iva, ivb, ikf, ikr,
                mp.get("ise", 0.0) * size * math.exp(leak / ne) / beta, ne * vt(t), mp.get("isc", 0.0) * size * math.exp(leak / nc) / beta, nc * vt(t))

    def depletion(c: str, v: str, m: str, mj0: float) -> tuple[float, float, float]:
        mj = mp.get(m, mj0)
        phi, grow = _junction(mp.get(v, 0.75), mj, t, tnom)
        return mp.get(c, 0.0) * size * grow, phi, mj
    cje, cjc, cjs = depletion("cje", "vje", "mje", 0.33), depletion("cjc", "vjc", "mjc", 0.33), depletion("cjs", "vjs", "mjs", 0.0)
    if "cjs" not in mp:
        cjs = (mp.get("ccs", 0.0) * size, 0.75, 0.0)
    tf, tr, inner = mp.get("tf", 0.0), mp.get("tr", 0.0), mp.get("xcjc", 1.0)
    be = (Is, nf, nr, iva, ivb, ikf, ikr, tf, *cje, mp.get("xtf", 0.0), 1.0 / (1.44 * mp["vtf"]) if mp.get("vtf", 0.0) > 0.0 else 0.0, mp.get("itf", 0.0) * size)
    return Bjt(-1.0 if mtype == "pnp" else 1.0, currents, be if tf > 0.0 or cje[0] > 0.0 else (),
               (Is, nr, tr, cjc[0] * inner, *cjc[1:]) if tr > 0.0 or cjc[0] > 0.0 else (),
               (Is, nr, 0.0, cjc[0] * (1.0 - inner), *cjc[1:]) if cjc[0] > 0.0 and inner < 1.0 else (),
               (Is, nr, 0.0, *cjs) if cjs[0] > 0.0 else (), mp.get("subs", -1.0 if mtype == "pnp" else 1.0) < 0.0)


def passive(extra: dict[str, float], temp: float, tnom: float) -> float:
    """The factor on a resistor's, capacitor's or inductor's value."""
    d = temperature(extra, temp) - tnom
    return 1.0 + extra.get("tc1", 0.0) * d + extra.get("tc2", 0.0) * d * d


def ohms(r: float) -> float:
    """What a resistor's value divides by: never zero, and of the sign it was given."""
    return r if abs(r) >= 1e-15 else -1e-15 if r < 0.0 else 1e-15


# Series resistances of each device: (parameter, node it splits, name of the internal node).
SERIES = {"D": (("rs", 0, "anode"),), "Q": (("rc", 0, "collector"), ("rb", 1, "base"), ("re", 2, "emitter")),
          "M": (("rd", 0, "drain"), ("rs", 2, "source")), "J": (("rd", 0, "drain"), ("rs", 2, "source"))}


def series(kind: str, param: str, mp: dict[str, float], extra: dict[str, float]) -> float:
    r = mp.get(param)
    if kind == "M" and r is None:
        r = mp.get("rsh", 0.0) * extra.get("nrd" if param == "rd" else "nrs", 1.0)
    return (r or 0.0) / (extra.get("m", 1.0) if kind == "M" else _size(extra))
