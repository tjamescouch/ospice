"""Independent analytical and closed-form circuit answers: no SEL, no MNA solver.

Used only by tests/ (matching owavefront/reference.py). Every formula comes directly
from closed-form circuit theory:
  1. Lambert-W exact operating point for a Shockley diode + series resistor
  2. Exact complex transfer function H(jw) for series/parallel RLC and RC filters
  3. Exact damped harmonic oscillator ODE solution for series RLC step response
  4. Exact Shichman-Hodges Level-1 CMOS inverter switching threshold V_M & saturation I_D
  5. Exact Ebers-Moll BJT DC operating point via scalar root-finding on KVL
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw


def diode_resistor_op(Vsrc: float, R: float, Is: float = 1e-14, nVt: float = 0.02585, gmin: float = 0.0) -> tuple[float, float]:
    """Exact voltage V_d and current I_d for Vsrc -> R -> Shockley diode -> GND.

    With gmin == 0, V_d = Vsrc + Is*R - nVt * W(Is*R/nVt * exp((Vsrc + Is*R)/nVt)).
    With gmin > 0, solved to 1e-15 V by scalar Brent root-finding on KVL.
    """
    if gmin == 0.0:
        arg = (Is * R / nVt) * math.exp((Vsrc + Is * R) / nVt)
        w = float(np.real(lambertw(arg)))
        vd = Vsrc + Is * R - nVt * w
        id_cur = (Vsrc - vd) / R
        return vd, id_cur
    f = lambda vd: (vd - Vsrc) / R + Is * (math.exp(vd / nVt) - 1.0) + gmin * vd
    vd = brentq(f, -5.0, max(2.0, Vsrc + 1.0), xtol=1e-15, rtol=1e-15)
    return float(vd), float((Vsrc - vd) / R)


def rlc_bandpass_ac(freqs_hz: np.ndarray, R: float, L: float, C: float) -> np.ndarray:
    """Exact complex transfer function V_R(jw) / V_in(jw) for series L -> C -> R-to-ground."""
    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)
    jw = 1j * w
    Z_total = R + jw * L + 1.0 / (jw * C)
    return R / Z_total


def rc_lowpass_ac(freqs_hz: np.ndarray, R: float, C: float) -> np.ndarray:
    """Exact complex transfer function V_C(jw) / V_in(jw) = 1 / (1 + j w R C)."""
    w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)
    return 1.0 / (1.0 + 1j * w * R * C)


def rlc_step_tran(t: np.ndarray, Vstep: float, R: float, L: float, C: float) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical (v_C(t), i_L(t)) for a 0 -> Vstep step on series R-L-C from zero state."""
    t = np.asarray(t, dtype=np.float64)
    alpha = R / (2.0 * L)
    w0 = 1.0 / math.sqrt(L * C)
    if alpha < w0:
        wd = math.sqrt(w0 * w0 - alpha * alpha)
        e = np.exp(-alpha * t)
        vc = Vstep * (1.0 - e * (np.cos(wd * t) + (alpha / wd) * np.sin(wd * t)))
        il = (Vstep / (L * wd)) * e * np.sin(wd * t)
    elif alpha > w0:
        s1 = -alpha + math.sqrt(alpha * alpha - w0 * w0)
        s2 = -alpha - math.sqrt(alpha * alpha - w0 * w0)
        vc = Vstep * (1.0 - (s2 * np.exp(s1 * t) - s1 * np.exp(s2 * t)) / (s2 - s1))
        il = C * Vstep * (-s1 * s2 / (s2 - s1)) * (np.exp(s1 * t) - np.exp(s2 * t))
    else:
        e = np.exp(-alpha * t)
        vc = Vstep * (1.0 - e * (1.0 + alpha * t))
        il = C * Vstep * (alpha * alpha * t) * e
    return np.where(t >= 0.0, vc, 0.0), np.where(t >= 0.0, il, 0.0)


def cmos_inverter_vm(Vdd: float, vtn: float, kpn: float, vtp_abs: float, kpp: float) -> tuple[float, float]:
    """Exact switching midpoint V_M (where V_out = V_in, both transistors in saturation, lambda=0)."""
    r = math.sqrt(kpp / kpn)
    vm = (Vdd - vtp_abs + vtn / r) / (1.0 + 1.0 / r)
    # Wait: 0.5*kpn*(Vm - vtn)^2 = 0.5*kpp*(Vdd - Vm - vtp_abs)^2
    # => sqrt(kpn)*(Vm - vtn) = sqrt(kpp)*(Vdd - Vm - vtp_abs)
    sn, sp = math.sqrt(kpn), math.sqrt(kpp)
    vm = (sp * (Vdd - vtp_abs) + sn * vtn) / (sn + sp)
    id_vm = 0.5 * kpn * (vm - vtn) ** 2
    return vm, id_vm


def bjt_ce_op(Vcc: float, Rb: float, Vbb: float, Rc: float, Is: float, bf: float, br: float, Vt: float) -> tuple[float, float]:
    """Exact forward-active / saturated Ebers-Moll DC operating point (V_B, V_C) for Vbb->Rb->B, Vcc->Rc->C, E=0."""
    def res_vbe(vbe: float) -> float:
        # First find v_c from collector KCL given vbe
        def col_kcl(vc: float) -> float:
            vbc = vbe - vc
            i_f = Is * (math.exp(vbe / Vt) - 1.0)
            i_r = Is * (math.exp(vbc / Vt) - 1.0)
            ic = (i_f - i_r) - i_r / br
            return (vc - Vcc) / Rc + ic
        vc = brentq(col_kcl, -2.0, Vcc + 2.0, xtol=1e-15)
        vbc = vbe - vc
        i_f = Is * (math.exp(vbe / Vt) - 1.0)
        i_r = Is * (math.exp(vbc / Vt) - 1.0)
        ib = i_f / bf + i_r / br
        return (vbe - Vbb) / Rb + ib

    vbe = brentq(res_vbe, 0.1, min(1.2, Vbb), xtol=1e-15)
    def col_kcl(vc: float) -> float:
        vbc = vbe - vc
        i_f = Is * (math.exp(vbe / Vt) - 1.0)
        i_r = Is * (math.exp(vbc / Vt) - 1.0)
        return (vc - Vcc) / Rc + (i_f - i_r) - i_r / br
    vc = brentq(col_kcl, -2.0, Vcc + 2.0, xtol=1e-15)
    return float(vbe), float(vc)
