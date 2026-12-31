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


def rc_step_tran(t: np.ndarray, Vstep: float, R: float, C: float, v0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form (v_C(t), i_R(t)) for a step to Vstep on series R-C from initial v_C(0) = v0."""
    t = np.asarray(t, dtype=np.float64)
    e = np.exp(-np.maximum(0.0, t) / (R * C))
    vc = Vstep + (v0 - Vstep) * e
    ir = (Vstep - vc) / R
    return np.where(t >= 0.0, vc, v0), np.where(t >= 0.0, ir, 0.0)


def exp_wave(t: np.ndarray, v1: float, v2: float, td1: float, tau1: float, td2: float, tau2: float) -> np.ndarray:
    """Exact SPICE EXP(V1 V2 TD1 TAU1 TD2 TAU2) source waveform."""
    t = np.asarray(t, dtype=np.float64)
    rise = v1 + (v2 - v1) * (1.0 - np.exp(-np.maximum(0.0, t - td1) / tau1))
    fall = rise + (v1 - v2) * (1.0 - np.exp(-np.maximum(0.0, t - td2) / tau2))
    return np.where(t <= td1, v1, np.where(t <= td2, rise, fall))


def sffm_wave(t: np.ndarray, vo: float, va: float, fc: float, mdi: float = 0.0, fs: float | None = None, td: float = 0.0) -> np.ndarray:
    """Exact SPICE SFFM(VO VA FC MDI FS [TD]) single-frequency FM waveform."""
    t = np.asarray(t, dtype=np.float64)
    fs_val = fc if fs is None else fs
    dt = np.maximum(0.0, t - td)
    fm = vo + va * np.sin(2.0 * np.pi * fc * dt + mdi * np.sin(2.0 * np.pi * fs_val * dt))
    return np.where(t <= td, 0.0, fm)


def _shichman_hodges_id(vgs: float, vds: float, vt: float, beta: float, lam: float) -> float:
    """Symmetric Level-1 drain current (positive from drain to source for NMOS)."""
    if vds >= 0.0:
        vgst = vgs - vt
        if vgst <= 0.0:
            return 0.0
        base = beta * (vgst * vds - 0.5 * vds * vds) if vds < vgst else 0.5 * beta * vgst * vgst
        return base * (1.0 + lam * vds)
    vgst = (vgs - vds) - vt
    if vgst <= 0.0:
        return 0.0
    vds_r = -vds
    base = beta * (vgst * vds_r - 0.5 * vds_r * vds_r) if vds_r < vgst else 0.5 * beta * vgst * vgst
    return -base * (1.0 + lam * vds_r)


def _bulk_leak(v_rev: float, Is: float, Vt: float, gmin: float) -> float:
    """Reverse-biased bulk-drain diode current leaving the drain node toward bulk."""
    vd = -v_rev
    u = min(vd / Vt, 80.0)
    return -(Is * (math.exp(u) * (1.0 + max(0.0, vd / Vt - 80.0)) - 1.0) + gmin * vd)


def cmos_inverter_vtc(
    vin_grid: np.ndarray, Vdd: float, vtn: float, kpn: float, vtp_abs: float, kpp: float,
    lam_n: float = 0.0, lam_p: float = 0.0, Is: float = 1e-14, Vt: float = 0.02585, gmin: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 5-region Level-1 CMOS inverter DC transfer curve (V_out(V_in), I_DD(V_in)) via scalar Brent root-finding."""
    vin_arr = np.asarray(vin_grid, dtype=np.float64)
    vout = np.empty_like(vin_arr)
    idd = np.empty_like(vin_arr)
    for idx, vin in enumerate(vin_arr):
        def kcl(vo: float) -> float:
            id_n = _shichman_hodges_id(vin, vo, vtn, kpn, lam_n) + _bulk_leak(vo, Is, Vt, gmin)
            id_p = _shichman_hodges_id(Vdd - vin, Vdd - vo, vtp_abs, kpp, lam_p) + _bulk_leak(Vdd - vo, Is, Vt, gmin)
            return id_n - id_p
        vo = brentq(kcl, -0.5, Vdd + 0.5, xtol=1e-15, rtol=1e-15)
        vout[idx] = vo
        idd[idx] = _shichman_hodges_id(Vdd - vin, Vdd - vo, vtp_abs, kpp, lam_p) + _bulk_leak(Vdd - vo, Is, Vt, gmin)
    return vout, idd


def cmos_inverter_ac(
    freqs_hz: np.ndarray, Vdd: float, Vin: float, vtn: float, kpn: float, vtp_abs: float, kpp: float,
    lam_n: float, lam_p: float, cgd_n: float, cgd_p: float, cgs_n: float, cgs_p: float, cload: float,
    Is: float = 1e-14, Vt: float = 0.02585, gmin: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact small-signal complex (V_out(jw), I_Vin(jw)) for a CMOS inverter with overlap and load capacitances."""
    vout_dc = float(cmos_inverter_vtc(np.array([Vin]), Vdd, vtn, kpn, vtp_abs, kpp, lam_n, lam_p, Is, Vt, gmin)[0][0])
    vgst_n = max(0.0, Vin - vtn)
    vgst_p = max(0.0, (Vdd - Vin) - vtp_abs)
    # Saturation transconductances and output conductances around vout_dc
    gm_n = kpn * vgst_n * (1.0 + lam_n * vout_dc) if vout_dc >= vgst_n else kpn * vout_dc * (1.0 + lam_n * vout_dc)
    gds_n = (0.5 * kpn * vgst_n * vgst_n * lam_n if vout_dc >= vgst_n
             else kpn * ((vgst_n - vout_dc) * (1.0 + lam_n * vout_dc) + (vgst_n * vout_dc - 0.5 * vout_dc * vout_dc) * lam_n))
    vsg_d = Vdd - vout_dc
    gm_p = kpp * vgst_p * (1.0 + lam_p * vsg_d) if vsg_d >= vgst_p else kpp * vsg_d * (1.0 + lam_p * vsg_d)
    gds_p = (0.5 * kpp * vgst_p * vgst_p * lam_p if vsg_d >= vgst_p
             else kpp * ((vgst_p - vsg_d) * (1.0 + lam_p * vsg_d) + (vgst_p * vsg_d - 0.5 * vsg_d * vsg_d) * lam_p))
    gd_bn = (Is / Vt) * math.exp(-vout_dc / Vt) + gmin
    gd_bp = (Is / Vt) * math.exp(-vsg_d / Vt) + gmin

    gm_tot = gm_n + gm_p
    g_out = gds_n + gds_p + gd_bn + gd_bp
    c_m = cgd_n + cgd_p
    c_gs = cgs_n + cgs_p
    jw = 1j * 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64)
    v_out = (-gm_tot + jw * c_m) / (g_out + jw * (cload + c_m))
    # MNA voltage source branch current i(Vin) enters Vin+ from circuit, so i(Vin) = -I_in
    i_in = jw * c_gs * 1.0 + jw * c_m * (1.0 - v_out)
    return v_out, -i_in


def diode_rectifier_tran(
    t: np.ndarray, Vamp: float, freq_hz: float, Rs: float, Rload: float, C: float,
    Is: float = 1e-14, nVt: float = 0.02585, gmin: float = 1e-12,
) -> np.ndarray:
    """Independent implicit Radau ODE solution for stiff Shockley half-wave rectifier Vsrc(sin) -> Rs -> D -> (Rload || C)."""
    from scipy.integrate import solve_ivp

    t_eval = np.asarray(t, dtype=np.float64)
    omega = 2.0 * math.pi * freq_hz

    def diode_branch_i(vs_minus_vo: float) -> float:
        # Solve vs - vo = vd + Rs * (Is*(exp(vd/nVt) - 1) + gmin*vd) for vd by scalar Brent
        def f(vd: float) -> float:
            u = min(vd / nVt, 80.0)
            id_c = Is * (math.exp(u) * (1.0 + max(0.0, vd / nVt - 80.0)) - 1.0) + gmin * vd
            return vd + Rs * id_c - vs_minus_vo
        lo = min(-2.0, vs_minus_vo - 1.0)
        hi = max(2.0, vs_minus_vo + 1.0)
        vd = brentq(f, lo, hi, xtol=1e-15, rtol=1e-15)
        return (vs_minus_vo - vd) / Rs

    def rhs(ts: float, y: np.ndarray) -> list[float]:
        vs = Vamp * math.sin(omega * ts)
        id_now = diode_branch_i(vs - float(y[0]))
        return [(id_now - float(y[0]) / Rload) / C]

    sol = solve_ivp(rhs, (float(t_eval[0]), float(t_eval[-1])), [0.0], method="Radau", t_eval=t_eval, rtol=1e-11, atol=1e-13, max_step=1.0 / (64.0 * freq_hz))
    assert sol.success, sol.message
    return sol.y[0]


def cmos_ring_oscillator_tran(
    t: np.ndarray, n_stages: int, Vdd: float, vtn: float, kpn: float, vtp_abs: float, kpp: float,
    lam_n: float, lam_p: float, cgs_n: float, cgd_n: float, cgs_p: float, cgd_p: float, cload: float,
    v_init: list[float], Is: float = 1e-14, Vt: float = 0.02585, gmin: float = 1e-12,
) -> np.ndarray:
    """Independent state-space Radau ODE solution for an N-stage CMOS ring oscillator with overlap capacitances."""
    from scipy.integrate import solve_ivp

    t_eval = np.asarray(t, dtype=np.float64)
    c_m = cgd_n + cgd_p
    c_diag = cload + (cgs_n + cgs_p) + 2.0 * c_m
    C_mat = np.zeros((n_stages, n_stages), dtype=np.float64)
    for k in range(n_stages):
        C_mat[k, k] = c_diag
        C_mat[k, (k - 1) % n_stages] -= c_m
        C_mat[k, (k + 1) % n_stages] -= c_m
    C_inv = np.linalg.inv(C_mat)

    def rhs(_ts: float, v: np.ndarray) -> np.ndarray:
        i_net = np.empty(n_stages, dtype=np.float64)
        for k in range(n_stages):
            uk, vk = float(v[(k - 1) % n_stages]), float(v[k])
            id_p = _shichman_hodges_id(Vdd - uk, Vdd - vk, vtp_abs, kpp, lam_p) + _bulk_leak(Vdd - vk, Is, Vt, gmin)
            id_n = _shichman_hodges_id(uk, vk, vtn, kpn, lam_n) + _bulk_leak(vk, Is, Vt, gmin)
            i_net[k] = id_p - id_n
        return C_inv @ i_net

    sol = solve_ivp(rhs, (float(t_eval[0]), float(t_eval[-1])), np.asarray(v_init, dtype=np.float64), method="Radau", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    assert sol.success, sol.message
    return sol.y
