"""Universal Dual-Oracle Differential Verification Suite for oSpice.

Every shared analysis (.op, .dc, .ac Bode magnitude/phase & branch currents, symbolic .sens,
and stiff nonlinear .tran under Trapezoidal and Gear-2/BDF2) is verified simultaneously in
both oSpice engines (src/ospice.py and viewer/spice.mjs) side-by-side against:
  1. ngspice-47 (/opt/homebrew/bin/ngspice -b binary rawfile oracle)
  2. src/reference.py (strictly independent closed-form & implicit Radau state-space oracles)
"""
from __future__ import annotations

import json
import math
import pathlib
import subprocess

import numpy as np
import pytest
import sel

import ngspice_oracle
import ospice
import reference
from test_ngspice import FLOOR, REL, TRAN_REL, browser_engine, python_engine, worst

ENGINES = {"python": python_engine, "browser": browser_engine}
both = pytest.mark.parametrize("engine", ENGINES)


def _js_sens(deck: str) -> dict[tuple[str, str], float]:
    code = (
        "import fs from 'node:fs'; import {simulate} from './viewer/spice.mjs';"
        "process.stdout.write(JSON.stringify(simulate(fs.readFileSync(0, 'utf8')).sens.items));"
    )
    p = subprocess.run(["node", "--input-type=module", "-e", code], input=deck, text=True, capture_output=True, cwd=str(ospice.HERE), check=True)
    return {(it["element"], it["param"]): float(it["dvDp"]) for it in json.loads(p.stdout)}


def _period_from_crossings(time: np.ndarray, trace: np.ndarray, mid: float) -> float:
    """Mean rising-edge period across the settled second half of an oscillation."""
    h = len(time) // 2
    t, v = time[h:], trace[h:]
    idx = np.flatnonzero((v[:-1] < mid) & (v[1:] >= mid))
    assert len(idx) >= 3, f"expected >= 3 rising crossings, got {len(idx)}"
    crossings = [float(t[i] + (t[i + 1] - t[i]) * (mid - v[i]) / (v[i + 1] - v[i])) for i in idx]
    return float(np.mean(np.diff(crossings)))


def test_reference_oracle_is_independent_of_sel_and_ospice():
    """Architectural invariant: src/reference.py must never import sel or ospice."""
    text = (pathlib.Path(ospice.HERE) / "src" / "reference.py").read_text(encoding="utf-8")
    for raw in text.splitlines():
        s = raw.strip()
        assert not s.startswith(("import sel", "from sel", "import ospice", "from ospice")), raw


@both
@pytest.mark.parametrize("vsrc,r_ohm", [(1.5, 470.0), (5.0, 1000.0), (12.0, 2200.0)])
def test_dc_shockley_diode_dual_oracle(engine, vsrc, r_ohm):
    deck = f"""* Shockley diode DC dual-oracle check
V1 in 0 DC {vsrc}
R1 in anode {r_ohm}
D1 anode 0 DREF
.model DREF D(IS=1e-14 N=1.0)
.op
.end
"""
    got = ENGINES[engine](deck)["op"][1]
    ng = ngspice_oracle.run(deck, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)["op"]
    vd_ref, id_ref = reference.diode_resistor_op(vsrc, r_ohm, Is=1e-14, nVt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)

    vd_got, id_got = float(got["v(anode)"][0]), -float(got["i(v1)"][0])
    vd_ng, id_ng = float(ng["v(anode)"][0]), -float(ng["i(v1)"][0])
    assert abs(vd_got - vd_ng) < 1e-10
    assert abs(vd_got - vd_ref) < 1e-10
    assert abs(id_got - id_ng) < 1e-13
    assert abs(id_got - id_ref) < 1e-13


@both
def test_dc_millar_cocontent_and_bjt_dual_oracle(engine):
    # 1. Millar variational DC co-content (sel/cocontent.sel) vs oSpice MNA vs ngspice (< 1e-10 V)
    deck_co = """* Millar variational co-content diode ladder
V1 in 0 DC 5.0
R1 in n0 1k
R2 n0 0 4k
D1 n0 n1 D1
R3 n1 0 2k
.model D1 D(IS=2e-14 N=1.0)
.op
.end
"""
    got_co = ENGINES[engine](deck_co)["op"][1]
    ng_co = ngspice_oracle.run(deck_co, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)["op"]
    src = (ospice.HERE / "sel" / "devices.sel").read_text() + "\n" + (ospice.HERE / "sel" / "cocontent.sel").read_text()
    sol = sel.Program(src, data=dict(
        N=2, G=np.zeros((2, 2)), Ggnd=np.array([1.25e-3, 0.5e-3]),
        Iext=np.array([5.0e-3, 0.0]), Ad=np.array([[1.0, -1.0]]),
        Voff_d=np.array([0.0]), Is_d=np.array([2e-14]), nVt_d=np.array([ospice.VT_NOM]),
        gmin=ospice.GMIN_DEFAULT,
    )).run("op")
    assert sol.converged
    v_var = np.asarray(sol.value, dtype=np.float64)
    for idx, node in enumerate(("v(n0)", "v(n1)")):
        assert abs(float(got_co[node][0]) - v_var[idx]) < 1e-10
        assert abs(float(got_co[node][0]) - float(ng_co[node][0])) < 1e-10

    # 2. BJT common-emitter operating point vs Ebers-Moll analytical root & ngspice
    Vcc, Vbb, Rb, Rc, Is, bf, br = 12.0, 2.4, 33e3, 2.2e3, 1e-15, 150.0, 2.0
    deck_bjt = f"""* BJT CE DC dual-oracle
Vcc vcc 0 DC {Vcc}
Vbb vbb 0 DC {Vbb}
Rb vbb base {Rb}
Rc vcc col {Rc}
Q1 col base 0 QMOD
.model QMOD NPN(IS={Is} BF={bf} BR={br})
.op
.end
"""
    got_q = ENGINES[engine](deck_bjt)
    ng_q = ngspice_oracle.run(deck_bjt, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)
    assert worst(got_q, ng_q)[0][0] < 1.0
    vb_ref, vc_ref = reference.bjt_ce_op(Vcc, Rb, Vbb, Rc, Is, bf, br, ospice.VT_NOM)
    assert abs(float(got_q["op"][1]["v(base)"][0]) - vb_ref) < 1e-7
    assert abs(float(got_q["op"][1]["v(col)"][0]) - vc_ref) < 1e-5


@both
def test_dc_cmos_inverter_5_region_vtc_dual_oracle(engine):
    Vdd, vtn, kp_n, wn, vtp, kp_p, wp, lam = 3.3, 0.65, 180e-6, 12e-6, 0.65, 90e-6, 24e-6, 0.025
    deck = f"""* CMOS inverter 5-region DC VTC
Vdd vdd 0 DC {Vdd}
Vin in 0 DC 1.65
Mp out in vdd vdd PM W={wp} L=1u
Mn out in 0 0 NM W={wn} L=1u
.model NM NMOS(LEVEL=1 VTO={vtn} KP={kp_n} LAMBDA={lam})
.model PM PMOS(LEVEL=1 VTO=-{vtp} KP={kp_p} LAMBDA={lam})
.op
.dc Vin 0 {Vdd} 0.05
.end
"""
    got = ENGINES[engine](deck)
    ng = ngspice_oracle.run(deck, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)
    ratio, detail = worst(got, ng)[0]
    assert ratio < 1.0, detail

    vin_grid, traces = got["dc"]
    vout_ref, idd_ref = reference.cmos_inverter_vtc(
        vin_grid, Vdd, vtn, kp_n * (wn / 1e-6), vtp, kp_p * (wp / 1e-6),
        lam_n=lam, lam_p=lam, Is=1e-14, Vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT,
    )
    assert np.max(np.abs(traces["v(out)"] - vout_ref)) < 1e-9
    assert np.max(np.abs(-traces["i(vdd)"] - idd_ref)) < 1e-12


@both
def test_ac_rc_and_rlc_bode_magnitude_phase_and_currents_dual_oracle(engine):
    # 1. RC low-pass Bode magnitude, phase, and AC source current
    R_rc, C_rc = 2.0e3, 15.0e-9
    deck_rc = f"""* RC low-pass AC Bode + branch current
Vin in 0 DC 0 AC 1 0
R1 in out {R_rc}
C1 out 0 {C_rc}
.op
.ac dec 30 10 1meg
.end
"""
    got_rc = ENGINES[engine](deck_rc)
    ng_rc = ngspice_oracle.run(deck_rc, vt=ospice.VT_NOM)
    assert worst(got_rc, ng_rc)[0][0] < 1.0
    freqs, tr_rc = got_rc["ac"]
    h_rc = reference.rc_lowpass_ac(freqs, R_rc, C_rc)
    i_vin_rc = -(1.0 - h_rc) / R_rc
    assert np.max(np.abs(tr_rc["v(out)"] - h_rc)) < 1e-12
    assert np.max(np.abs(tr_rc["i(vin)"] - i_vin_rc)) < 1e-14
    db_err = np.max(np.abs(20.0 * np.log10(np.abs(tr_rc["v(out)"])) - 20.0 * np.log10(np.abs(h_rc))))
    ph_err = np.max(np.abs(np.degrees(np.angle(tr_rc["v(out)"])) - np.degrees(np.angle(h_rc))))
    assert db_err < 1e-9 and ph_err < 1e-8

    # 2. High-Q series RLC resonant bandpass Bode magnitude, phase, and branch currents i(vin) & i(l1)
    R_rlc, L_rlc, C_rlc = 25.0, 4.0e-3, 1.0e-6
    deck_rlc = f"""* Series RLC resonant bandpass AC Bode + branch currents
Vin in 0 DC 0 AC 1 0
L1 in mid {L_rlc}
C1 mid out {C_rlc}
R1 out 0 {R_rlc}
.op
.ac dec 40 100 100k
.end
"""
    got_rlc = ENGINES[engine](deck_rlc)
    ng_rlc = ngspice_oracle.run(deck_rlc, vt=ospice.VT_NOM)
    assert worst(got_rlc, ng_rlc)[0][0] < 1.0
    f_rlc, tr_rlc = got_rlc["ac"]
    h_rlc = reference.rlc_bandpass_ac(f_rlc, R_rlc, L_rlc, C_rlc)
    i_series = h_rlc / R_rlc
    assert np.max(np.abs(tr_rlc["v(out)"] - h_rlc)) < 1e-11
    assert np.max(np.abs(tr_rlc["i(l1)"] - i_series)) < 1e-12
    assert np.max(np.abs(tr_rlc["i(vin)"] + i_series)) < 1e-12


@both
def test_ac_cmos_inverter_miller_bode_and_current_dual_oracle(engine):
    Vdd, Vin = 3.3, 1.65
    vtn, kp_n, wn, vtp, kp_p, wp, lam = 0.6, 190e-6, 10e-6, 0.6, 95e-6, 20e-6, 0.03
    cgso_n, cgdo_n, cgso_p, cgdo_p, cload = 1.2e-9, 0.6e-9, 0.8e-9, 0.4e-9, 40e-15
    cgs_n, cgd_n, cgs_p, cgd_p = cgso_n * wn, cgdo_n * wn, cgso_p * wp, cgdo_p * wp
    deck = f"""* CMOS inverter small-signal AC Bode with Miller CGDO feedthrough
Vdd vdd 0 DC {Vdd}
Vin in 0 DC {Vin} AC 1 0
Mp out in vdd vdd PM W={wp} L=1u
Mn out in 0 0 NM W={wn} L=1u
Cl out 0 {cload}
.model NM NMOS(LEVEL=1 VTO={vtn} KP={kp_n} LAMBDA={lam} CGSO={cgso_n} CGDO={cgdo_n})
.model PM PMOS(LEVEL=1 VTO=-{vtp} KP={kp_p} LAMBDA={lam} CGSO={cgso_p} CGDO={cgdo_p})
.op
.ac dec 20 1e4 1e11
.end
"""
    got = ENGINES[engine](deck)
    ng = ngspice_oracle.run(deck, vt=ospice.VT_NOM)
    assert worst(got, ng)[0][0] < 1.0
    freqs, tr = got["ac"]
    vout_ref, ivin_ref = reference.cmos_inverter_ac(
        freqs, Vdd, Vin, vtn, kp_n * (wn / 1e-6), vtp, kp_p * (wp / 1e-6),
        lam, lam, cgd_n, cgd_p, cgs_n, cgs_p, cload, Is=1e-14, Vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT,
    )
    assert np.max(np.abs(tr["v(out)"] - vout_ref) / (np.abs(vout_ref) + FLOOR)) < 1e-6
    assert np.max(np.abs(tr["i(vin)"] - ivin_ref) / (np.abs(ivin_ref) + FLOOR)) < 1e-6


def test_symbolic_sens_all_devices_against_ngspice_and_finite_differences():
    """Hold symbolic sel/devices.sel .sens derivatives in both engines to ngspice AND central finite differences."""
    def make_deck(over=None):
        p = dict(
            vdd=9.0, iin=0.15e-3, r1=1500.0, r2=3300.0, eg=1.4, gg=0.5e-3, fg=0.4, hg=200.0,
            df_is=2e-14, df_n=1.10, dz_n=1.06, dz_bv=4.7,
            mvto=0.65, mkp=150e-6, mlam=0.03, mw=24e-6, ml=2e-6,
            jvto=-2.2, jbeta=0.8e-3, jlam=0.015,
            qis=2e-15, qbf=140.0, qvaf=75.0,
        ) | (over or {})
        return f"""* multi-device symbolic .sens dual-oracle check
Vdd vdd 0 DC {p["vdd"]}
Vsense vs 0 DC 1.8
Rs vs n_df 1k
Df n_df 0 DMF
Iin 0 n1 DC {p["iin"]}
R1 vdd n1 {p["r1"]}
R2 n1 0 {p["r2"]}
Dz 0 n1 DMZ
Rd_m vdd nm 2.2k
M1 nm vs 0 0 NM W={p["mw"]} L={p["ml"]}
Vg_j gj 0 DC -0.6
Rd_j vdd nj 1.8k
J1 nj gj 0 JM
Rb vs qb 47k
Rc vdd qc 1.8k
Q1 qc qb 0 QM
E1 n_e 0 nm qc {p["eg"]}
Re1 n_e out 1k
G1 0 out nj n1 {p["gg"]}
F1 0 out Vsense {p["fg"]}
H1 n_h 0 Vsense {p["hg"]}
Rh1 n_h out 2k
Rload out 0 4.7k
.model DMF D(IS={p["df_is"]} N={p["df_n"]} IKF=4m RS=5)
.model DMZ D(IS=3e-14 N={p["dz_n"]} BV={p["dz_bv"]} IBV=3m RS=10)
.model NM NMOS(LEVEL=1 VTO={p["mvto"]} KP={p["mkp"]} LAMBDA={p["mlam"]} RD=5 RS=5)
.model JM NJF(VTO={p["jvto"]} BETA={p["jbeta"]} LAMBDA={p["jlam"]} RD=8 RS=8)
.model QM NPN(IS={p["qis"]} BF={p["qbf"]} VAF={p["qvaf"]} IKF=15m RB=80 RC=10 RE=2)
.sens v(out)
.end
"""
    deck = make_deck()
    py_s = {(it["element"], it["param"]): it["dv_dp"] for it in ospice.simulate(deck)["sens"]["items"]}
    js_s = _js_sens(deck)
    ng_s = ngspice_oracle.run(deck, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)["sens"]

    # Map (element, param, p_key, val, ngspice_raw_vector_or_None)
    # Note: ngspice .sens omits JFET model sensitivities (0 in jfetset.c) and uses slightly shifted internal BVe
    cases = [
        ("vdd", "DC", "vdd", 9.0, "v(vdd)"),
        ("iin", "DC", "iin", 0.15e-3, "v(iin)"),
        ("r1", "R", "r1", 1500.0, "v(r1)"),
        ("r2", "R", "r2", 3300.0, "v(r2)"),
        ("e1", "GAIN", "eg", 1.4, "v(e1_gain)"),
        ("g1", "GAIN", "gg", 0.5e-3, "v(g1_gain)"),
        ("f1", "GAIN", "fg", 0.4, "v(f1_gain)"),
        ("h1", "GAIN", "hg", 200.0, "v(h1_gain)"),
        ("df", "IS", "df_is", 2e-14, "v(df:is)"),
        ("df", "N", "df_n", 1.10, "v(df:n)"),
        ("dz", "N", "dz_n", 1.06, None),
        ("dz", "BV", "dz_bv", 4.7, None),
        ("m1", "VTO", "mvto", 0.65, "v(m1:vto)"),
        ("m1", "KP", "mkp", 150e-6, "v(m1:kp)"),
        ("m1", "LAMBDA", "mlam", 0.03, "v(m1:lambda)"),
        ("m1", "W", "mw", 24e-6, "v(m1_w)"),
        ("m1", "L", "ml", 2e-6, "v(m1_l)"),
        ("j1", "VTO", "jvto", -2.2, None),
        ("j1", "BETA", "jbeta", 0.8e-3, None),
        ("j1", "LAMBDA", "jlam", 0.015, None),
        ("q1", "IS", "qis", 2e-15, "v(q1:is)"),
        ("q1", "BF", "qbf", 140.0, None),
        ("q1", "VAF", "qvaf", 75.0, None),
    ]
    for el, par, key, val, ng_key in cases:
        eps = abs(val) * 1e-5
        vp = ospice.simulate(make_deck({key: val + eps}))["sens"]["v_out"]
        vm = ospice.simulate(make_deck({key: val - eps}))["sens"]["v_out"]
        fd = (vp - vm) / (2.0 * eps)
        pv, jv = py_s[(el, par)], js_s[(el, par)]
        assert abs(pv - jv) <= 1e-11 * max(1.0, abs(pv)), f"{el}.{par}: py={pv} js={jv}"
        assert abs(pv - fd) <= 5e-6 * max(1e-12, abs(fd)), f"{el}.{par}: py={pv} fd={fd}"
        if ng_key is not None:
            nv = float(ng_s[ng_key][0])
            assert abs(pv - nv) <= 1e-4 * max(1e-12, abs(nv)), f"{el}.{par}: py={pv} ngspice={nv}"
        else:
            d_p = make_deck({key: val + eps}).replace(".sens v(out)", ".op")
            d_m = make_deck({key: val - eps}).replace(".sens v(out)", ".op")
            ng_vp = float(ngspice_oracle.run(d_p, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)["op"]["v(out)"][0])
            ng_vm = float(ngspice_oracle.run(d_m, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)["op"]["v(out)"][0])
            ng_fd = (ng_vp - ng_vm) / (2.0 * eps)
            assert abs(pv - ng_fd) <= 5e-5 * max(1e-12, abs(ng_fd)), f"{el}.{par}: py={pv} ng_fd={ng_fd}"


@both
def test_tran_rc_and_rlc_step_damping_regimes_dual_oracle(engine):
    # 1. RC step response (0 -> 5 V fast 1 ps ramp)
    R_rc, C_rc, Vstep = 1.0e3, 2.0e-7, 5.0
    deck_rc = f"""* RC step transient dual-oracle
Vin in 0 PWL(0 0 1p {Vstep} 10m {Vstep})
R1 in out {R_rc}
C1 out 0 {C_rc}
.op
.tran 5u 1.0m
.end
"""
    got_rc = ENGINES[engine](deck_rc)
    ng_rc = ngspice_oracle.run(deck_rc, vt=ospice.VT_NOM)
    assert worst(got_rc, ng_rc)[0][0] < 1.0
    t_rc, tr_rc = got_rc["tran"]
    vc_ref, ir_ref = reference.rc_step_tran(t_rc, Vstep, R_rc, C_rc)
    assert np.max(np.abs(tr_rc["v(out)"] - vc_ref)) / Vstep < 5e-4
    assert np.max(np.abs(-tr_rc["i(vin)"][1:] - ir_ref[1:])) / (Vstep / R_rc) < 1e-3

    # 2. RLC step response across underdamped (R=20), critically damped (R=400), and overdamped (R=1000)
    L, C = 4.0e-3, 1.0e-7  # sqrt(L/C) = 200 ohm => critical R = 2*sqrt(L/C) = 400 ohm
    for R in (20.0, 400.0, 1000.0):
        deck_rlc = f"""* RLC step R={R}
Vin in 0 PWL(0 0 1p {Vstep} 10m {Vstep})
R1 in n1 {R}
L1 n1 vc {L}
C1 vc 0 {C}
.op
.tran 0.5u 0.4m
.end
"""
        got = ENGINES[engine](deck_rlc)
        ng = ngspice_oracle.run(deck_rlc, vt=ospice.VT_NOM)
        assert worst(got, ng)[0][0] < 1.0
        t, tr = got["tran"]
        vc_r, il_r = reference.rlc_step_tran(t, Vstep, R, L, C)
        assert np.max(np.abs(tr["v(vc)"] - vc_r)) / Vstep < 2e-3
        assert np.max(np.abs(tr["i(l1)"] - il_r)) / np.max(np.abs(il_r)) < 3e-3


@both
@pytest.mark.parametrize("method", ["trap", "gear"])
def test_tran_stiff_shockley_diode_rectifier_dual_oracle(engine, method):
    Vamp, freq, Rs, Rload, C, Is = 6.0, 500.0, 15.0, 2.5e3, 4.7e-6, 1e-14
    deck = f"""* Stiff Shockley half-wave RC envelope rectifier ({method})
Vin in 0 SIN(0 {Vamp} {freq})
Rs in anode {Rs}
D1 anode out DRECT
Rload out 0 {Rload}
Cload out 0 {C}
.model DRECT D(IS={Is} N=1.0)
.options method={method}
.op
.tran 20u 5m
.end
"""
    got = ENGINES[engine](deck)
    ng = ngspice_oracle.run(deck, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)
    ratio, detail = worst(got, ng)[0]
    assert ratio < 1.0, detail

    t, tr = got["tran"]
    vo_ref = reference.diode_rectifier_tran(t, Vamp, freq, Rs, Rload, C, Is=Is, nVt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)
    assert np.max(np.abs(tr["v(out)"] - vo_ref)) / Vamp < 2e-3


@both
def test_tran_exp_and_sffm_waveforms_dual_oracle(engine):
    deck = """* EXP (explicit and default args) + SFFM dual-oracle check
Ve1 e1 0 EXP(0.25 4.25 1.5u 2.5u 9u 4u)
Re1 e1 ce1 1k
Ce1 ce1 0 1.5n
De1 ce1 0 DM
Ve2 e2 0 EXP(0.5 3.5)
Re2 e2 0 1k
Vs1 s1 0 SFFM(1.0 2.2 80k 2.5 16k)
Rs1 s1 cs1 800
Cs1 cs1 0 1.2n
.model DM D(IS=2e-14 N=1.05 CJO=8p)
.op
.tran 0.2u 20u
.end
"""
    got = ENGINES[engine](deck)
    ng = ngspice_oracle.run(deck, vt=ospice.VT_NOM, tran_refine=64)
    ratio, detail = worst(got, ng)[0]
    assert ratio < 1.0, detail

    t, tr = got["tran"]
    assert np.max(np.abs(tr["v(e1)"] - reference.exp_wave(t, 0.25, 4.25, 1.5e-6, 2.5e-6, 9e-6, 4e-6))) < 1e-4
    assert np.max(np.abs(tr["v(e2)"] - reference.exp_wave(t, 0.5, 3.5, 0.2e-6, 0.2e-6, 0.4e-6, 0.2e-6))) < 5e-4
    assert np.max(np.abs(tr["v(s1)"] - reference.sffm_wave(t, 1.0, 2.2, 80e3, 2.5, 16e3))) < 5e-4

    # Unknown source waveforms must be refused explicitly by name rather than silently becoming constants
    bad_deck = "* unknown wave\nVbad a 0 AM(1 0.5 1k 10k 0)\nR1 a 0 1k\n.op\n.end\n"
    if engine == "python":
        with pytest.raises(ValueError, match="AM"):
            ospice.simulate(bad_deck)
    else:
        p = subprocess.run(["node", "tests/run_deck.mjs"], input=bad_deck, text=True, capture_output=True, cwd=str(ospice.HERE))
        assert p.returncode != 0 and "AM" in p.stderr


@both
@pytest.mark.parametrize("n_stages", [3, 5])
def test_tran_cmos_inverter_and_ring_oscillators_dual_oracle(engine, n_stages):
    # 1. Single CMOS inverter transient pulse switching with overlap capacitances vs ngspice
    if n_stages == 3:
        inv_deck = """* CMOS inverter pulse transient
Vdd vdd 0 DC 3.3
Vin in 0 PULSE(0 3.3 0.5n 0.15n 0.15n 1.5n 4n)
Mp out in vdd vdd PM W=20u L=1u
Mn out in 0 0 NM W=10u L=1u
Cl out 0 35f
.model NM NMOS(LEVEL=1 VTO=0.6 KP=190u LAMBDA=0.02 CGSO=1.2n CGDO=0.6n)
.model PM PMOS(LEVEL=1 VTO=-0.6 KP=95u LAMBDA=0.02 CGSO=0.8n CGDO=0.4n)
.op
.tran 0.04n 6n
.end
"""
        got_inv = ENGINES[engine](inv_deck)
        ng_inv = ngspice_oracle.run(inv_deck, vt=ospice.VT_NOM)
        assert worst(got_inv, ng_inv)[0][0] < 1.0

    # 2. N-stage hierarchical CMOS ring oscillator (UIC startup) vs ngspice AND independent state-space Radau ODE oracle
    Vdd, vtn, kp_n, wn, vtp, kp_p, wp, lam = 3.3, 0.6, 190e-6, 10e-6, 0.6, 95e-6, 20e-6, 0.02
    cgso_n, cgdo_n, cgso_p, cgdo_p, cload = 1.2e-9, 0.6e-9, 0.8e-9, 0.4e-9, 35e-15
    cgs_n, cgd_n, cgs_p, cgd_p = cgso_n * wn, cgdo_n * wn, cgso_p * wp, cgdo_p * wp
    v_init = [0.2 if k == 0 else (3.1 if k == 1 else 1.65) for k in range(n_stages)]
    stages_sp = "\n".join(f"X{k + 1} n{k + 1} n{(k + 1) % n_stages + 1} vdd INV" for k in range(n_stages))
    caps_sp = "\n".join(f"C{k + 1} n{k + 1} 0 {cload}" for k in range(n_stages))
    ic_sp = " ".join(f"V(n{k + 1})={v_init[k]}" for k in range(n_stages))
    tstop = 6.0e-9 if n_stages == 3 else 10.0e-9
    ring_deck = f"""* {n_stages}-stage CMOS ring oscillator dual-oracle check
.subckt INV in out vdd
Mp out in vdd vdd PM W={wp} L=1u
Mn out in 0 0 NM W={wn} L=1u
.ends
Vdd vdd 0 DC {Vdd}
{stages_sp}
{caps_sp}
.model NM NMOS(LEVEL=1 VTO={vtn} KP={kp_n} LAMBDA={lam} CGSO={cgso_n} CGDO={cgdo_n})
.model PM PMOS(LEVEL=1 VTO=-{vtp} KP={kp_p} LAMBDA={lam} CGSO={cgso_p} CGDO={cgdo_p})
.ic {ic_sp}
.op
.tran 0.03n {tstop}
.end
"""
    got_ring = ENGINES[engine](ring_deck)
    ng_ring = ngspice_oracle.run(ring_deck, vt=ospice.VT_NOM)
    t_r, tr_r = got_ring["tran"]
    ng_v1 = np.interp(t_r, ng_ring["tran"]["time"], ng_ring["tran"]["v(n1)"])
    ref_y = reference.cmos_ring_oscillator_tran(
        t_r, n_stages, Vdd, vtn, kp_n * (wn / 1e-6), vtp, kp_p * (wp / 1e-6),
        lam, lam, cgs_n, cgd_n, cgs_p, cgd_p, cload, v_init,
        Is=1e-14, Vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT,
    )

    # Full transient waveform agreement across multiple GHz limit cycles + oscillation period & rail-to-rail swing
    assert np.max(np.abs(tr_r["v(n1)"] - ng_v1)) / Vdd < 5e-3
    assert np.max(np.abs(tr_r["v(n1)"] - ref_y[0])) / Vdd < 1e-2
    per_got = _period_from_crossings(t_r, tr_r["v(n1)"], Vdd / 2.0)
    per_ng = _period_from_crossings(t_r, ng_v1, Vdd / 2.0)
    per_ref = _period_from_crossings(t_r, ref_y[0], Vdd / 2.0)
    assert abs(per_got - per_ng) / per_ng < 2e-3
    assert abs(per_got - per_ref) / per_ref < 2e-3
    late = tr_r["v(n1)"][len(t_r) // 2:]
    assert float(np.max(late) - np.min(late)) > 0.85 * Vdd
