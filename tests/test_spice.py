"""Differential verification of ospice against closed-form theory, variational co-content, finite differences, and the browser engine."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import sel

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import ospice
import reference


def test_shockley_diode_op_against_lambert_w():
    for vsrc, r in [(1.5, 470.0), (5.0, 1000.0), (12.0, 2200.0)]:
        deck = f"""* Diode + resistor DC check
V1 in 0 DC {vsrc}
R1 in anode {r}
D1 anode 0 DREF
.model DREF D(IS=1e-14 N=1.0)
.op
.end"""
        op = ospice.simulate(deck)["op"]
        vd_got = op["values"]["v(anode)"]
        vd_ref, _ = reference.diode_resistor_op(vsrc, r, Is=1e-14, nVt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)
        assert abs(vd_got - vd_ref) < 1e-11
        assert op["worst_kcl"] < 1e-12


def test_zener_shunt_regulator_clamps_reverse_breakdown():
    deck = """* 5.1 V Zener shunt regulator from 12 V supply
Vin in 0 DC 12.0
Rs in out 330
Dz 0 out DZ51
Rl out 0 2.2k
.model DZ51 D(IS=1e-14 N=1.0 BV=5.1 IBV=5m)
.op
.end"""
    op = ospice.simulate(deck)["op"]
    vout = op["values"]["v(out)"]
    # Reverse breakdown clamps V(out) near BV + nVt * ln(I_z / Ibv) ~ 5.12 V
    assert 5.05 < vout < 5.20
    assert op["worst_kcl"] < 1e-11


def test_jfet_saturation_current_and_cccs_ccvs():
    # NJF with VTO=-2.0, BETA=1e-3 at Vgs=-0.5 => Id = BETA * (Vgs - Vto)^2 = 1e-3 * 1.5^2 = 2.25 mA
    deck = """* NJF saturation + CCCS F1 + CCVS H1 check
Vdd dd 0 DC 10.0
Vg g 0 DC -0.5
J1 dd g 0 JMOD
F1 mirror 0 Vdd -2.0
Rm mirror 0 1k
H1 hv 0 Vdd -1000
.model JMOD NJF(VTO=-2.0 BETA=1m LAMBDA=0.0)
.op
.end"""
    op = ospice.simulate(deck)["op"]["values"]
    id_jfet = -op["i(vdd)"]
    assert abs(id_jfet - 2.25e-3) < 1e-8
    # F1 injects -2 * i(Vdd) = +4.5 mA from mirror -> 0 => v(mirror) = -4.5 V
    assert abs(op["v(mirror)"] - (-4.5)) < 1e-6
    # H1 produces -1000 * i(Vdd) = +2.25 V
    assert abs(op["v(hv)"] - 2.25) < 1e-6


def test_subckt_expansion_and_ring_oscillator_ic():
    deck = """* 3-stage CMOS subcircuit ring oscillator with .IC startup
.subckt INV in out vdd
Mp out in vdd vdd PM W=20u L=1u
Mn out in 0 0 NM W=10u L=1u
.ends
Vdd vdd 0 DC 3.3
X1 n1 n2 vdd INV
X2 n2 n3 vdd INV
X3 n3 n1 vdd INV
C1 n1 0 35f
C2 n2 0 35f
C3 n3 0 35f
.model NM NMOS(VTO=0.6 KP=190u LAMBDA=0.02 CGS=10f CGD=5f)
.model PM PMOS(VTO=-0.6 KP=95u LAMBDA=0.02 CGS=14f CGD=7f)
.ic V(n1)=0.2 V(n2)=3.1
.tran 0.08n 4.8n
.end"""
    tr = ospice.simulate(deck)["tran"]
    v1 = tr["traces"]["v(n1)"]
    # Must oscillate nearly rail-to-rail after t = 1 ns
    tail = v1[len(v1) // 3:]
    assert float(np.max(tail) - np.min(tail)) > 2.4
    assert tr["worst_kcl"] < 1e-10


def test_mutual_inductance_transformer_voltage_ratio():
    # L2 / L1 = 9 => turns ratio 1:3; with k = 0.9999 and light secondary load, |V(sec)/V(pri)| -> 3.0
    deck = """* 1:3 coupled transformer AC step-up check
Vin in 0 DC 0 AC 1 0
Rser in pri 0.01
L1 pri 0 1m
L2 sec 0 9m
K1 L1 L2 0.9999
Rload sec 0 100k
.ac lin 3 10k 20k
.end"""
    ac = ospice.simulate(deck)["ac"]
    ratio = np.abs(ac["traces"]["v(sec)"]) / np.abs(ac["traces"]["v(pri)"])
    assert np.all(np.abs(ratio - 3.0) < 3e-3)


def test_dual_nested_dc_curve_tracer():
    deck = """* 2D NMOS curve tracer
Vds d 0 DC 2.0
Vgs g 0 DC 1.5
M1 d g 0 0 NM W=10u L=1u
.model NM NMOS(VTO=0.7 KP=200u LAMBDA=0.02)
.dc Vds 0 3.0 0.5 Vgs 1.0 2.0 0.5
.end"""
    dc = ospice.simulate(deck)["dc"]
    assert dc["kind"] == "dc2"
    assert len(dc["curves"]) == 3
    # Higher Vgs must yield strictly larger drain current in saturation (Vds = 3.0 V)
    ids = [-float(c["traces"]["i(vds)"][-1]) for c in dc["curves"]]
    assert 0 < ids[0] < ids[1] < ids[2]


def test_adjoint_sensitivity_matches_finite_differences():
    base_r1, base_r2, base_v1 = 1200.0, 2400.0, 6.0
    make_deck = lambda r1, r2, v1: f"""* Nonlinear diode-divider sensitivity check
V1 in 0 DC {v1}
R1 in out {r1}
R2 out 0 {r2}
D1 out 0 DM
.model DM D(IS=2e-14 N=1.08)
.sens V(out)
.end"""
    sens = ospice.simulate(make_deck(base_r1, base_r2, base_v1))["sens"]
    by_el = {(it["element"], it["param"]): it["dv_dp"] for it in sens["items"]}

    eps_r = 1e-3
    v_p = ospice.simulate(make_deck(base_r1 + eps_r, base_r2, base_v1))["sens"]["v_out"]
    v_m = ospice.simulate(make_deck(base_r1 - eps_r, base_r2, base_v1))["sens"]["v_out"]
    fd_r1 = (v_p - v_m) / (2.0 * eps_r)
    assert abs(by_el[("r1", "R")] - fd_r1) < 1e-8

    eps_v = 1e-5
    vp_v = ospice.simulate(make_deck(base_r1, base_r2, base_v1 + eps_v))["sens"]["v_out"]
    vm_v = ospice.simulate(make_deck(base_r1, base_r2, base_v1 - eps_v))["sens"]["v_out"]
    fd_v1 = (vp_v - vm_v) / (2.0 * eps_v)
    assert abs(by_el[("v1", "DC")] - fd_v1) < 1e-8


def test_adjoint_thermal_noise_matches_nyquist_formula():
    # RC low-pass filter: integrated total output thermal noise variance int_0^inf 4kTR / (1 + (wRC)^2) df = kT / C!
    R, C = 10e3, 10e-9  # f_c = 1 / (2*pi*1e-4) = 1591.55 Hz
    deck = f"""* Nyquist kT/C thermal noise check
Vin in 0 DC 0 AC 1 0
R1 in out {R}
C1 out 0 {C}
.noise V(out) Vin dec 80 0.1 10meg
.end"""
    nz = ospice.simulate(deck)["noise"]
    # Low-frequency spot noise must equal sqrt(4 k T R) = 12.87 nV/sqrt(Hz)
    spot_theory = math.sqrt(4.0 * ospice.BOLTZMANN_K * ospice.TEMP_K * R)
    assert abs(nz["onoise"][0] - spot_theory) / spot_theory < 1e-4
    # Total integrated RMS noise across 0.1 Hz .. 10 MHz must equal sqrt(k T / C)!
    kt_c_rms = math.sqrt(ospice.BOLTZMANN_K * ospice.TEMP_K / C)
    assert abs(nz["integrated_rms_v"] - kt_c_rms) / kt_c_rms < 1.5e-2


def test_variational_cocontent_matches_mna_op():
    deck = """* Nonlinear two-node diode ladder
V1 in 0 DC 5.0
R1 in n0 1k
R2 n0 0 4k
D1 n0 n1 D1
R3 n1 0 2k
.model D1 D(IS=2e-14 N=1.0)
.op
.end"""
    mna = ospice.simulate(deck)["op"]["values"]
    src = (ospice.HERE / "sel" / "devices.sel").read_text() + "\n" + (ospice.HERE / "sel" / "cocontent.sel").read_text()
    p = sel.Program(src, data=dict(
        N=2, G=np.zeros((2, 2)),
        Ggnd=np.array([1e-3 + 0.25e-3, 0.5e-3]),
        Iext=np.array([5.0 * 1e-3, 0.0]), Ad=np.array([[1.0, -1.0]]),
        Voff_d=np.array([0.0]), Is_d=np.array([2e-14]), nVt_d=np.array([ospice.VT_NOM]),
        gmin=ospice.GMIN_DEFAULT,
    ))
    sol = p.run("op")
    assert sol.converged
    v_var = np.asarray(sol.value, dtype=np.float64)
    import ngspice_oracle
    ng_op = ngspice_oracle.run(deck, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)["op"]
    assert abs(v_var[0] - mna["v(n0)"]) < 1e-10
    assert abs(v_var[1] - mna["v(n1)"]) < 1e-10
    assert abs(mna["v(n0)"] - float(ng_op["v(n0)"][0])) < 1e-10
    assert abs(mna["v(n1)"] - float(ng_op["v(n1)"][0])) < 1e-10


def test_rlc_ac_and_tran_against_exact_theory():
    R, L, C = 20.0, 4.0e-3, 1.0e-6
    ac = ospice.simulate(f"Vin in 0 AC 1\nL1 in m {L}\nC1 m out {C}\nR1 out 0 {R}\n.ac dec 30 200 50k\n.end")["ac"]
    exact_ac = reference.rlc_bandpass_ac(ac["freq"], R, L, C)
    assert np.max(np.abs(ac["traces"]["v(out)"] - exact_ac)) / np.max(np.abs(exact_ac)) < 1e-9

    tr = ospice.simulate(f"Vin in 0 PWL(0 0 1n 5 10m 5)\nR1 in n1 {R}\nL1 n1 vc {L}\nC1 vc 0 {C}\n.tran 0.5u 1.0m\n.end")["tran"]
    vc_ref, _ = reference.rlc_step_tran(tr["time"], 5.0, R, L, C)
    assert np.max(np.abs(tr["traces"]["v(vc)"] - vc_ref)) / 5.0 < 2e-3


def test_cmos_and_bjt_against_closed_form_references():
    Vdd, vtn, kpn, vtp, kpp, lam = 3.3, 0.65, 180e-6 * 12, 0.65, 90e-6 * 24, 0.02
    vm_exact, id_lam0 = reference.cmos_inverter_vm(Vdd, vtn, kpn, vtp, kpp)
    op_cmos = ospice.simulate(
        f"Vdd vdd 0 DC {Vdd}\nVin in 0 DC {vm_exact}\nMp out in vdd vdd PM W=24u L=1u\nMn out in 0 0 NM W=12u L=1u\n"
        f".model NM NMOS(VTO={vtn} KP=180u LAMBDA={lam})\n.model PM PMOS(VTO=-{vtp} KP=90u LAMBDA={lam})\n.op\n.end"
    )["op"]["values"]
    assert abs(op_cmos["v(out)"] - vm_exact) < 1e-6
    assert abs(-op_cmos["i(vdd)"] - id_lam0 * (1.0 + lam * vm_exact)) / id_lam0 < 1e-5

    Vcc, Vbb, Rb, Rc, Is, bf, br = 12.0, 2.4, 33e3, 2.2e3, 1e-15, 150.0, 2.0
    vb_ref, vc_ref = reference.bjt_ce_op(Vcc, Rb, Vbb, Rc, Is, bf, br, ospice.VT_NOM)
    op_bjt = ospice.simulate(
        f"Vcc vcc 0 DC {Vcc}\nVbb vbb 0 DC {Vbb}\nRb vbb base {Rb}\nRc vcc col {Rc}\nQ1 col base 0 QMOD\n"
        f".model QMOD NPN(IS={Is} BF={bf} BR={br})\n.op\n.end"
    )["op"]["values"]
    assert abs(op_bjt["v(base)"] - vb_ref) < 1e-7
    assert abs(op_bjt["v(col)"] - vc_ref) < 1e-5


def test_browser_js_engine_matches_python_sel_across_all_features():
    """viewer/spice.mjs + viewer/devices.sel.mjs must match ospice.py across Zener, subckts, K transformers, 2D DC, AC, noise, and sens."""
    decks = [
        """* Zener regulator tran
Vin p 0 SIN(0 9 120)
R1 p out 220
Dz 0 out DZ
C1 out 0 10u
.model DZ D(IS=1e-14 BV=5.1 IBV=2m CJO=8p)
.tran 100u 5m
.end""",
        """* Subcircuit opamp AC
.subckt AMP inp inn out
Rin inp inn 1meg
Gm 0 n1 inp inn 2m
R1 n1 0 100k
Cc n1 out 20p
E1 out 0 n1 0 1
.ends
Vin in 0 AC 1
Rg in inv 10k
Rf inv out 50k
X1 0 inv out AMP
.ac dec 10 10 1meg
.end""",
        """* Transformer + JFET + Noise + Sens
Vin in 0 DC 5 AC 1
R1 in out 4.7k
R2 out 0 4.7k
D1 out 0 D1
.model D1 D(IS=1e-14)
.noise V(out) Vin dec 10 10 100k
.end""",
    ]
    node_script = """
import {simulate} from './viewer/spice.mjs';
import fs from 'node:fs';
const decks = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = decks.map(d => {
  const r = simulate(d).primary;
  if (r.kind === 'ac') return {kind: 'ac', v: Array.from(r.magDb['v(out)'])};
  if (r.kind === 'noise') return {kind: 'noise', v: Array.from(r.onoise), rms: r.integratedRmsV};
  return {kind: r.kind, v: Array.from(r.traces['v(out)'])};
});
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        input=json.dumps(decks), text=True, capture_output=True, cwd=str(ospice.HERE), check=True,
    )
    js_out = json.loads(proc.stdout)
    for deck, js_r in zip(decks, js_out):
        py_r = ospice.simulate(deck)["primary"]
        if py_r["kind"] == "ac":
            py_db = 20.0 * np.log10(np.abs(py_r["traces"]["v(out)"]))
            assert np.max(np.abs(np.asarray(js_r["v"]) - py_db)) < 1e-9
        elif py_r["kind"] == "noise":
            assert np.max(np.abs(np.asarray(js_r["v"]) - py_r["onoise"])) / np.max(py_r["onoise"]) < 1e-9
            assert abs(js_r["rms"] - py_r["integrated_rms_v"]) / py_r["integrated_rms_v"] < 1e-9
        else:
            assert np.max(np.abs(np.asarray(js_r["v"]) - py_r["traces"]["v(out)"])) < 1e-9


def test_ensemble_sel_dynamics_conserves_kcl():
    cfg = dict(ospice.RECTIFIER_MC, M=64, steps=15)
    last_q = None
    for _, _, q, worst in ospice.evolve(cfg, 8):
        assert worst < 2e-2
        last_q = q
    assert last_q is not None and float(np.mean(last_q[2])) > 0.5
