"""Differential verification of ospice against closed-form theory, variational co-content, and the browser engine."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import sel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
        vd_ref, _ = reference.diode_resistor_op(vsrc, r, Is=1e-14, nVt=ospice.VT_300K, gmin=ospice.GMIN_DEFAULT)
        assert abs(vd_got - vd_ref) < 1e-11
        assert op["worst_kcl"] < 1e-12


def test_variational_cocontent_matches_mna_op():
    """Millar's co-content Selection (@[v: [N]] cocontent(v)) must equal MNA .op to machine precision."""
    # Two-node nonlinear ladder: 5V -> 1k -> n0 -> D1 -> n1 -> 2k -> GND, plus n0 -> 4k -> GND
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
        N=2,
        G=np.zeros((2, 2)),
        Ggnd=np.array([1e-3 + 0.25e-3 + ospice.GMIN_DEFAULT, 0.5e-3 + ospice.GMIN_DEFAULT]),
        Iext=np.array([5.0 * 1e-3, 0.0]),
        Ad=np.array([[1.0, -1.0]]),
        Voff_d=np.array([0.0]),
        Is_d=np.array([2e-14]),
        nVt_d=np.array([ospice.VT_300K]),
        gmin=ospice.GMIN_DEFAULT,
    ))
    sol = p.run("op")
    assert sol.converged
    v_var = np.asarray(sol.value, dtype=np.float64)
    assert abs(v_var[0] - mna["v(n0)"]) < 1e-9
    assert abs(v_var[1] - mna["v(n1)"]) < 1e-9


def test_rlc_ac_bode_against_exact_transfer_function():
    R, L, C = 50.0, 2.5e-3, 1.0e-6
    deck = f"""* Series RLC bandpass AC sweep
Vin in 0 DC 0 AC 1 0
L1 in mid {L}
C1 mid out {C}
R1 out 0 {R}
.ac dec 30 200 50k
.end"""
    ac = ospice.simulate(deck)["ac"]
    exact = reference.rlc_bandpass_ac(ac["freq"], R, L, C)
    rel_err = np.max(np.abs(ac["traces"]["v(out)"] - exact)) / np.max(np.abs(exact))
    assert rel_err < 1e-9


def test_rlc_underdamped_step_tran_against_analytical_ode():
    R, L, C = 20.0, 4.0e-3, 1.0e-6
    deck = f"""* Underdamped series RLC step response
Vin in 0 PWL(0 0 1n 5 10m 5)
R1 in n1 {R}
L1 n1 vc {L}
C1 vc 0 {C}
.tran 0.5u 1.0m
.end"""
    tr = ospice.simulate(deck)["tran"]
    vc_ref, il_ref = reference.rlc_step_tran(tr["time"], 5.0, R, L, C)
    # 2nd-order Trapezoidal integration with dt = 0.5 us (w0*dt ~ 0.008) tracks exact ODE within 2e-3
    assert np.max(np.abs(tr["traces"]["v(vc)"] - vc_ref)) / 5.0 < 2e-3
    assert np.max(np.abs(-tr["traces"]["i(vin)"] - il_ref)) / np.max(il_ref) < 3e-3
    assert tr["worst_kcl"] < 1e-11


def test_cmos_inverter_switching_midpoint_against_shichman_hodges():
    # With symmetric kp_n = kp_p, |Vto_n| = |Vto_p|, and symmetric lambda_n = lambda_p > 0,
    # exact symmetry puts V_out(V_M) = V_M = Vdd / 2 with I_D = 0.5 * kp * (V_M - Vtn)^2 * (1 + lambda * V_M).
    Vdd, vtn, kpn, vtp, kpp, lam = 3.3, 0.65, 180e-6 * 12, 0.65, 90e-6 * 24, 0.02
    vm_exact, id_lam0 = reference.cmos_inverter_vm(Vdd, vtn, kpn, vtp, kpp)
    id_exact = id_lam0 * (1.0 + lam * vm_exact)
    deck = f"""* Symmetric-kp CMOS inverter at V_in = V_M
Vdd vdd 0 DC {Vdd}
Vin in 0 DC {vm_exact}
Mp out in vdd vdd PM W=24u L=1u
Mn out in 0 0 NM W=12u L=1u
.model NM NMOS(VTO={vtn} KP=180u LAMBDA={lam})
.model PM PMOS(VTO=-{vtp} KP=90u LAMBDA={lam})
.op
.end"""
    op = ospice.simulate(deck)["op"]["values"]
    assert abs(op["v(out)"] - vm_exact) < 1e-6
    assert abs(-op["i(vdd)"] - id_exact) / id_exact < 1e-6


def test_bjt_common_emitter_bias_against_ebers_moll_reference():
    Vcc, Vbb, Rb, Rc, Is, bf, br = 12.0, 2.4, 33e3, 2.2e3, 1e-15, 150.0, 2.0
    vb_ref, vc_ref = reference.bjt_ce_op(Vcc, Rb, Vbb, Rc, Is, bf, br, ospice.VT_300K)
    deck = f"""* NPN DC bias check
Vcc vcc 0 DC {Vcc}
Vbb vbb 0 DC {Vbb}
Rb vbb base {Rb}
Rc vcc col {Rc}
Q1 col base 0 QMOD
.model QMOD NPN(IS={Is} BF={bf} BR={br})
.op
.end"""
    op = ospice.simulate(deck)["op"]["values"]
    assert abs(op["v(base)"] - vb_ref) < 1e-7
    assert abs(op["v(col)"] - vc_ref) < 1e-5


def test_browser_js_engine_matches_python_sel_engine():
    """viewer/spice.mjs + viewer/devices.sel.mjs (from sel2metal) must match ospice.py across .dc, .ac, and .tran."""
    decks = [
        """* Bridge tran parity
Vin p 0 SIN(0 5 200)
R1 p a 20
D1 a out DM
C1 out 0 10u
Rl out 0 1k
.model DM D(IS=1e-14 N=1.05 CJO=8p)
.tran 100u 5m
.end""",
        """* CMOS DC parity
Vdd vdd 0 DC 3.3
Vin in 0 DC 0
Mp out in vdd vdd PM W=20u L=1u
Mn out in 0 0 NM W=10u L=1u
.model NM NMOS(VTO=0.6 KP=160u LAMBDA=0.02)
.model PM PMOS(VTO=-0.6 KP=80u LAMBDA=0.02)
.dc Vin 0 3.3 0.33
.end""",
        """* RLC AC parity
Vin in 0 DC 0 AC 1 0
L1 in m 2m
C1 m out 1u
R1 out 0 40
.ac dec 10 100 50k
.end""",
    ]
    node_script = """
import {simulate} from './viewer/spice.mjs';
import fs from 'node:fs';
const decks = JSON.parse(fs.readFileSync(0, 'utf8'));
const out = decks.map(d => {
  const r = simulate(d).primary;
  if (r.kind === 'ac') return {kind: 'ac', v: Array.from(r.magDb['v(out)']), ph: Array.from(r.phaseDeg['v(out)'])};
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
            assert np.max(np.abs(np.asarray(js_r["v"]) - py_db)) < 1e-10
        else:
            assert np.max(np.abs(np.asarray(js_r["v"]) - py_r["traces"]["v(out)"])) < 1e-10


def test_ensemble_sel_dynamics_conserves_kcl():
    cfg = dict(ospice.RECTIFIER_MC, M=64, steps=15)
    last_q = None
    for _, _, q, worst in ospice.evolve(cfg, 8):
        assert worst < 2e-2
        last_q = q
    assert last_q is not None and float(np.mean(last_q[2])) > 0.5
