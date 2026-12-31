# device-models

constitutive current and terminal-charge equations for nonlinear semiconductor devices, differentiated symbolically to produce exact modified nodal analysis jacobian stamps and dc parameter sensitivities.

## state

- diode parameters (`IS`, `N`, `RS`, `BV`, `IBV`, `IKF`, `ISR`, `NR`, `CJO`, `VJ`, `M`, `TT`, `EG`, `XTI`, `KF`, `AF`), with `area`, `m`, `temp`, and `dtemp` per instance
- level-1 and continuous-inversion `LEVEL=44` mosfet parameters (`VTO`, `KP`, `GAMMA`, `PHI`, `LAMBDA`, `ETA`, `UCRIT`, `COX`, `TOX`, `UO`, `NSUB`, `W`, `L`, `LD`, `RD`, `RS`, `RSH`, bulk junction and overlap capacitances, `KF`, `AF`, `NLEV`)
- jfet parameters (`VTO`, `BETA`, `LAMBDA`, `IS`, `CGS`, `CGD`, `PB`, `KF`, `AF`)
- gummel-poon bjt parameters (`IS`, `BF`, `BR`, `NF`, `NR`, `VAF`, `VAR`, `IKF`, `IKR`, `ISE`, `NE`, `ISC`, `NC`, `RB`, `RC`, `RE`, junction capacitances, `TF`, `TR`, `XTF`, `VTF`, `ITF`, `XCJC`, `CJS`, `SUBS`, `EG`, `XTI`, `XTB`, `KF`, `AF`)

## capabilities

- evaluate Shockley forward conduction, high-injection knee, recombination, Zener reverse breakdown, and depletion plus transit-time diode charges together with their exact symbolic voltage and parameter derivatives in `sel/devices.sel`:

```math
\begin{aligned}
I_{D,z}(v) &= I_S\big(\mathrm{lim\_exp}(v / nV_T) - 1\big) - \mathbf{1}_{B_V \gt 0}\,I_{BV}\,\mathrm{lim\_exp}\!\left(-\frac{v + B_V}{nV_T}\right) + g_{\min} v, \qquad g_d(v) = \frac{\partial I_{D,z}}{\partial v} \\
Q_D(v) &= \tau_T I_{D,z}(v)\big|_{g_{\min}=0} + Q_{\mathrm{dep}}(v; C_{J0}, \phi_0, m_j), \qquad C_d(v) = \frac{\partial Q_D}{\partial v}
\end{aligned}
```

```sel
diode_i_z(v, Is, nVt, bv, ibv, hasBv, gmin) =
  Is * (lim_exp(v / nVt) - 1.0) -
  (hasBv > 0.5) * ibv * lim_exp((0.0 - (v + bv)) / nVt) +
  gmin * v

diode_g_z(v, Is, nVt, bv, ibv, hasBv, gmin) = '[v] diode_i_z(v, Is, nVt, bv, ibv, hasBv, gmin)
diode_q_z(v, Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv) =
  tt * diode_i_z(v, Is, nVt, bv, ibv, hasBv, 0.0) + diode_q_dep(v, cj0, phi0, mj)
diode_c_z(v, Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv) = '[v] diode_q_z(v, Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv)
```

- evaluate level-1 mosfet drain current with body effect, bulk junction currents, and junction, overlap, and Meyer oxide capacitances
- evaluate `LEVEL=44` continuous-inversion mosfet current smoothly across subthreshold weak inversion (`n * 60 mV/dec` within `2%` at `300 K`) and velocity-saturated strong inversion with drain-induced barrier lowering, deriving all 16 Ward-Dutton mosfet transcapacitances symbolically from terminal charges `(QG, QD, QS, QB)` whose sum is zero by construction:

```math
\begin{aligned}
I_{DS}(V_G, V_D, V_S, V_B) &= 2 n \beta U_T^2 \frac{i_f - i_r}{\sqrt{1 + \big(2 U_T i_{vc}(i_f - i_r) / (q_{\max} + 1)\big)^2}}\big(1 + \lambda |V_{DS}|_{\varepsilon}\big) \\
Q_G &= -(Q_D + Q_S + Q_B), \qquad C_{ab} = \frac{\partial Q_a}{\partial V_b}, \qquad a, b \in \{G, D, S, B\}
\end{aligned}
```

```sel
ekv_ids(vg, vd, vs, vb, vto, phi, gam, beta, lam, eta, ivc, ut) =
  2.0 * ekv_n(sq, gam) * beta * ut * ut * ekv_core((vp - (vs - vb)) / ut, (vp - (vd - vb)) / ut, 2.0 * ut * ivc) *
  (1.0 + lam * soft_abs(vd - vs))
  where sq = ekv_sq(ekv_vgp(ekv_vgx(vg, vd, vs, vb, vto, phi, gam, eta)), gam)
        vp = sq * sq - phi

ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) =
  0.0 - ekv_qd(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
      - ekv_qs(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
      - ekv_qb(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
ekv_cgg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) = '[vg] ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
ekv_cgd(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) = '[vd] ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
```

- evaluate n-channel and p-channel jfet drain current, gate-junction leakage, and depletion capacitances
- evaluate npn and pnp Gummel-Poon bjt transport currents, high-level injection base-charge knee, Early effect, internal terminal resistances, bias-dependent transit time (`XTF`, `VTF`, `ITF`), split base-collector capacitance (`XCJC`), and substrate capacitance [partial: base resistance `RB` is constant; `IRB`, and `RBM` below `RB`, are refused by name]:

```math
\begin{aligned}
q_b^{-1} &= \frac{2\,q_1^{-1}}{1 + \sqrt{1 + 4(i_f / I_{KF} + i_r / I_{KR})}}, \qquad q_1^{-1} = \max(0.2,\ 1 - V_{BC}/V_{AF} - V_{BE}/V_{AR}) \\
I_C &= (i_f - i_r) q_b^{-1} - \frac{i_r}{\beta_R} - i_{sc} - g_{\min} V_{BC}, \qquad I_B = \frac{i_f}{\beta_F} + i_{se} + \frac{i_r}{\beta_R} + i_{sc} + g_{\min}(V_{BE} + V_{BC})
\end{aligned}
```

```sel
bjt_inv_qb(vbe, vbc, Is, vf, vr, iva, ivb, ikf, ikr) =
  2.0 * inv_q1 / (1.0 + sqrt(max(1e-6, 1.0 + 4.0 * (ikf * bjt_if(vbe, Is, vf) + ikr * bjt_ir(vbc, Is, vr)))))
  where inv_q1 = max(0.2, 1.0 - vbc * iva - vbe * ivb)

bjt_ic(vbe, vbc, Is, vf, vr, bf, br, iva, ivb, ikf, ikr, ise, ve, isc, vc, gmin) =
  (bjt_if(vbe, Is, vf) - bjt_ir(vbc, Is, vr)) * bjt_inv_qb(vbe, vbc, Is, vf, vr, iva, ivb, ikf, ikr) -
  bjt_ir(vbc, Is, vr) / br - bjt_ir(vbc, isc, vc) - gmin * vbc
```

- differentiate device currents symbolically with respect to model parameters (`'[Is]`, `'[nVt]`, `'[bv]`, `'[vt]`, `'[kp]`, `'[lam]`, `'[vto]`, `'[beta]`, `'[bf]`, `'[iva]`, `'[ivc]`) for exact dc `.sens` adjoint sensitivities across `D`, `M`, `J`, and `Q`
- scale device saturation currents, junction potentials, mobilities, and threshold voltages to `.temp`, `.options temp`/`tnom`, and per-instance `temp`/`dtemp` matching `ngspice` [partial: one operating temperature per run: a `.temp` list is refused by name]
- evaluate Millar variational dc co-content (`sel/cocontent.sel`) whose Newton stationary point matches both the modified nodal analysis operating point and `ngspice` within `1e-10 V`:

```math
\hat{\mathbf{v}} = \arg\min_{\mathbf{v} \in \mathbb{R}^N} \left[ \frac{1}{4}\sum_{i,j} G_{ij}(v_i - v_j)^2 + \frac{1}{2}\sum_i G_{\mathrm{gnd},i} v_i^2 + \sum_k \int_0^{(\mathbf{A}_d \mathbf{v})_k + V_{\mathrm{off},k}} I_{D,k}(u)\,du - \sum_i I_{\mathrm{ext},i} v_i \right]
```

```sel
cocontent(v) =
  0.25 * (+[i, j] G[i, j] * (v[i] - v[j])^2) +
  0.5  * (+[i] Ggnd[i] * v[i]^2) +
  (+[k] diode_J((+[i] Ad[k, i] * v[i]) + Voff_d[k], Is_d[k], nVt_d[k], gmin)) -
  (+[i] Iext[i] * v[i])

op = @[v: [N]] cocontent(v)
op via newton
```

- support foundry `BSIM3`, `BSIM4`, or `PSP` compact mosfet model cards [not-implemented: only level-1 and continuous-inversion `LEVEL=44` mosfet models exist; other `LEVEL` numbers are refused by name]

## interfaces

exposes:
- compiled scalar and vectorized device evaluators and symbolic voltage and parameter partial derivatives for both reference and browser solvers
- batched WebGPU device kernels for parallel Monte Carlo ensembles

depends on:
- symbolic differentiation of `sel/devices.sel` during code generation

## invariants

- every conductance, parameter sensitivity, and transcapacitance stamp equals the exact symbolic partial derivative of its constitutive current or terminal charge equation
- every model parameter that `ngspice` acts on and these models lack is refused by name unless it is given at its harmless default, in both engines alike [partial: both silently ignore at least `TBF1`, `TRB1`, `TRE1`, and `TNF1` on a bjt and `VTOTC` and `BETATCE` on a jfet, and then differ from `ngspice` away from `27 C`]
- the 16 `LEVEL=44` mosfet transcapacitances satisfy charge conservation (`sum_i C_ij = 0`) and conserve isolated charge-pump nodal charge within `1e-14 C` over `1,000` switching cycles
