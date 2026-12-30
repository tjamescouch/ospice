# device-models

constitutive current and terminal-charge equations for nonlinear semiconductor devices, differentiated symbolically to produce exact modified nodal analysis jacobian stamps.

## state

- diode parameters (`IS`, `N`, `RS`, `BV`, `IBV`, `IKF`, `ISR`, `NR`, `CJO`, `VJ`, `M`, `TT`, `EG`, `XTI`, `KF`, `AF`), with `area`, `m`, `temp`, and `dtemp` per instance
- level-1 and continuous-inversion `LEVEL=44` mosfet parameters (`VTO`, `KP`, `GAMMA`, `PHI`, `LAMBDA`, `ETA`, `UCRIT`, `COX`, `TOX`, `UO`, `NSUB`, `W`, `L`, `LD`, `RD`, `RS`, `RSH`, bulk junction and overlap capacitances, `KF`, `AF`, `NLEV`)
- jfet parameters (`VTO`, `BETA`, `LAMBDA`, `IS`, `CGS`, `CGD`, `PB`, `KF`, `AF`)
- gummel-poon bjt parameters (`IS`, `BF`, `BR`, `NF`, `NR`, `VAF`, `VAR`, `IKF`, `IKR`, `ISE`, `NE`, `ISC`, `NC`, `RB`, `RC`, `RE`, junction capacitances, `TF`, `TR`, `XTF`, `VTF`, `ITF`, `XCJC`, `CJS`, `SUBS`, `EG`, `XTI`, `XTB`, `KF`, `AF`)

## capabilities

- evaluate Shockley forward conduction, high-injection knee, recombination, Zener reverse breakdown, and depletion plus transit-time diode charges together with their exact voltage derivatives
- evaluate level-1 mosfet drain current with body effect, bulk junction currents, and junction, overlap, and Meyer oxide capacitances
- evaluate `LEVEL=44` continuous-inversion mosfet current smoothly across subthreshold weak inversion (`n * 60 mV/dec` within `2%` at `300 K`) and velocity-saturated strong inversion with drain-induced barrier lowering
- derive all 16 Ward-Dutton mosfet transcapacitances symbolically from terminal charges `(QG, QD, QS, QB)`
- evaluate n-channel and p-channel jfet drain current, gate-junction leakage, and depletion capacitances
- evaluate npn and pnp Gummel-Poon bjt transport currents, high-level injection base-charge knee, Early effect, internal terminal resistances, bias-dependent transit time (`XTF`, `VTF`, `ITF`), split base-collector capacitance (`XCJC`), and substrate capacitance [partial: base resistance `RB` is constant; `IRB`, and `RBM` below `RB`, are refused by name]
- scale device saturation currents, junction potentials, mobilities, and threshold voltages to `.temp`, `.options temp`/`tnom`, and per-instance `temp`/`dtemp` matching `ngspice` [partial: one operating temperature per run: a `.temp` list is refused by name. `LEVEL=44` scales its thermal voltage and junctions only, not `VTO`, `KP`, or `PHI`, so its strong-inversion current is the same at `27 C` and `85 C` where level 1 loses `18 %`]
- evaluate Millar variational dc co-content whose stationary point matches the modified nodal analysis operating point within `1e-10 V` [partial: measured `2e-11 V`, but the test only requires `1e-9 V`]
- support foundry `BSIM3`, `BSIM4`, or `PSP` compact mosfet model cards [not-implemented: only level-1 and continuous-inversion `LEVEL=44` mosfet models exist; other `LEVEL` numbers are refused by name]

## interfaces

exposes:
- compiled scalar and vectorized device evaluators and symbolic partial derivatives for both reference and browser solvers
- batched WebGPU device kernels for parallel Monte Carlo ensembles

depends on:
- symbolic differentiation of `sel/devices.sel` during code generation

## invariants

- every conductance and transcapacitance stamp equals the exact symbolic partial derivative of its constitutive current or terminal charge equation
- every model parameter that `ngspice` acts on and these models lack is refused by name unless it is given at its harmless default, in both engines alike [partial: both silently ignore at least `TBF1`, `TRB1`, `TRE1`, and `TNF1` on a bjt and `VTOTC` and `BETATCE` on a jfet, and then differ from `ngspice` away from `27 C`]
- the 16 `LEVEL=44` mosfet transcapacitances satisfy charge conservation (`sum_i C_ij = 0`) and conserve isolated charge-pump nodal charge within `1e-14 C` over `1,000` switching cycles
