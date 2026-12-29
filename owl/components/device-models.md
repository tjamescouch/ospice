# device-models

constitutive current and terminal-charge equations for nonlinear semiconductor devices, differentiated symbolically to produce exact modified nodal analysis jacobian stamps.

## state

- diode parameters (`IS`, `N`, `RS`, `BV`, `IBV`, `IKF`, `ISR`, `NR`, `CJO`, `VJ`, `M`, `TT`, `EG`, `XTI`, `KF`, `AF`)
- level-1 and continuous-inversion `LEVEL=44` mosfet parameters (`VTO`, `KP`, `GAMMA`, `PHI`, `LAMBDA`, `ETA`, `UCRIT`, `COX`, `TOX`, `W`, `L`, junction capacitances, `KF`, `AF`, `NLEV`)
- jfet parameters (`VTO`, `BETA`, `LAMBDA`, `IS`, `CGS`, `CGD`, `PB`, `KF`, `AF`)
- gummel-poon bjt parameters (`IS`, `BF`, `BR`, `NF`, `NR`, `VAF`, `VAR`, `IKF`, `IKR`, `ISE`, `NE`, `ISC`, `NC`, `RB`, `RC`, `RE`, junction capacitances, `TF`, `TR`, `KF`, `AF`)

## capabilities

- evaluate shockley forward conduction, zener reverse breakdown, and depletion plus transit-time diode charge together with their voltage derivatives
- evaluate level-1 mosfet drain current with body effect, bulk junction currents, and junction, overlap, and meyer oxide capacitances
- evaluate `LEVEL=44` continuous-inversion mosfet current smoothly across subthreshold weak inversion (`n * 60 mV/dec` within 2% at 300 K) and velocity-saturated strong inversion with drain-induced barrier lowering
- derive all 16 ward-dutton mosfet transcapacitances symbolically from terminal charges `(QG, QD, QS, QB)`
- evaluate n-channel and p-channel jfet drain current, gate-junction leakage, and capacitances
- evaluate npn and pnp gummel-poon bjt transport currents, high-level injection base-charge knee, early effect, and internal base, collector, and emitter resistances bias-dependent transit time (`XTF`/`VTF`/`ITF`), split `XCJC`, and substrate capacitance [partial: `RB` is constant; `RBM`/`IRB` are refused]
- evaluate millar variational dc co-content whose stationary point matches modified nodal analysis operating point to within `1e-10 V`
- support foundry bsim3, bsim4, or psp compact mosfet model cards [not-implemented: only level-1 and continuous-inversion `LEVEL=44` models exist]
- scale every device to the temperature of `.temp`, `.options temp`/`tnom`, or an instance's `temp`/`dtemp` as `ngspice` does [partial: one temperature per run, no sweep]

## interfaces

exposes:
- compiled scalar and batched device evaluators and symbolic partial derivatives for both reference and browser solvers
- batched gpu device kernels for parallel monte carlo ensembles

depends on:
- symbolic differentiation of the canonical device specification during code generation

## invariants

- every conductance and transcapacitance stamp equals the exact symbolic partial derivative of its constitutive current or terminal charge equation
- the 16 `LEVEL=44` mosfet transcapacitances satisfy charge conservation (`sum_i C_ij = 0`) and conserve isolated charge-pump nodal charge within `1e-14 C` over 1,000 switching cycles
