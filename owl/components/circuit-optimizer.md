# circuit-optimizer

differentiable `.optimize` component sizer and parallel `.mc` monte carlo yield analyzer over spice netlists.

## state

- bounded design variables over passive values (`R`, `C`, `L`), source or controlled-source gains, and mosfet geometry (`.W`, `.L`)
- optimization targets (`ac_db`, `ac_phase`, `ugf`, `pm`, `dc`, `tran`) with equality or inequality bounds
- randomized process and mismatch parameter distributions across up to 4,096 parallel monte carlo circuit trials

## capabilities

- size circuit parameters automatically via multi-start bounded quasi-newton optimization to meet gain, phase, unity-gain frequency, phase-margin, dc operating-point, and transient targets
- differentiate `.op`, `.dc`, and `.ac` sizing objectives using exact adjoint transpose sensitivities [partial: `.tran` optimization targets currently use central finite differences over fixed time steps rather than transient adjoint sensitivity]
- compile per-deck gpu shaders for `.mc` `.op`, `.ac`, and `.tran` yield clouds and statistical histograms, re-verifying float32 tail outliers in float64 [partial: `.mc` runs in the browser engine only, not in the python command-line solver]
- stream precompiled 2,048-circuit transient ensembles directly into the oscilloscope display

## interfaces

exposes:
- `.optimize` solver returning optimized component values, before-and-after target residuals, and updated netlist text
- `.mc` ensemble runner returning per-trial waveforms, yield pass rates, and histogram bins

depends on:
- [mna-solver](mna-solver.md) for nominal solves, sparse factorizations, and adjoint transpose systems
- [device-models](device-models.md) for gpu device evaluation kernels

## invariants

- `.optimize` respects declared parameter lower and upper bounds at every evaluation
- float32 gpu `.mc` trials agree with double-precision reference solves within declared float32 tolerances, with extreme yield outliers cross-checked in float64
