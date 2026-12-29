# circuit-optimizer

differentiable `.optimize` component sizer and parallel `.mc` Monte Carlo yield analyzer over spice netlists.

## state

- bounded design variables over passive values (`R`, `C`, `L`), source or controlled-source gains, and mosfet geometry (`.W`, `.L`)
- optimization and yield targets (`ac_db`, `ac_phase`, `ugf`, `pm`, `dc`, `tran`) with equality or inequality bounds
- randomized element and model-parameter distributions across up to `4,096` default (`65,536` max) parallel Monte Carlo circuit trials

## capabilities

- size circuit parameters automatically via multi-start bounded quasi-newton optimization to meet gain, phase, unity-gain frequency, phase-margin, dc operating-point, and transient targets
- differentiate `.op`, `.dc`, and `.ac` sizing objectives using exact adjoint transpose sensitivities [partial: `.tran` optimization targets use central finite differences over fixed time steps rather than transient adjoint sensitivity]
- compile per-deck WebGPU compute shaders for `4,096`-lane `.mc` `.op`, `.ac`, and `.tran` yield clouds and statistical histograms, re-verifying float32 tail outliers in float64 [partial: `.mc` runs in the browser engine only, not in the python command-line solver, and terminal series resistances (`RB`, `RC`, `RE`, `RS`, `RD`) cannot vary across trials]
- sweep full process-voltage-temperature (`PVT`) yield corners across `4,096` WebGPU lanes—coupling foundry corner `.lib` model sets (`TT`/`FF`/`SS`/`FS`/`SF`), correlated die-level global process shifts plus Pelgrom `1/sqrt(W*L)` local mismatch, supply rail tolerances, and multi-temperature `-40..125 C` device scaling in a single GPU dispatch [not-implemented: `.mc` currently draws independent uniform or Gaussian element/model tolerances at a single operating temperature without correlated `PVT` corner + temperature + Pelgrom mismatch tensors]
- stream precompiled `2,048`-circuit transient ensembles directly into the phosphor oscilloscope display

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
