# circuit-optimizer

differentiable `.optimize` component sizer and parallel `.mc` Monte Carlo yield analyzer over spice netlists.

## state

- bounded design variables over passive values (`R`, `C`, `L`), source or controlled-source gains, and mosfet geometry (`.W`, `.L`)
- optimization and yield targets (`ac_db`, `ac_phase`, `ugf`, `pm`, `dc`, `tran`) with equality or inequality bounds
- randomized element and model-parameter distributions, uniform or Gaussian, across `4,096` parallel Monte Carlo circuit trials by default and `65,536` at most, reproducible from a seed

## capabilities

- size circuit parameters automatically via bounded quasi-newton optimization from `8` starting points to meet gain, phase, unity-gain frequency, phase-margin, dc operating-point, and transient targets
- differentiate `.op`, `.dc`, and `.ac` sizing objectives using exact adjoint transpose sensitivities [partial: `.tran` optimization targets use central finite differences over fixed time steps rather than transient adjoint sensitivity]
- compile per-deck WebGPU compute shaders for `4,096`-lane `.mc` `.op`, `.ac`, and `.tran` yield clouds and statistical histograms, re-verifying float32 tail outliers in float64 [partial: the browser engine only; the first `8` settled trials are checked in float64, not the tails, and terminal series resistances (`RB`, `RC`, `RE`, `RS`, `RD`) cannot vary across trials]
- redo in float64 up to `256` trials that float32 cannot settle, and count the rest as failures of the yield
- name what the shader lacks and solve that deck in float64 on the cpu instead: `B` sources, switches, `XCJC` below `1`, level-1 oxide capacitance in `.ac` or `.tran` targets, and `.tran ... uic`
- sweep full process-voltage-temperature (`PVT`) yield corners across `4,096` WebGPU lanes—coupling foundry corner `.lib` model sets (`TT`/`FF`/`SS`/`FS`/`SF`), correlated die-level global process shifts plus Pelgrom `1/sqrt(W*L)` local mismatch, supply rail tolerances, and multi-temperature `-40..125 C` device scaling in a single GPU dispatch [not-implemented: `.mc` currently draws independent uniform or Gaussian element/model tolerances at a single operating temperature without correlated `PVT` corner + temperature + Pelgrom mismatch tensors]
- stream precompiled `2,048`-circuit transient ensembles (`sel/ensemble.sel` + `sel/live.sel`) directly into the phosphor oscilloscope display while tracking per-step KCL RMS residual balance:

```math
\begin{aligned}
i_{L,m}^{(t)} &= \frac{i_{L,m}^{(t-1)} + \Delta t\,L_m^{-1}\big(V_{\mathrm{amp}}\sin(\omega t) - v_{1,m}^{(t-1)}\big)}{1 + \Delta t\,L_m^{-1} R_{s,m}}, \qquad \mathbf{q}_t = \mathrm{step\_one}(\mathbf{q}_{t-1}) \\
\mathrm{ledger}_t &= \sqrt{\frac{1}{M}\sum_{m=0}^{M-1}\left(\left|\frac{C_{1,m}}{\Delta t}(v_{1,m}^{(t)} - v_{1,m}^{(t-1)}) - i_{L,m}^{(t)} + I_{D,m}\right| + \left|\frac{C_{2,m}}{\Delta t}(v_{2,m}^{(t)} - v_{2,m}^{(t-1)}) + G_{\mathrm{load},m} v_{2,m}^{(t)} - I_{D,m}\right|\right)^2}
\end{aligned}
```

```sel
kcl_rms_fn(q0, q1) = sqrt((+[m] kcl_res(q0, q1)[m]^2) / M_count)

advance(q0) = (q[steps], ledger)
  where q[t: 0..steps] = step_one(q[t-1])
        q[0] = q0
        ledger[t: 0..steps] = kcl_rms_fn(q[max(0, t-1)], q[t])
```

## interfaces

exposes:
- `.optimize` solver returning optimized component values, before-and-after target residuals, and updated netlist text
- `.mc` ensemble runner returning per-trial waveforms, yield pass rates, and histogram bins

depends on:
- [mna-solver](mna-solver.md) for nominal solves, sparse factorizations, and adjoint transpose systems
- [device-models](device-models.md) for gpu device evaluation kernels

## invariants

- `.optimize` respects declared parameter lower and upper bounds at every evaluation
- every `.mc` trial that float32 settles agrees with the float64 engine within `2e-5` on `dc`, `1e-3 dB` on `ac_db`, `0.01` degrees on `ac_phase` and `pm`, `1e-4` relative on `ugf`, and `5e-3` on `tran` (voltages relative to the largest, or absolute below `1 V`), and more than `90 %` of the trials of every device's test deck settle
- an op-amp compensated by `.optimize` measures within `0.1` degrees of its `65`-degree phase margin and `0.2 %` of its unity-gain frequency in `ngspice`; a synthesized 4th-order Chebyshev filter is within `1e-3 dB` of the ideal curve up to ten times its cutoff
