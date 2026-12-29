# mna-solver

analog spice netlist parser and modified nodal analysis solver implemented with matching semantics in both the reference command-line engine and the browser engine.

## state

- parsed circuit deck: elements, `.model` cards, `.subckt` definitions, `.param` expressions, `.ic` and `.nodeset` initial conditions, and analysis directives
- compressed-sparse-column jacobian matrix, symbolic Markowitz elimination tree, and nodal voltage plus branch-current solution vectors
- reactive capacitor charges, inductor fluxes, and nonlinear junction charges across time steps

## capabilities

- parse spice decks containing `R`, `C`, `L`, coupled `K` inductors, independent `V`/`I` sources (`DC`, `AC`, `SIN`, `PULSE`, `EXP`, `PWL`, `SFFM`), controlled `E`/`G`/`F`/`H` sources, `D`, `M`, `J`, `Q`, and nested `.subckt` / `X` hierarchies
- solve nonlinear `.op` operating points using damped Newton-Raphson with pn-junction voltage limiting, `gmin` stepping, and source stepping fallbacks
- sweep 1d and 2d `.dc` transfer curves across independent sources
- solve small-signal `.ac` frequency-domain Bode magnitude/phase responses (`DEC`, `OCT`, `LIN`) and `.noise` output and input-referred spectral densities (thermal, shot, and `1/f` flicker in a single adjoint transpose solve per frequency) around the converged `.op` linearization from symbolic `.sel` device conductances and transcapacitances
- sweep small-signal `.ac` Bode and adjoint `.noise` transfer functions across parametric bias or temperature grids and extract complex loop-gain stability margins (`STB` return-ratio Bode/Nyquist) and periodic steady-state (`PSS` / `.pnoise`) oscillator phase noise directly from symbolic `.sel` Jacobians [not-implemented: single-bias `.ac` Bode and `.noise` sweeps are implemented; parametric `.ac`/`.noise` bias-temperature families, middlebrook/Tian `.stb` loop-probe analysis, and `.pss`/`.pnoise` harmonic balance are not yet built]
- integrate `.tran` waveforms with Milne predictor-corrector local truncation error step control and selectable trapezoidal or second-order Gear (`.option method=gear`) stiff integration
- compute `.sens` dc operating-point sensitivities with respect to device and model parameters via the transpose jacobian
- solve 500-node passive and mosfet meshes (`.op` plus 31-point `.ac`) in under `50 ms` using Markowitz sparse LU [partial: 500-node meshes solve in ~22.5 ms warm, whereas 2,000-node meshes take ~220 ms]
- simulate lossless or lossy transmission lines (`T`, `O`), behavioral arbitrary `B`-sources, saturating magnetic cores, and `.pz` pole-zero extraction [not-implemented: unsupported spice primitives are refused by name]

## interfaces

exposes:
- batch netlist analysis API returning operating-point tables, sweep axes, complex `.ac` vectors, interpolated `.tran` traces, and `.noise` / `.sens` reports
- refusal diagnostics naming unsupported cards, malformed parameters, or non-convergent nodes

depends on:
- [device-models](device-models.md) for nonlinear device currents, charges, and symbolic partial derivatives

## invariants

- reference and browser solvers agree with `ngspice` within `1e-6` relative tolerance (`1e-9` V/A floor) on `.op`, `.dc`, and `.ac`, `1e-6` relative with no floor on `.noise`, and `5e-3` of peak on `.tran` across all `250` seeded fuzz decks
- stiff boost and flyback switching converters run under `.option method=gear` without trapezoidal numerical ringing
