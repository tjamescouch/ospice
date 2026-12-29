# ospice

Open Simulation Program with Integrated Circuit Emphasis — an analog SPICE circuit
simulator written on top of [SEL](https://github.com/tjamescouch/sel), drawn in
monochrome on black.

**[Open it in your browser](https://tjamescouch.github.io/ospice/)** — zero install, no
backend: edit a SPICE deck or click a schematic node, press run, inspect waveforms, Bode
plots, FFT harmonics, phase portraits, adjoint sensitivities, and WebGPU Monte Carlo
tolerance clouds.

Half of traditional SPICE is hand-derived C partial derivatives (`gm`, `gds`, diode,
JFET, MOSFET, and BJT companion conductances and junction capacitances) written to fill
the Modified Nodal Analysis Newton–Raphson Jacobian. Here the constitutive equations live
once in `sel/devices.sel` and SEL differentiates them symbolically (`'[v]`, `'[vgs]`,
`'[vds]`, `'[vbe]`, `'[vbc]`).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
SEL2METAL=/path/to/sel2metal .venv/bin/python live.py   # emits viewer/devices.sel.mjs & viewer/live/
.venv/bin/pytest -s                                     # checks against analytical & variational theory
.venv/bin/python run.py                                 # serves viewer/ on 127.0.0.1:8766
```

## Capabilities

- **Devices**: `R`, `C`, `L`, `K` (coupled inductors / transformers), `V` & `I` (`DC`, `AC`, `SIN`, `PULSE`, `PWL`), `E` / `G` / `F` / `H` controlled sources, `D` (Shockley + reverse Zener breakdown `BV`/`IBV` + `CJO`/`TT`), `M` (`NMOS`/`PMOS` Level-1 + `CGS`/`CGD`/`CBD`), `J` (`NJF`/`PJF` JFET), `Q` (`NPN`/`PNP` Ebers–Moll + Early effect `VAF` + `CJE`/`CJC`/`TF`/`TR`), `.subckt` / `.ends` + `X` hierarchy, `.param`, and `.ic` initial conditions.
- **Analyses**: `.op` (with per-device power and small-signal `gm`/`gds` table), `.dc` (1D transfer curves and 2D nested transistor curve-tracer families), `.ac` (Bode magnitude, phase, `-3 dB` bandwidth, unity-gain frequency, and phase margin), `.tran` (Trapezoidal + `pnjlim` with KCL residual checking at every step), `.noise` (adjoint Johnson thermal + shot noise spectral density and integrated $\text{V}_{\text{rms}}$, checked against $kT/C$), and `.sens` (exact adjoint normalized sensitivities $p\,\partial V/\partial p$).
- **Workbench**: live auto-layout IEEE SVG schematic with click-to-probe node pills, dual measurement cursors (`A` & `B`, $\Delta t$, $1/\Delta t$, $\Delta V$), wheel zoom & pan, Cooley–Tukey FFT harmonic spectrum & THD%, X–Y Lissajous phase portraits, `#deck=` share links, CSV export, and a 2,048-circuit WebGPU `.sel` Monte Carlo phosphor density cloud.

| File | What it is |
| --- | --- |
| `sel/devices.sel` | Shockley/Zener diode, Level-1 MOSFET, JFET, and Ebers–Moll BJT equations + symbolic Jacobians |
| `sel/cocontent.sel` | Millar's co-content variational principle: DC `.op` as `@[v: [N]] cocontent(v)` |
| `sel/ensemble.sel` | 2,048-circuit nonlinear transient dynamics + KCL current-balance ledger |
| `sel/live.sel` | WebGPU step and KCL ledger targets compiled by `sel2metal` |
| `ospice.py` | SPICE netlist/subcircuit parser, MNA `.op`/`.dc`/`.ac`/`.tran`, and adjoint `.noise`/`.sens` |
| `reference.py` | independent closed-form answers (Lambert-W, exact ODE, Bode transfer functions), used only by tests |
| `live.py` | compiles `sel/` to `viewer/devices.sel.mjs` and `viewer/live/*.wgsl` |
| `viewer/schematic.mjs` | auto-layout monochrome IEEE SVG schematic with click-to-probe nodes |
| `viewer/index.html` | zero-dependency monochrome SPICE workbench and WebGPU phosphor ensemble viewer |
