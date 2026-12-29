# ospice

Open Simulated Program with Integrated Circuit Emphasis — an analog SPICE circuit
simulator written on top of [SEL](https://github.com/tjamescouch/sel), drawn in
monochrome on black.

Half of traditional SPICE is hand-derived partial derivatives (`gm`, `gds`, diode and BJT
companion conductances and junction capacitances) written to populate the Modified Nodal
Analysis Newton–Raphson Jacobian. Here the constitutive equations live once in
`sel/devices.sel` and SEL differentiates them symbolically (`'[v]`, `'[vgs]`, `'[vds]`,
`'[vbe]`, `'[vbc]`).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
SEL2METAL=/path/to/sel2metal .venv/bin/python live.py   # emits viewer/devices.sel.mjs & viewer/live/
.venv/bin/pytest -s                                     # checks against analytical & variational theory
.venv/bin/python run.py                                 # serves viewer/ on 127.0.0.1:8766
```

**In the browser.** [sel2metal](https://github.com/tjamescouch/sel2metal) compiles
`sel/devices.sel` into `viewer/devices.sel.mjs` for arbitrary-topology SPICE decks
(`.op`, `.dc`, `.ac` Bode magnitude & phase, `.tran` Trapezoidal + `pnjlim` with KCL
residual checking at every step), and compiles `sel/ensemble.sel` + `sel/live.sel` to
WebGPU WGSL (`viewer/live/`) to advance 2,048 tolerance-perturbed nonlinear circuits in
parallel as a logarithmic phosphor density cloud. `viewer/check.html` compares the
browser's WebGPU solve against SEL's float64 state.

| File | What it is |
| --- | --- |
| `sel/devices.sel` | Shockley diode, Level-1 MOSFET, and Ebers–Moll BJT equations + symbolic Jacobians |
| `sel/cocontent.sel` | Millar's co-content variational principle: DC `.op` as `@[v: [N]] cocontent(v)` |
| `sel/ensemble.sel` | 2,048-circuit nonlinear transient dynamics + KCL current-balance ledger |
| `sel/live.sel` | WebGPU step and KCL ledger targets compiled by `sel2metal` |
| `ospice.py` | SPICE netlist parser and MNA `.op` / `.dc` / `.ac` / `.tran` solver + `Drift` guard |
| `reference.py` | independent closed-form answers (Lambert-W, exact ODE, Bode transfer functions), used only by tests |
| `live.py` | compiles `sel/` to `viewer/devices.sel.mjs` and `viewer/live/*.wgsl` |
| `viewer/` | zero-dependency monochrome SPICE workbench and WebGPU phosphor ensemble viewer |
