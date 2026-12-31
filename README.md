# ospice

Open Simulation Program with Integrated Circuit Emphasis — a browser-native analog SPICE circuit simulator and monochrome CRT oscilloscope written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel).

**[Open it in your browser](https://tjamescouch.github.io/ospice/)** — zero install, zero backend: edit a SPICE netlist or wire an IEEE schematic, press **RUN**, and inspect waveforms on a calibrated `10 × 8` phosphor oscilloscope alongside Bode plots, FFT harmonics, X–Y phase portraits, adjoint noise/sensitivity, `.optimize` circuit sizing, `.digital` Verilog-in-the-loop, and WebGPU Monte Carlo yield clouds.

![ospice monochrome schematic and 2,048-circuit WebGPU Monte Carlo phosphor oscilloscope traces](viewer/social-preview.png)

Half of traditional SPICE is thousands of lines of hand-derived C partial derivatives (`gm`, `gds`, junction conductances, and capacitances) written to stamp the Modified Nodal Analysis Jacobian. In `ospice`, semiconductor equations live once in [`sel/devices.sel`](sel/devices.sel) and SEL differentiates them symbolically (`'[v]`, `'[vgs]`, `'[vds]`, `'[vbe]`, `'[vbc]`), compiling directly to browser JavaScript and WebGPU WGSL via [`sel2metal`](https://github.com/tjamescouch/sel2metal).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -n auto                  # closed-form theory + 250 seeded decks against ngspice
.venv/bin/python tests/corpus/corpus.py   # 64 external MIT-licensed decks + 26 reference circuits vs ngspice
.venv/bin/python src/run.py               # serve viewer/ locally on http://127.0.0.1:8766
```

## Highlights

- **Symbolic `.sel` Devices & Analyses**: `R`, `C`, `L`, coupled `K` transformers, `V`/`I`/`E`/`G`/`F`/`H` and expression `B` sources, `S`/`W` switches, Shockley + Zener `D`, Level-1 & continuous-inversion `LEVEL=44` `M` MOSFETs, `J` JFETs, Gummel–Poon `Q` BJTs, `.subckt` hierarchy, `.op`, 1D/2D `.dc`, `.ac`, adaptive Trapezoidal/Gear-2 `.tran`, and adjoint `.noise` & `.sens`.
- **CRT Hardware Oscilloscope & Live Schematic**: Calibrated `1–2–5` `VOLTS/DIV` & `TIME/DIV`, rising/falling edge trigger (`◂T`, `0▸`), phosphor beam bloom, `● LIVE SWEEP`, dual cursors (`Δt`, `1/Δt`, `ΔV`), and bidirectional netlist ↔ schematic editing.
- **Differentiable Sizing, WebGPU `.mc` & Mixed-Signal Verilog**: Automatic component sizing (`.optimize`), 4,096-trial WebGPU Monte Carlo yield histograms (`.mc`), and mixed-signal Verilog/LUT4 co-simulation (`.digital`).
- **Held to `ngspice`**: Verified across closed-form theory, 250 seeded multi-family SPICE decks, and an external MIT-licensed GitHub corpus against `ngspice` in CI.

## Verification & Known Limits

- **Checked in CI on every push** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  - **250 seeded decks against `ngspice`** ([`tests/test_ngspice.py`](tests/test_ngspice.py)): 7 circuit families solved by `ngspice`, `src/ospice.py`, and `viewer/spice.mjs` (`1e-6` relative with `1e-9` V/A floor on `.op`/`.dc`/`.ac`, `1e-6` relative with *no* floor on `.noise`, `5e-3` of peak on `.tran`).
  - **External MIT-licensed SPICE corpus** ([`tests/corpus/corpus.py`](tests/corpus/corpus.py), [`.github/workflows/corpus.yml`](.github/workflows/corpus.yml)): 64 pinned SPICE decks from 19 MIT-licensed GitHub projects plus 26 reference circuits (`tests/corpus/circuits/`), sanitized against untrusted `.control`/`*#` shell directives, solved in `ngspice`, `src/ospice.py`, and `viewer/spice.mjs`, and regression-gated against [`tests/corpus/baseline.json`](tests/corpus/baseline.json) (many external decks are not `ok` yet and are tracked honestly by status and first difference).
  - **Per-feature verification**: adaptive LTE `.tran` step control (`test_step_control.py`), `.option method=gear` stiff converters (`test_gear.py`), Markowitz sparse LU (`test_sparse.py`, `bench_mesh.mjs`), `LEVEL=44` MOSFET subthreshold slope & 1,000-cycle charge conservation (`test_mosfet.py`), Gummel–Poon BJTs (`test_gummel_poon.py`), temperature, instance area, switches, expression sources, bulk diodes, oxide capacitances and starting conditions (`test_devices.py`), `1/f` flicker noise (`test_flicker.py`), `.optimize` filter & op-amp synthesis (`test_optimize.py`), WebGPU float32-vs-float64 `.mc` on software Vulkan (`test_mc.py`), headless Chrome schematic + ARIA DOM interaction (`test_schematic.py`), corpus sanitization (`test_corpus.py`), and Icarus Verilog + `ngspice` closed-loop `.digital` buck co-simulation (`test_digital.py`).
- **No external compiler needed to run or test**: Compiled `.sel` outputs (`viewer/devices.sel.mjs`, `viewer/devices.wgsl.mjs`, `viewer/live/*.wgsl`, `viewer/buck.cir`) are committed as standalone files. Serving the app and running the full CI test suite only need Python, Node, `ngspice`, and `iverilog`; `sel2metal` (`src/live.py`) and `sel2rtl` (`src/buck.py`) are only needed when changing `sel/*.sel`.
- **Known limits**:
  - **Device scope**: MOSFETs implement Level-1 (with body effect) and EKV-style continuous-inversion `LEVEL=44` (checked against theory and charge conservation, not foundry BSIM3/BSIM4/PSP model cards); MOSFET `LEVEL` 2 and 3 and Gummel–Poon `RBM`/`IRB` are missing. Level-1 flicker follows ngspice `NLEV` (CI uses ngspice-45.2); ngspice-42 has no `NLEV` and a different MOS1 `1/f` law, so `.noise` on a MOSFET disagrees with 42. Most model parameters that `ngspice` acts on and `ospice` lacks are refused by name; a few temperature coefficients (`TBF1`, `TRB1`, `VTOTC` and others) are still ignored, as are unknown dot-cards. `EXP` and `SFFM` sources are not built and become constants. No `{expression}` values on element lines, transmission lines, saturating cores, `.temp` sweeps (one temperature per deck), or `.pz`.
  - **Browser-only & performance caveats**: `.mc` and `.digital` run in `viewer/spice.mjs` (not `src/ospice.py`). `.optimize` uses exact adjoint gradients on `.op`/`.dc`/`.ac` and finite differences on `.tran`. Decks with `B` sources, switches, `XCJC` below 1 or Level-1 oxide capacitance run `.mc` in double precision on the CPU, with fewer trials. In WebGPU's 32 bits a very large conductance beside small ones (a 100 µF bypass at 20 MHz, say) costs accuracy, and the panel shows how much. WebGPU `.mc` wall-clock speed depends on client GPU hardware (CI verifies numerical agreement on Mesa software Vulkan, not GPU throughput).

## Documentation & Examples

- **[Example Gallery (`examples/`)](examples/README.md)** — visual gallery of solved SPICE decks with direct `#deck=` oscilloscope links.
- **[Technical Reference (`docs/REFERENCE.md`)](docs/REFERENCE.md)** — schematic shortcuts, CRT scope controls, `LEVEL=44` MOSFET parameters, `.optimize` / `.mc` / `.digital` syntax, external SPICE corpus methodology, and repository map.
- **[Implementation Status & Roadmap (`docs/PLAN.md`)](docs/PLAN.md)** — completed stages 1–5, departures, and open work.
- **[Specification (`owl/product.md`)](owl/product.md)** — product architecture, component contracts, and behavior specs (part of the [omnicompile](https://github.com/tjamescouch/omnicompile) ecosystem).
- **License**: [MIT](LICENSE).
