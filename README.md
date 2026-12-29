# ospice

Open Simulation Program with Integrated Circuit Emphasis — a browser-native analog SPICE circuit simulator and monochrome CRT oscilloscope written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel).

**[Open it in your browser](https://tjamescouch.github.io/ospice/)** — zero install, zero backend: edit a SPICE netlist or wire an IEEE schematic, press **RUN**, and inspect waveforms on a calibrated `10 × 8` phosphor oscilloscope alongside Bode plots, FFT harmonics, X–Y phase portraits, adjoint noise/sensitivity, `.optimize` circuit sizing, `.digital` Verilog-in-the-loop, and WebGPU Monte Carlo yield clouds.

![ospice monochrome schematic and 2,048-circuit WebGPU Monte Carlo phosphor oscilloscope traces](viewer/social-preview.png)

Half of traditional SPICE is thousands of lines of hand-derived C partial derivatives (`gm`, `gds`, junction conductances, and capacitances) written to stamp the Modified Nodal Analysis Jacobian. In `ospice`, semiconductor equations live once in [`sel/devices.sel`](sel/devices.sel) and SEL differentiates them symbolically (`'[v]`, `'[vgs]`, `'[vds]`, `'[vbe]`, `'[vbc]`), compiling directly to browser JavaScript and WebGPU WGSL via [`sel2metal`](https://github.com/tjamescouch/sel2metal).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -n auto                  # closed-form theory + 250 seeded decks against ngspice
.venv/bin/python src/run.py               # serve viewer/ locally on http://127.0.0.1:8766
```

## Highlights

- **Symbolic `.sel` Devices & Analyses**: `R`, `C`, `L`, coupled `K` transformers, `V`/`I`/`E`/`G`/`F`/`H` sources, Shockley + Zener `D`, Level-1 & continuous-inversion `LEVEL=44` `M` MOSFETs, `J` JFETs, Gummel–Poon `Q` BJTs, `.subckt` hierarchy, `.op`, 1D/2D `.dc`, `.ac`, adaptive Trapezoidal/Gear-2 `.tran`, and adjoint `.noise` & `.sens`.
- **CRT Hardware Oscilloscope & Live Schematic**: Calibrated `1–2–5` `VOLTS/DIV` & `TIME/DIV`, rising/falling edge trigger (`◂T`, `0▸`), phosphor beam bloom, `● LIVE SWEEP`, dual cursors (`Δt`, `1/Δt`, `ΔV`), and bidirectional netlist ↔ schematic editing.
- **Differentiable Sizing, WebGPU `.mc` & Mixed-Signal Verilog**: Automatic component sizing (`.optimize`), 4,096-trial WebGPU Monte Carlo yield histograms (`.mc`), and mixed-signal Verilog/LUT4 co-simulation (`.digital`).
- **Held to `ngspice`**: Verified across closed-form theory and 250 seeded multi-family SPICE decks against `ngspice` in CI.

## Documentation & Examples

- **[Example Gallery (`examples/`)](examples/README.md)** — visual gallery of solved SPICE decks with direct `#deck=` oscilloscope links.
- **[Technical Reference (`docs/REFERENCE.md`)](docs/REFERENCE.md)** — schematic shortcuts, CRT scope controls, `LEVEL=44` MOSFET parameters, `.optimize` / `.mc` / `.digital` syntax, and repository map.
