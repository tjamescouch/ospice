# ospice Technical Reference

Detailed device models, schematic editor controls, differentiable circuit sizing (`.optimize`), WebGPU Monte Carlo yield analysis (`.mc`), mixed-signal Verilog-in-the-loop simulation (`.digital`), and differential `ngspice` verification.

## Interactive Schematic Editor

The IEEE schematic and the SPICE netlist are two live views of one text. Edit the netlist and the schematic updates; edit the schematic and only the affected netlist tokens change (preserving comments, spacing, and `*@` placement hints):

| Action | Gesture / Shortcut |
| --- | --- |
| Move a part | Drag it onto the 10-unit grid; orthogonal wires reroute automatically |
| Rotate or mirror | Select part, press `R` or `F` |
| Wire pins | Drag pin-to-pin, pin-to-wire, or press `G` then click a pin to ground it |
| Disconnect / delete | Select a wire, pin, or part and press `Delete` |
| Edit value or model | Double-click the component |
| Undo | `⌘Z` / `Ctrl+Z` inside the schematic pane |

## CRT Hardware Oscilloscope Controls

The waveform stage models a calibrated `10 × 8` division monochrome phosphor CRT oscilloscope:

- **Timebase & Vertical Scale (`TIME/DIV`, `VOLTS/DIV`)**: Stepped in `1–2–5` sequences per division (`◀` / `▶`, click readout to return to `AUTO`), with `0.2 div` minor crosshair subdivisions, `10% / 90%` rise-time dotted lines, and a `0▸` ground reference marker.
- **Edge Trigger (`TRIG` & `LVL`)**: Rising-edge (`AUTO ↗`), falling-edge (`AUTO ↘`), or `FREE` run with right-bezel `◂T` threshold and top-bezel `▼` pre-trigger markers.
- **Live Electron Sweep & Phosphor Bloom (`● LIVE SWEEP`, `SINGLE`, `INTENSITY`)**: Multi-pass phosphor halo rendering and real-time beam sweep across `.tran`, `.dc`, and `X–Y` Lissajous phase portraits.

## `LEVEL=44` Continuous-Inversion MOSFET

Smooth from weak to strong inversion with charge-conserving terminal charges summing to zero:

| Parameter | Meaning | Default |
| --- | --- | --- |
| `VTO`, `KP`, `LAMBDA` | Threshold, transconductance, output slope | `0.7 V`, `1.2e-4 A/V²`, `0` |
| `GAMMA`, `PHI` | Body effect and surface potential | `0.5 √V`, `0.7 V` |
| `ETA` | Drain-induced barrier lowering (DIBL) | `0` |
| `UCRIT` | Velocity-saturation critical field (`V/m`) | off |
| `COX` or `TOX` | Oxide capacitance (`F/m²`) or thickness (`m`) | no channel charge |

## Differentiable Sizing (`.optimize`), Monte Carlo (`.mc`), and Mixed-Signal Verilog (`.digital`)

- **`.optimize`** (`src/optimize.py`, `viewer/optimize.mjs`): Adjoint MNA sensitivity gradients + multi-start L-BFGS-B over `R`, `C`, `L`, source/gain values, and MOSFET `.W`/`.L` against `ac_db`, `ac_phase`, `ugf`, `pm`, `dc`, and `tran` targets.
- **`.mc`** (`viewer/mc.mjs`, `viewer/mckernel.mjs`): Compiles a per-deck WebGPU WGSL Newton & complex-LU kernel to solve thousands of randomized process/mismatch trials in parallel and check float32 outliers in float64.
- **`.digital`** (`viewer/digital.mjs`, `viewer/owaveform.mjs`, `src/buck.py`): Co-simulates analog MNA beside `owaveform`'s 4-state Verilog / synthesized `LUT4` kernel via `.a2d` and `.d2a` bridges (demonstrated on Preset 14's `sel/buck.sel` digital buck converter).

## Repository Map

| Path | Role |
| --- | --- |
| `sel/` | Symbolic semiconductor physics (`devices.sel`), Millar co-content (`cocontent.sel`), 2,048-circuit ensemble (`ensemble.sel`, `live.sel`), and digital buck law (`buck.sel`) |
| `src/ospice.py` | Reference Python SPICE parser, MNA `.op`/`.dc`/`.ac`/`.tran`, and adjoint `.noise`/`.sens` |
| `src/optimize.py` | Differentiable `.optimize` circuit sizing via L-BFGS-B |
| `src/live.py` | Lowers `sel/` through `sel2metal` to `viewer/devices.sel.mjs` and WebGPU WGSL shaders |
| `src/buck.py` | Compiles `sel/buck.sel` via `sel2rtl` into `viewer/buck.cir` |
| `src/run.py` | Local `127.0.0.1:8766` static server for `viewer/` |
| `viewer/` | Zero-backend browser workbench, IEEE schematic editor, CRT oscilloscope, and WebGPU engines |
| `tests/` | Closed-form theory (`src/reference.py`), variational checks, and 250-deck `ngspice` differential fuzz corpus |
