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

## Direct-Manipulation CRT Oscilloscope & Point-to-Probe Schematic

Both the schematic and the `10 × 8` division phosphor CRT oscilloscope are operated directly without toolbar clutter:

- **Point-to-Probe (Hover or `Tab` Focus)**: Moving the pointer (or keyboard focus) over any wire, pin, node label, rail, or component lights up the net/part, opens a floating operating-point & waveform popover (`DC`, `ΔV`, `I`, `P`, `gm`, `Vpp`), and **live-previews** that node or component's differential `ΔV` trace in bright phosphor on the CRT oscilloscope.
- **Click-to-Probe**: Click any wire, pin, component, or node pill to solo-probe that signal on the oscilloscope (`Shift+Click` adds multi-channel probes; click again or press `ALL` to restore all traces).
- **Accessible Semantic DOM / ARIA Circuit Tree**: Every component (`[data-part]`), electrical node (`[data-wire-net]`), node probe (`[data-net]`), pin (`[data-pin]`), and rail (`[data-rail]`) is a focusable, ARIA-labeled (`role`, `aria-roledescription`, `aria-label`, `aria-pressed`, `aria-describedby`) DOM element paired with a polite `aria-live` status announcer.
- **Direct Scope Glass Controls**: Scroll wheel adjusts `TIME/DIV`; `Shift+Wheel` (or scrolling over the left voltage axis) steps calibrated `1–2–5` `VOLTS/DIV`; dragging the right-bezel `◂T` marker adjusts trigger threshold; clicking `TRIG'D ↗` cycles rising/falling/free trigger; double-clicking auto-fits.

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
| `src/equations.py` | The circuit equations and their Jacobian as arrays, for `src/ospice.py`: each device law is evaluated once per Newton iteration for all its devices |
| `src/optimize.py` | Differentiable `.optimize` circuit sizing via L-BFGS-B |
| `src/live.py` | Lowers `sel/` through `sel2metal` to `viewer/devices.sel.mjs` and WebGPU WGSL shaders |
| `src/buck.py` | Compiles `sel/buck.sel` via `sel2rtl` into `viewer/buck.cir` |
| `src/run.py` | Local `127.0.0.1:8766` static server for `viewer/` |
| `viewer/` | Zero-backend browser workbench, IEEE schematic editor, CRT oscilloscope, and WebGPU engines |
| `tests/` | Closed-form theory (`src/reference.py`), variational checks, and 250-deck `ngspice` differential fuzz corpus |
| `tests/corpus/` | 64 pinned SPICE decks from 19 MIT-licensed GitHub projects + 26 reference circuits compared against `ngspice` |

## External MIT-Licensed SPICE Corpus (`tests/corpus/`)

```sh
.venv/bin/python tests/corpus/corpus.py                    # all decks; --filter spicesharp for a subset
```

`tests/corpus/manifest.json` pins SPICE decks from MIT-licensed projects on GitHub to exact commit hashes alongside 26 reference circuits (`tests/corpus/circuits/`: op-amps, stiff and switching transients, extreme values, MOSFET and BJT models). The runner caches decks under `.cache/corpus`, solves each with `ngspice`, `src/ospice.py`, and `viewer/spice.mjs`, and checks every node voltage and source current (`1e-6` relative with `1e-9` floor on `.op`/`.dc`/`.ac`, `1e-6` relative with no floor on `.noise`, `5e-3` of peak on `.tran`). `ngspice` judges a transient only if a 4× tighter step limit moves its own answer by less than half the limit.

`tests/corpus/baseline.json` records how each deck fares in each engine (`ok`, `wrong`, `refused`, `unsolved`, `crash`, or `timeout`). Many external decks are not `ok` yet, and the report lists every non-passing deck with its first difference; a run fails whenever any deck regresses or improves until `--update-baseline` records the new state. Where `ngspice` misses the limit at a swept value or an edge, it is asked again at that exact value, or with time points beside the edge, and the same limit applies. A circuit with several operating points lists the ones it can rest at under `points` in the manifest: an engine on one of them is `ok`, reported as another valid point, if the point solves the equations, is stable, and `ngspice` gives the same answers when it starts from there. Untrusted `.control` blocks and `*#` shell comments are stripped before invoking `ngspice`, and file-reading cards or out-of-repo includes are refused (`tests/test_corpus.py`). `.github/workflows/corpus.yml` runs nightly and on engine/corpus pull requests.
