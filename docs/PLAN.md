# Plan & Implementation Status: ospice

Tracks what is built and verified on `main`, the departures recorded during stages 1–5, and what remains open.

## Architecture Summary

| Layer | Files | Verified Status |
| --- | --- | --- |
| SEL semiconductor laws & symbolic Jacobians | `sel/devices.sel` | Shockley + Zener `D` (`BV`/`IBV`, `CJO`/`TT`), Level-1 + body-effect `mos_*`, charge-conserving continuous-inversion `LEVEL=44` `ekv_*` (all 16 symbolic transcapacitances $C_{ij}$), `jfet_*`, and Gummel–Poon `bjt_*` lowered via `sel2metal ir` into `viewer/devices.sel.mjs` & `viewer/devices.wgsl.mjs` |
| Variational DC co-content | `sel/cocontent.sel` | Millar's co-content `@[v: [N]] cocontent(v)` agrees with MNA `.op` to `< 1e-10 V` |
| WebGPU Monte Carlo & `.mc` | `sel/ensemble.sel`, `sel/live.sel`, `src/live.py`, `viewer/mc.mjs`, `viewer/mckernel.mjs` | Per-deck WGSL Newton & complex-LU `.mc` yield histograms (`tests/test_mc.py`) plus precompiled 2,048-circuit transient ensembles (`viewer/live/`) |
| Python & Browser MNA, Sparse LU, Adjoint & `.optimize` | `src/ospice.py`, `src/optimize.py`, `viewer/spice.mjs`, `viewer/sparse.mjs`, `viewer/optimize.mjs` | `R, C, L, K`, `V, I, E, G, F, H`, `D, M, J, Q`, `.subckt` + `X`, `.param`, `.ic`; `.op`, 1D/2D `.dc`, `.ac`, adaptive LTE Trapezoidal & Gear-2 `.tran`, `.noise` (thermal, shot, `1/f`), `.sens`, and L-BFGS-B `.optimize`; held to `ngspice` across 250 seeded decks |
| Mixed-Signal Verilog Co-Simulation | `sel/buck.sel`, `src/buck.py`, `viewer/digital.mjs`, `viewer/owaveform.mjs` | `.digital`, `.a2d`, `.d2a` bridging analog MNA with `owaveform` 0.2.0 Verilog & `LUT4` synthesis (`tests/test_digital.py`) |
| Accessible Point-to-Probe Schematic & CRT Oscilloscope | `viewer/index.html`, `viewer/schematic.mjs`, `viewer/layout.mjs`, `viewer/deckedit.mjs` | Bidirectional netlist ↔ schematic editor with full ARIA DOM tree, hover telemetry popover, live point-to-probe preview, and `10 × 8` CRT oscilloscope (`tests/test_schematic.py`) |

---

## Completed Stages (Stages 1–5)

### 1. `ngspice` Differential Fuzz Corpus in CI (the oracle)
`owaveform` holds every stage to Icarus Verilog 13.0; `ospice` should hold every analysis to `ngspice` in CI alongside `reference.py`.
- **1.1** Install `ngspice` (`apt-get install -y ngspice` on Ubuntu CI, `brew install ngspice` locally) and add `tests/ngspice_oracle.py` that runs `ngspice -b -r rawfile.raw` in batch binary mode and parses the rawfile vectors.
- **1.2** Build a seeded 250-circuit differential fuzz generator (`tests/fuzz_decks.py`) covering passive ladders, multi-diode/Zener clippers, NMOS/PMOS/CMOS stages, NPN/PNP amplifiers, JFET followers, and coupled `K` transformers across `.op`, `.dc`, `.ac`, `.tran`, and `.noise`.
- **Done when**: all 250 seeded decks agree with `ngspice` within `< 1e-6` relative (`1e-9 V` floor) on `.op`/`.dc`/`.ac`/`.noise` and `< 5e-3` on `.tran`, and run in `.github/workflows/ci.yml`.
- **Status**: 1.1 and 1.2 built; both engines are checked. All `.op`/`.dc`/`.ac`/`.noise` decks pass. All `.tran` decks pass since 2.1.

### 2. Adaptive LTE Timestep Control, Gear-2 Stiff Integration & Sparse LU
`ospice.py` and `viewer/spice.mjs` stepped `.tran` on a fixed `dt` using Backward-Euler startup + Trapezoidal integration and use dense Gaussian elimination (`O(N^3)`).
- **2.1** Add Milne / predictor-corrector Local Truncation Error (LTE) estimation on reactive charges/fluxes ($q_C, \phi_L, q_D$) to shrink `dt` automatically across sharp `PULSE` edges and Zener/diode switching knees, and grow `dt` during smooth plateaus, interpolating onto requested output points.
  - **Status**: built in both engines (`run_tran` / `runTran`, `tests/test_step_control.py`). On a sparse pulse train into an RC, 1,731 adaptive steps are more accurate than 80,328 fixed ones.
- **2.2** Add `.option method=gear` (2nd-order BDF / Gear-2) so stiff switching converters and high-$Q$ inductive flybacks damp numerical ringing without needing snubber hacks.
  - **Status**: built in both engines (`tests/test_gear.py`). Boost and flyback decks whose switch node rings by 10 V and 50 V under the trapezoidal rule do not ring under gear, and match ngspice to 5e-3.
- **2.3** Replace dense `Float64Array(dim * dim)` elimination in `viewer/spice.mjs` with compressed-sparse-column (CSC) Markowitz-ordered sparse `LU` (reusing the symbolic elimination tree across Newton steps and `.ac` frequency points) so 500–2,000-node post-layout decks solve under 20 ms in the browser.
  - **Status**: built (`viewer/sparse.mjs`, `tests/test_sparse.py`, `tests/bench_mesh.mjs`). The 500-node mesh solves `.op` + 31-point `.ac` in 22.5 ms at best on an Apple-silicon Mac (61 ms on the first run in a fresh process, 1,260 ms before). 2,000 nodes take about 230 ms, so the 20 ms goal is not met at that size.
- **Done when**: stiff boost/flyback converter decks converge without ringing under `method=gear`, adaptive `.tran` cuts step count by `>= 4x` on sparse pulse trains at equal accuracy, and a 500-node RC/MOS mesh solves `.op` + `.ac` in `< 50 ms` in Node.

### 3. Charge-Conserving Compact Semiconductor Models in `.sel`
Level-1 Shichman–Hodges and constant/junction-only gate capacitances cannot capture short-channel IC behavior or Ward–Dutton charge conservation.
- **3.1** Add an EKV / BSIM-lite continuous all-region MOSFET model in `sel/devices.sel` (smooth subthreshold weak-inversion `log(1 + exp(...))` through velocity-saturated strong inversion, body effect $\gamma$, and DIBL) plus Ward–Dutton terminal charges $(Q_G, Q_D, Q_S, Q_B)$ differentiated symbolically via `'[vg]`, `'[vd]`, `'[vs]`, `'[vb]` into all 16 transcapacitances $C_{ij}$ (guaranteeing $\sum_i C_{ij} = 0$ by construction).
  - **Status**: built in both engines as `LEVEL=44` (`tests/test_mosfet.py`). At 300 K the weak-inversion slope is within 2% of `n * 60 mV/dec`; a charge pump's isolated nodes keep their charge to 1.5e-16 C over 1,000 cycles. Level 1 gained the body effect and matches ngspice. ngspice has no EKV model, so the `LEVEL=44` equations are checked against theory and against Level 1 in strong inversion, not against a second implementation.
- **3.2** Extend `bjt_*` in `sel/devices.sel` to full Gummel–Poon base-charge modulation ($q_b$ high-level injection knee `IKF`/`IKR` and terminal resistances `RB`, `RC`, `RE` as internal MNA nodes).
  - **Status**: built in both engines (`tests/test_gummel_poon.py`), with `NF`/`NR`, `VAR` and the leakage pairs as well. 12 random two-stage amplifiers and sweeps through forward, saturated and inverse operation match ngspice at the corpus limits. `RB` is constant: `RBM`/`IRB` are not modelled.
- **3.3** Add `1/f` flicker noise (`KF`, `AF`) to `D`, `M`, `J`, and `Q` inside `run_noise` / `computeNoise`.
  - **Status**: built in both engines for all four devices, matching ngspice at `1e-6` (`tests/test_flicker.py`). The MOSFET takes `NLEV` 0 to 3 with ngspice's default of 2. That is the default MOS1 law in ngspice-45 (`mos1noi.c`, `sqrt(coxSquared)` = Cox). ngspice-42 has no `NLEV` and uses the older SPICE3 law `KF |Id|^AF / (f W m Leff Cox^2)`, so the same decks disagree with 42 by about `10^3` in amplitude. CI (`ubuntu-latest`) installs ngspice-45.2. ngspice has no `LEVEL=44`, so flicker on the EKV model is checked against its formula only.
- **Done when**: subthreshold slope measures `n * 60 mV/dec` at 300 K, charge-pump decks conserve total nodal charge to `< 1e-14 C` over 1,000 cycles, and `ngspice` Level-1 / GP benchmarks match.

### 4. Differentiable Circuit Sizing (`argmin` over SPICE Netlists)
Because `sel/devices.sel` and the MNA adjoint already exist, `ospice` can optimize circuits rather than merely simulate them.
- **4.1** Extend `sel/cocontent.sel` and adjoint `.ac`/`.tran` sensitivities into an `.optimize` directive (e.g. `.optimize R1(100..100k) C1(1p..1u) target ac_db(v(out), 1k)=0 ac_db(v(out), 10k)<-20`) driven by L-BFGS-B in Python (`sel`) and in the browser worker.
  - **Status**: built in both engines (`optimize.py`, `viewer/optimize.mjs`, a worker in the page). Targets are gain, phase, unity-gain frequency, phase margin, operating point and voltage at a time. The filter and the op-amp of the "done when" line are presets 11 and 12, tested in both engines; ngspice measures the sized op-amp's margin. Two departures: `sel/cocontent.sel` was not extended (Python calls the L-BFGS-B that SEL itself calls), and `tran` targets use finite differences, not an adjoint.
- **4.2** Generalize `live.py` so arbitrary user SPICE decks (not only the three precompiled `viewer/live/` ensembles) emit custom WebGPU Monte Carlo WGSL shaders on demand or interpret a compact Batched-MNA WGSL kernel in the browser for instant 4,096-trial yield histograms on any netlist.
  - **Status**: built in the browser: `.mc` and the MONTE CARLO tab. `live.py` emits every device equation as WGSL, and `viewer/mckernel.mjs` writes one shader per deck around them for `.op`, `.ac` and `.tran`. Trials share the nominal circuit's time steps. Every device kind is compared with the double-precision engine, and drawn trials with ngspice. Departures: `ospice.py` does not run `.mc`, and long switching decks take seconds, not an instant.
- **Done when**: `.optimize` synthesizes a 4th-order Sallen–Key / Chebyshev filter and a CMOS op-amp compensation network to meet gain/phase-margin targets automatically, verified by tests.

### 5. Schematic Capture & Mixed-Signal Co-Simulation with `owaveform` / `sel2rtl`
- **5.1** Upgrade `viewer/schematic.mjs` from read-only auto-layout + click-to-probe into a bidirectional schematic editor (drag components onto a snap grid, draw orthogonal wires, double-click values to update the SPICE deck in place while preserving hand-authored comments).
  - **Status**: built. The netlist text is the only state, and each edit changes only the tokens it has to. `viewer/layout.mjs` places parts on a grid and routes orthogonal wires; `tests/test_schematic.py` reads the netlist back from the drawing for every preset and 250 generated decks. Wires are routed automatically between the pins that the user joins, so their bends can't be drawn by hand.
- **5.2** Build an analog-digital bridge (`A2D` Schmitt-trigger / CMOS threshold ports and `D2A` finite-slew / $R_{\text{out}}$ drivers) connecting `owaveform`'s event-driven 4-state Verilog / LUT4 kernel to `ospice`'s continuous MNA solver so a `sel2rtl` digital controller can close the loop around an analog plant in one browser tab.
- **Done when**: a `sel2rtl`-synthesized PWM digital buck controller drives an `ospice` $LC$ + MOSFET + diode power stage in closed loop in the browser and matches discrete-time reference traces.
  - **Status**: built, with `owaveform` 0.2.0 from npm. `sel/buck.sel` compiled by `sel2rtl` 0.5.4 regulates 12 V to 3.3 V through a 1 A load step (preset 14), and `tests/test_digital.py` runs it in headless Chrome too. Registers equal `sel2rtl`'s reference and Icarus Verilog at every clock; the output is within 25 mV (7 mV rms) of difference equations that share no code with it. `map=lut4` gives the same registers over the first 0.3 ms, but takes tens of seconds for the full 3 ms. Not tried on hardware.

---

## Open / Future Work

1. **Adjoint `.tran` Sensitivity in `.optimize`**: `.op`, `.dc`, and `.ac` sizing targets use exact MNA transpose gradients, whereas `.tran` targets currently use central finite differences over fixed steps.
2. **2,000+ Node Sparse LU Throughput**: Markowitz CSC LU (`viewer/sparse.mjs`) solves the 500-node mesh `.op` + 31-point `.ac` in ~22 ms (`< 50 ms` target met), while 2,000 nodes take ~220 ms.
3. **Additional SPICE Primitives & Temperature Sweeps**: Transmission lines (`T`/`O`), sweeps over temperature (`.temp` itself works, one temperature per deck), `.pz` pole-zero extraction, Gummel–Poon `RBM`/`IRB`, MOSFET `LEVEL` 2 and 3, and `{expression}` values on element lines.
4. **Hardware GPU Timing Benchmarks**: Add reproducible GPU benchmark scripts characterizing `.mc` wall-clock scaling across discrete and Apple Silicon GPUs (separate from CI's software-Vulkan correctness check).
