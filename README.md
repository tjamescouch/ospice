# ospice

Open Simulation Program with Integrated Circuit Emphasis — a browser-native analog SPICE circuit simulator and monochrome CRT oscilloscope written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel) within the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) open scientific instrument suite.

**[Open it in your browser](https://tjamescouch.github.io/ospice/)** — zero install, zero backend: edit a SPICE netlist or wire an IEEE schematic, press **RUN**, and inspect waveforms on a calibrated `10 × 8` phosphor oscilloscope alongside Bode plots, FFT harmonics, X–Y phase portraits, adjoint noise/sensitivity, `.optimize` circuit sizing, `.digital` Verilog-in-the-loop, and WebGPU Monte Carlo yield clouds.

![ospice monochrome schematic and 2,048-circuit WebGPU Monte Carlo phosphor oscilloscope traces](viewer/social-preview.png)

Half of traditional SPICE is thousands of lines of hand-derived C partial derivatives (`gm`, `gds`, junction conductances, parameter sensitivities, and transcapacitances) written to stamp the Modified Nodal Analysis Jacobian. In `ospice`, semiconductor equations live once in [`sel/devices.sel`](sel/devices.sel) and SEL differentiates them symbolically (`'[v]`, `'[vgs]`, `'[vds]`, `'[vbe]`, `'[vbc]`, `'[Is]`, `'[vto]`), compiling directly to browser JavaScript and WebGPU WGSL via [`sel2metal`](https://github.com/tjamescouch/sel2metal).

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -n auto                  # dual-oracle closed-form theory + 250 seeded decks against ngspice
.venv/bin/python tests/corpus/corpus.py   # 64 external MIT-licensed decks + 26 reference circuits vs ngspice
.venv/bin/python src/run.py               # serve viewer/ locally on http://127.0.0.1:8766
```

## Physics in Selection Calculus (`sel/`)

Every nonlinear device conductance, Ward–Dutton transcapacitance, DC `.sens` parameter partial, and variational operating point is differentiated symbolically from `.sel`:

1. **Shockley + Zener Diode Constitutive Law & Symbolic Conductance** ([`sel/devices.sel`](sel/devices.sel)):

```math
I_{D,z}(v) = I_S\big(\mathrm{lim\_exp}(v / nV_T) - 1\big) - \mathbf{1}_{B_V \gt 0}\,I_{BV}\,\mathrm{lim\_exp}\!\left(-\frac{v + B_V}{nV_T}\right) + g_{\min} v, \qquad g_d(v) = \frac{\partial I_{D,z}}{\partial v}
```

```sel
diode_i_z(v, Is, nVt, bv, ibv, hasBv, gmin) =
  Is * (lim_exp(v / nVt) - 1.0) -
  (hasBv > 0.5) * ibv * lim_exp((0.0 - (v + bv)) / nVt) +
  gmin * v

diode_g_z(v, Is, nVt, bv, ibv, hasBv, gmin) = '[v] diode_i_z(v, Is, nVt, bv, ibv, hasBv, gmin)
```

2. **Charge-Conserving `LEVEL=44` Continuous-Inversion MOSFET & 16 Symbolic Transcapacitances** ([`sel/devices.sel`](sel/devices.sel)):

```math
Q_G + Q_D + Q_S + Q_B = 0, \qquad C_{ab}(V_G, V_D, V_S, V_B) = \frac{\partial Q_a}{\partial V_b}, \qquad \sum_{a \in \{G,D,S,B\}} C_{ab} = 0
```

```sel
ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) =
  0.0 - ekv_qd(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
      - ekv_qs(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
      - ekv_qb(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)

ekv_cgg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) = '[vg] ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
ekv_cgd(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) = '[vd] ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
ekv_cgs(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) = '[vs] ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
ekv_cgb(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut) = '[vb] ekv_qg(vg, vd, vs, vb, vto, phi, gam, eta, cox, ut)
```

3. **Millar Variational DC Co-Content Operating Point** ([`sel/cocontent.sel`](sel/cocontent.sel)):

```math
\hat{\mathbf{v}} = \arg\min_{\mathbf{v} \in \mathbb{R}^N} \left[ \frac{1}{4}\sum_{i,j} G_{ij}(v_i - v_j)^2 + \frac{1}{2}\sum_i G_{\mathrm{gnd},i} v_i^2 + \sum_k \int_0^{(\mathbf{A}_d \mathbf{v})_k + V_{\mathrm{off},k}} I_{D,k}(u)\,du - \sum_i I_{\mathrm{ext},i} v_i \right]
```

```sel
cocontent(v) =
  0.25 * (+[i, j] G[i, j] * (v[i] - v[j])^2) +
  0.5  * (+[i] Ggnd[i] * v[i]^2) +
  (+[k] diode_J((+[i] Ad[k, i] * v[i]) + Voff_d[k], Is_d[k], nVt_d[k], gmin)) -
  (+[i] Iext[i] * v[i])

op = @[v: [N]] cocontent(v)
op via newton
```

## Highlights

- **Symbolic `.sel` Devices & Analyses**: `R`, `C`, `L`, coupled `K` transformers, `V`/`I` (`DC`, `AC`, `SIN`, `PULSE`, `EXP`, `PWL`, `SFFM`), `E`/`G`/`F`/`H` and expression `B` sources, `S`/`W` switches, Shockley + Zener `D`, Level-1 & continuous-inversion `LEVEL=44` `M` MOSFETs, `J` JFETs, Gummel–Poon `Q` BJTs, `.subckt` hierarchy, `.op`, 1D/2D `.dc`, `.ac` (voltages and branch currents), adaptive Trapezoidal/Gear-2 `.tran`, and symbolic adjoint `.noise` & `.sens`.
- **CRT Hardware Oscilloscope & Live Schematic**: Calibrated `1–2–5` `VOLTS/DIV` & `TIME/DIV`, rising/falling edge trigger (`◂T`, `0▸`), phosphor beam bloom, `● LIVE SWEEP`, dual cursors (`Δt`, `1/Δt`, `ΔV`), and bidirectional netlist ↔ schematic editing.
- **Differentiable Sizing, WebGPU `.mc` & Mixed-Signal Verilog**: Automatic component sizing (`.optimize`), 4,096-trial WebGPU Monte Carlo yield histograms (`.mc`), and mixed-signal Verilog/LUT4 co-simulation (`.digital`).
- **Dual-Oracle Verified against `ngspice` & Closed-Form Theory**: Held side-by-side against `ngspice` and independent non-`.sel` analytical/state-space oracles across DC, AC Bode, symbolic `.sens`, stiff nonlinear transients, 250 seeded multi-family SPICE decks, and an external MIT-licensed GitHub corpus in CI.

## Verification & Known Limits

- **Checked in CI on every push** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):
  - **Universal Dual-Oracle suite** ([`tests/test_dual_oracle.py`](tests/test_dual_oracle.py), [`src/reference.py`](src/reference.py)): holds both `src/ospice.py` and `viewer/spice.mjs` side-by-side against `ngspice` and independent closed-form / Radau state-space solvers across DC operating points, Millar co-content (`< 1e-10 V`), 5-region CMOS VTC, AC Bode magnitude/phase and branch currents, symbolic `.sens` across all devices, RC/RLC step damping regimes, `EXP`/`SFFM` waveforms, stiff Shockley diode rectifiers, and 3-stage/5-stage CMOS ring oscillators.
  - **250 seeded decks against `ngspice`** ([`tests/test_ngspice.py`](tests/test_ngspice.py)): 7 circuit families solved by `ngspice`, `src/ospice.py`, and `viewer/spice.mjs` (`1e-6` relative with `1e-9` V/A floor on `.op`/`.dc`/`.ac`, `1e-6` relative with *no* floor on `.noise`, `5e-3` of peak on `.tran`).
  - **External MIT-licensed SPICE corpus** ([`tests/corpus/corpus.py`](tests/corpus/corpus.py), [`.github/workflows/corpus.yml`](.github/workflows/corpus.yml)): 64 pinned SPICE decks from 19 MIT-licensed GitHub projects plus 26 reference circuits (`tests/corpus/circuits/`), sanitized against untrusted `.control`/`*#` shell directives, solved in `ngspice`, `src/ospice.py`, and `viewer/spice.mjs`, and regression-gated against [`tests/corpus/baseline.json`](tests/corpus/baseline.json) (many external decks are not `ok` yet and are tracked honestly by status and first difference).
  - **Per-feature verification**: OWL specification & `TeX`-above-`SEL` compliance (`test_owl_spec.py`), adaptive LTE `.tran` step control (`test_step_control.py`), `.option method=gear` stiff converters (`test_gear.py`), Markowitz sparse LU (`test_sparse.py`, `bench_mesh.mjs`), `LEVEL=44` MOSFET subthreshold slope & 1,000-cycle charge conservation (`test_mosfet.py`), Gummel–Poon BJTs (`test_gummel_poon.py`), temperature, instance area, switches, expression sources, bulk diodes, oxide capacitances and starting conditions (`test_devices.py`), `1/f` flicker noise (`test_flicker.py`), `.optimize` filter & op-amp synthesis (`test_optimize.py`), WebGPU float32-vs-float64 `.mc` on software Vulkan (`test_mc.py`), headless Chrome schematic + ARIA DOM interaction (`test_schematic.py`), corpus sanitization (`test_corpus.py`), and Icarus Verilog + `ngspice` closed-loop `.digital` buck co-simulation (`test_digital.py`).
- **No external compiler needed to run or test**: Compiled `.sel` outputs (`viewer/devices.sel.mjs`, `viewer/devices.wgsl.mjs`, `viewer/live/*.wgsl`, `viewer/buck.cir`) are committed as standalone files. Serving the app and running the full CI test suite only need Python, Node, `ngspice`, and `iverilog`; `sel2metal` (`src/live.py`) and `sel2rtl` (`src/buck.py`) are only needed when changing `sel/*.sel`.
- **Known limits**:
  - **Device scope**: MOSFETs implement Level-1 (with body effect) and EKV-style continuous-inversion `LEVEL=44` (checked against theory and charge conservation, not foundry BSIM3/BSIM4/PSP model cards); MOSFET `LEVEL` 2 and 3 and Gummel–Poon `RBM`/`IRB` are missing. Most model parameters that `ngspice` acts on and `ospice` lacks are refused by name; a few temperature coefficients (`TBF1`, `TRB1`, `VTOTC` and others) are still ignored, as are unknown dot-cards. Unknown `NAME(...)` source waveforms are refused by name. No `{expression}` values on element lines, transmission lines, saturating cores, `.temp` sweeps (one temperature per deck), or `.pz`.
  - **Browser-only & performance caveats**: `.mc` and `.digital` run in `viewer/spice.mjs` (not `src/ospice.py`). `.optimize` uses exact adjoint gradients on `.op`/`.dc`/`.ac` and finite differences on `.tran`. Decks with `B` sources, switches, `XCJC` below 1 or Level-1 oxide capacitance run `.mc` in double precision on the CPU, with fewer trials. In WebGPU's 32 bits a very large conductance beside small ones (a 100 µF bypass at 20 MHz, say) costs accuracy, and the panel shows how much. WebGPU `.mc` wall-clock speed depends on client GPU hardware (CI verifies numerical agreement on Mesa software Vulkan, not GPU throughput).

## Documentation & Examples

- **[Example Gallery (`examples/`)](examples/README.md)** — visual gallery of solved SPICE decks with direct `#deck=` oscilloscope links.
- **[Technical Reference (`docs/REFERENCE.md`)](docs/REFERENCE.md)** — schematic shortcuts, CRT scope controls, `LEVEL=44` MOSFET parameters, `.optimize` / `.mc` / `.digital` syntax, external SPICE corpus methodology, and repository map.
- **[Implementation Status & Roadmap (`docs/PLAN.md`)](docs/PLAN.md)** — completed stages 1–5, departures, and open work.
- **[Specification (`owl/product.md`)](owl/product.md)** — product architecture, component contracts, and behavior specs (part of the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) ecosystem).
- **License**: [MIT](LICENSE).
