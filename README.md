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
brew install ngspice                                    # or apt-get install ngspice; the tests need it on PATH
.venv/bin/pytest -n auto                                # analytical & variational theory, and 250 decks against ngspice
.venv/bin/python run.py                                 # serves viewer/ on 127.0.0.1:8766
```

## Capabilities

- **Devices**: `R`, `C`, `L`, `K` (coupled inductors / transformers), `V` & `I` (`DC`, `AC`, `SIN`, `PULSE`, `PWL`), `E` / `G` / `F` / `H` controlled sources, `D` (Shockley + reverse Zener breakdown `BV`/`IBV` + `CJO`/`VJ`/`M`/`TT`), `M` (`NMOS`/`PMOS` Level-1 with body effect `GAMMA`/`PHI`, or the EKV-style `LEVEL=44` below, + `CGS`/`CGD`/`CBD` with `PB`/`MJ`), `J` (`NJF`/`PJF` JFET), `Q` (`NPN`/`PNP` Gummel–Poon: `IS`/`BF`/`BR`/`NF`/`NR`, Early `VAF`/`VAR`, high-level injection `IKF`/`IKR`, leakage `ISE`/`NE`/`ISC`/`NC`, terminal resistances `RB`/`RC`/`RE`, `CJE`/`VJE`/`MJE`/`CJC`/`VJC`/`MJC`/`TF`/`TR`; not `RBM`/`IRB`, `XTF`/`VTF`/`ITF`, `XCJC` or a substrate), `.subckt` / `.ends` + `X` hierarchy, `.param`, and `.ic` initial conditions.
- **Analyses**: `.op` (with per-device power and small-signal `gm`/`gds` table), `.dc` (1D transfer curves and 2D nested transistor curve-tracer families), `.ac` (Bode magnitude, phase, `-3 dB` bandwidth, unity-gain frequency, and phase margin), `.tran` (trapezoidal + `pnjlim`, step set by local truncation error, KCL residual checked at every step; `.option step=fixed` turns the control off, `.option method=gear` selects Gear-2 for stiff switching circuits), `.noise` (adjoint Johnson thermal + shot noise spectral density and integrated $\text{V}_{\text{rms}}$, checked against $kT/C$), and `.sens` (exact adjoint normalized sensitivities $p\,\partial V/\partial p$).
- **Workbench**: an IEEE schematic that edits the netlist (below) with click-to-probe node pills, dual measurement cursors (`A` & `B`, $\Delta t$, $1/\Delta t$, $\Delta V$), wheel zoom & pan, Cooley–Tukey FFT harmonic spectrum & THD%, X–Y Lissajous phase portraits, `#deck=` share links, CSV export, `.mc` yield histograms for the deck on screen, and a 2,048-circuit WebGPU `.sel` Monte Carlo phosphor density cloud.

The schematic and the netlist are two views of one text. Type in the netlist and the drawing follows; on the
drawing:

| To | Do |
| --- | --- |
| move a part | drag it; it lands on a 10-unit grid and the wires follow |
| turn or mirror it | select it, then `R` or `F` |
| connect | drag from a pin to a pin, a wire, or a ground or supply symbol; `G` then a pin grounds it |
| disconnect | select a wire or a pin, then `Delete` |
| change a value, source or model | double-click the part |
| add or remove a part | drag it from the toolbar; select it, then `Delete` |
| undo | `⌘Z` or `Ctrl+Z` in the schematic |

Each edit changes only the tokens it has to, so comments and spacing stay. Places are kept in `*@` comment lines,
which other simulators skip. Wires are routed for you: you choose what they join, not where they bend. Connecting
two nets renames one of them in the parts and in every `v(...)` of a directive. The inside of a `.subckt` can't be
edited on the drawing, and MOSFETs, JFETs, controlled sources and `K` have to be typed in.

`LEVEL=44` is a MOSFET that is smooth from weak to strong inversion, with terminal charges that sum
to zero:

| Parameter | Meaning | Default |
| --- | --- | --- |
| `VTO`, `KP`, `LAMBDA` | threshold, transconductance, output slope, as in Level 1 | 0.7 V, 1.2e-4 A/V², 0 |
| `GAMMA`, `PHI` | body effect and surface potential | 0.5 √V, 0.7 V |
| `ETA` | threshold lowering per volt of drain–source bias (DIBL) | 0 |
| `UCRIT` | critical field for velocity saturation, V/m | off |
| `COX` or `TOX` | oxide capacitance in F/m², or thickness in m | no channel charge |

It follows the EKV formulation but is not EKV 2.6 or 3.0, so model cards for those need refitting.
Level 1 has no channel charge: its gate capacitances are `CGS`/`CGD`/`CGSO`/`CGDO` only, and `TOX`, which adds
them in other simulators, does nothing here.

`.optimize` sizes parts until the deck meets its targets, and says which it missed:

```spice
.optimize Rz(10..100k) Cc(50f..20p) M1.W(1u..100u)
+ target pm(v(out))=65 ugf(v(out))=10meg ac_db(v(out), 100)>60
```

A part is an `R`, `C`, `L`, controlled-source gain, source DC value, or a MOSFET's `.W`/`.L`. Targets take
`=`, `<` or `>`: `ac_db` and `ac_phase` at a frequency, `ugf` and `pm` (searched over the deck's `.ac` range),
`dc`, and `tran` at a time. `=` counts as met within 0.1 dB, 0.5°, 1 % of a frequency or 0.1 % of a voltage. It
searches from the deck's own values, then from seven more points; a miss means it found no answer, not
that there is none.

`.mc` draws a deck's parts at random and counts the copies that meet the limits (browser only; `ospice.py`
ignores the line):

```spice
.mc 4096 R*(5%) C1(10%) M*.VTO(3m gauss) nch.KP(10%) seed=3
+ target pm(v(out))>60 ac_db(v(out), 1k)>-3 dc(v(out))
```

`R*` varies each match on its own; `M1.VTO` varies one device, `nch.VTO` every device of that model
together. `5%` is uniform within ±5 %, `5% gauss` has that standard deviation, and without `%` the number is
in the part's own unit. Targets are those of `.optimize` with `<`, `>` or no limit. Without a `.mc` line the
MONTE CARLO tab varies every `R`, `C` and `L` by 5 %. It cannot vary `K`, `RB`/`RC`/`RE`, or a source with a
waveform.

The page writes a WebGPU shader for the deck and solves all trials at once in 32 bits. Each trial is
solved as its difference from the double-precision nominal circuit, on that circuit's own time steps. A trial
that does not settle is redone in double precision (at most 256; the rest count as failures), and eight others are
solved again in double precision so that the page can show how far apart the two are. In `tests/test_mc.py` that is
within 0.5 % for `.tran`, 0.001 dB and 0.01°. Without WebGPU it runs up to 256 trials in double precision.

`.digital` runs a Verilog design beside the circuit, clocked by itself (browser only; `ospice.py` refuses the deck):

```spice
.digital buck clk=25.6meg reset=4
.a2d in_v v(out) bits=10 lo=0 hi=4 shift=5 on=r_soc[13]
.d2a r_gate[13] v(g) lo=12 hi=0 x=12 rout=5 tr=20n
.verilog
module buck(input clk, input rst, input signed [15:0] in_v, ... output reg signed [15:0] r_gate);
...
.endverilog
```

`.a2d` drives an input from a node: one bit through a threshold (`vth=`) or a Schmitt trigger (`vil=`, `vih=`), or
with `bits=` a converter that reads when the signal in `on=` rises. `.d2a` drives a node from an output through
`rout`, taking `tr` from one level to the other; `x=` is the level for an unknown bit, and `z` lets go. The design
runs in `owaveform`'s 4-state kernel, or with `map=lut4` as the LUT4 netlist its synthesizer makes. The solver's steps
end where an output changes or an input crosses its threshold. `reset=` holds `rst` high for that many clocks.
Logic has no delay of its own, and `.optimize` and `.mc` do not run with `.digital`.

Preset 14 is a 12 V to 3.3 V buck converter whose controller is `sel/buck.sel`, compiled by `sel2rtl`.
`tests/test_digital.py` checks it against tools that share no code with the kernel or the solver:

| Part | Against | Result |
| --- | --- | --- |
| every register at every clock | `sel2rtl`'s reference, and Icarus Verilog | equal |
| the LUT4 netlist, first 0.3 ms | the Verilog | equal |
| the power stage, given the same gate drive | ngspice | within 0.5 % of the peak; within 5 mV at a tenth of the step |
| the closed loop | difference equations written by hand (`tests/buck_reference.py`) | within 25 mV, 7 mV rms (the equations give the diode one fixed drop) |

| File | What it is |
| --- | --- |
| `sel/devices.sel` | Shockley/Zener diode, Level-1 and EKV-style MOSFETs, JFET, and Gummel–Poon BJT equations + symbolic Jacobians |
| `sel/cocontent.sel` | Millar's co-content variational principle: DC `.op` as `@[v: [N]] cocontent(v)` |
| `sel/ensemble.sel` | 2,048-circuit nonlinear transient dynamics + KCL current-balance ledger |
| `sel/live.sel` | WebGPU step and KCL ledger targets compiled by `sel2metal` |
| `ospice.py` | SPICE netlist/subcircuit parser, MNA `.op`/`.dc`/`.ac`/`.tran`, and adjoint `.noise`/`.sens` |
| `optimize.py`, `viewer/optimize.mjs` | `.optimize`: adjoint gradients and L-BFGS-B, in Python and in the browser |
| `viewer/mc.mjs`, `viewer/mckernel.mjs` | `.mc`: draws, yield, and the WGSL Newton and complex LU written for each deck |
| `reference.py` | independent closed-form answers (Lambert-W, exact ODE, Bode transfer functions), used only by tests |
| `live.py` | compiles `sel/` to `viewer/devices.sel.mjs`, `viewer/devices.wgsl.mjs` and `viewer/live/*.wgsl` |
| `viewer/sparse.mjs` | sparse LU for the browser engine: one Markowitz ordering, replayed across Newton steps and frequencies |
| `viewer/worker.mjs`, `viewer/deckedit.mjs` | runs `.optimize` and `.mc` off the page's thread; changes values, nets and parts in a netlist without touching the rest |
| `viewer/layout.mjs`, `viewer/schematic.mjs` | where parts and wires go; the drawing and its mouse and keys |
| `viewer/digital.mjs`, `viewer/owaveform.mjs` | `.digital`: the bridge between solver and Verilog kernel; `owaveform` 0.2.0, bundled by `vendor/owaveform` |
| `sel/buck.sel`, `buck.py`, `viewer/buck.cir` | the buck's controller, what compiles it to Verilog, and the deck that holds both |
| `viewer/index.html` | zero-dependency monochrome SPICE workbench and WebGPU phosphor ensemble viewer |
| `tests/corpus/` | other people's MIT-licensed SPICE projects, and reference circuits of our own, against ngspice |
| `tests/ngspice_oracle.py`, `tests/fuzz_decks.py` | batch ngspice runner and the seeded 250-deck generator behind `tests/test_ngspice.py` |

## What ngspice checks

`tests/test_ngspice.py` solves 250 seeded decks with ngspice and with both engines (`ospice.py`
and `viewer/spice.mjs`). Seven circuit families (ladders with controlled sources, diode/Zener
clippers, MOS stages, CMOS chains, bipolar amplifiers, JFET followers, coupled inductors) cycle
through `.dc`, `.ac`, `.tran` and `.noise`; every deck also solves `.op`.

| Analysis | Limit at every point |
| --- | --- |
| `.op` `.dc` `.ac` | `1e-6` relative, `1e-9` floor |
| `.noise` | `1e-6` relative, no floor (densities are themselves near `1e-9`) |
| `.tran` | `5e-3` of the trace's largest magnitude |

Both simulators are set to the same `kT/q`: ngspice uses the 2014 CODATA constants, ospice the
2018 ones. ngspice's tolerances are tightened so its own error is small.

`tests/test_mosfet.py`, `tests/test_gummel_poon.py` and `tests/test_flicker.py` hold the Level-1 body
effect, the full BJT model and 1/f noise (`KF`, `AF`, and `NLEV` 0 to 3 on a MOSFET) to the same limits. Nothing here covers `CBS` or
bulk junction current (ospice has neither), the `LEVEL=44` equations (ngspice has no such model), `PULSE` with zero rise or fall time, `.ic`, `.subckt`, `.sens`, temperatures other
than 27 C, or circuits that oscillate on their own; the corpus below has some of these. The WebGPU ensemble is checked
separately, and `tests/test_mc.py` compares a few of the `.mc` trials with ngspice.

### Other people's circuits

```bash
.venv/bin/python tests/corpus/corpus.py                    # all of them; --filter spicesharp for some
```

`tests/corpus/manifest.json` names SPICE decks from MIT-licensed projects on GitHub, each pinned to a
commit, and reference circuits of our own (`tests/corpus/circuits`): op-amps, stiff and switching
transients, extreme values, MOSFET and BJT models. The runner downloads the decks to `.cache/corpus`,
solves each with ngspice and with both engines, and applies the limits above, with `.tran` compared at every
time ospice prints. The projects were chosen because they hold complete circuits that ngspice can judge,
whether or not ospice gets them right. ngspice judges a transient only if a
step limit four times shorter moves its own answer by less than half the limit.

`tests/corpus/baseline.json` records how each deck fares in each engine: `ok`, `wrong` (an answer that is not
ngspice's), `refused` (ospice says that it cannot read the deck), `unsolved`, `crash` or `timeout`. **Many are
not `ok`**, and the report lists every one with its first difference. A run fails if any deck does worse than
recorded, and also if one does better, until `--update-baseline` records it.

Downloaded decks are untrusted, and ngspice runs shell commands from a deck's `.control` block and from
comments that start with `*#`. The runner removes both, keeping only the analyses they ask for, and refuses
parts that read files. `.github/workflows/corpus.yml` runs the corpus every night and on pull requests that
touch an engine or the corpus.
