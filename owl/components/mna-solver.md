# mna-solver

analog spice netlist parser and modified nodal analysis solver implemented with matching semantics in both the reference command-line engine and the browser engine.

## state

- parsed circuit deck: elements, `.model` cards, `.subckt` definitions, `.param` expressions, `.ic` and `.nodeset` initial conditions, and analysis directives
- compressed-sparse-column jacobian matrix, symbolic Markowitz elimination tree, and nodal voltage plus branch-current solution vectors
- reactive capacitor charges, inductor fluxes, and nonlinear junction charges across time steps

## capabilities

- parse spice decks containing `R`, `C`, `L`, coupled `K` inductors, independent `V`/`I` sources (`DC`, `AC`, `SIN`, `PULSE`, `EXP`, `PWL`, `SFFM`), controlled `E`/`G`/`F`/`H` sources, `B` expression sources, `S`/`W` switches, `D`, `M`, `J`, `Q`, `.global` nodes, and nested `.subckt` / `X` hierarchies
- read `SFFM(VO VA FC MDI FS TD PHASEM PHASEC)` and a `PULSE` without a width as `ngspice` 47 does; version 45 takes `FC` and `FS` the other way round and keeps such a pulse up
- take a deck's first line as its title, whatever it starts with, as `ngspice` does
- read a source's plain leading value rather than a later `DC` value, the last of several `DC` values, and `x` after a number as a unit rather than a factor, as `ngspice` does
- accept `{expressions}` as values, and `.param` cards and parameters in subcircuits, with a name looked up where the subcircuit is defined, as `ngspice` does, but with the values on an `X` line worked out by the caller's names alone, where `ngspice` prefers a parameter of the same name that the subcircuit has [partial: `.func` is refused by name]
- take `if(c, a, b)` and `limit(x, lo, hi)` as `LTspice` and `PSpice` define them, for `ngspice` has no `if()` and its `limit(nominal, spread)` is random, do what most simulators do where they differ, and refuse by name where there is no such majority (decided by the user)
  - `if(c, a, b)` is `a` where `c` is true and `b` elsewhere; `LTspice` calls a number above `0.5` true (help, "B. Arbitrary Behavioral Voltage or Current Sources"), `PSpice` asks for a Boolean expression (PSpice A/D Reference Guide 16.5, "Numeric expression conventions"), and `ngspice` calls any number but `0` true (manual, 2.11.5), so `c` is a comparison, a combination of comparisons, or a fixed number that is `0` or above `0.5`
  - `limit(x, lo, hi)` is `lo` below `lo`, `hi` above `hi` and `x` between, as in all three (`ngspice` manual, 12.11.2, as a function to add); it is `min(max(x, lo), hi)`, as `LTspice` and the `ngspice` manual write it, so where `lo > hi` it is `hi`, though `PSpice` gives `lo` for an `x` below both bounds; the bounds may change during a run
  - `limit(a, b)` is refused, since it is a random number in `ngspice` (manual, 2.11.5) and is not defined elsewhere
- group comparisons as `ngspice` does: from the left on one level in braces, so `{2==1<3}` is `1`, and `<` before `==` in a `B` source
- part from `ngspice` on purpose in two places in braces: a power binds before a sign wherever it stands, so `{2*-3^2}` is `-18` like `{-3^2}` is `-9`, where `ngspice` gives `18`; and `mil` is `25.4e-6` there as on an element line, so `{20mil*2}` is `1.016e-3`, where `ngspice` reads milli and gives `0.04`
- accept a `.model` card whose brackets span lines without a `+`, and `VDMOS` and `LEVEL=3` transistors [partial: the brackets are; `VDMOS` and `LEVEL=3` are refused by name, and `1` external corpus deck stops at each]
- solve nonlinear `.op` operating points using damped Newton-Raphson with pn-junction voltage limiting, then source stepping, then `gmin` stepping; a solution is accepted when the worst nodal current error is below `1e-11 A` and the last step below `1e-10`, or `1e-9 A` and `1e-12`, and otherwise only if the error is below `1e-5 A` and the last step moves no unknown by more than `1e-9` of its own size, or of `1` where it is smaller; that is judged once `3` steps in all have been no smaller than the smallest before them, as rounding leaves nothing more to gain, and at the iteration limit
- sweep 1d and 2d `.dc` transfer curves across independent sources, resistors, and `temp`
- take a resistor's value as written, negative ones too, with a size below `1e-15` ohm read as `1e-15` of the same sign, and refuse `.noise` by name for a circuit with a negative resistor, whose noise `ngspice` takes off that of the others
- refuse a circuit whose equations have no single solution with a message that says so, by one rule in both engines: they are singular if errors of `4 * 2^-52` in each stamped value could make them so, that is, if the sum of `abs(g * d log(det) / dg)` over all values `g` but a source's whole-number gains, worked out with `400` bits or `120` digits, reaches `2^50`, in a part of the circuit that is not at zero [partial: looked at in the operating point, every `.dc` point and the first step of `.tran uic`, not at later `.tran` steps or `.ac` frequencies; an estimate in double precision clears most circuits first, and lets about `1` in `100` singular ones by where resistors span `12` decades, `1` in `400` at `6`, whose answer is then still printed]
- refuse a loop of only voltage sources and inductors at an operating point, naming a current in it: the current around the loop has no single value there, though it has one in `.tran uic`
- show the output noise in the workbench without an input-referred one where a deck has no `V`, `E`, `L` or `H` part
- refuse `.sens v(0)` and `.noise v(0)` by name
- run at the temperature of `.temp` where a deck has both that and `.options temp`, in either order, as `ngspice` does
- solve small-signal `.ac` frequency-domain Bode magnitude/phase responses (`DEC`, `OCT`, `LIN`) and `.noise` output and input-referred spectral densities (the input being a `V` or an `I` source, in V or A per root hertz; thermal, shot, and `1/f` flicker in a single adjoint transpose solve per frequency) around the converged `.op` linearization from symbolic `.sel` device conductances and transcapacitances
- sweep small-signal `.ac` Bode and adjoint `.noise` transfer functions across parametric bias or temperature grids and extract complex loop-gain stability margins (`STB` return-ratio Bode/Nyquist) and periodic steady-state (`PSS` / `.pnoise`) oscillator phase noise directly from symbolic `.sel` Jacobians [not-implemented: single-bias `.ac` Bode and `.noise` sweeps are implemented; parametric `.ac`/`.noise` bias-temperature families, middlebrook/Tian `.stb` loop-probe analysis, and `.pss`/`.pnoise` harmonic balance are not yet built]
- integrate `.tran` waveforms with Milne predictor-corrector local truncation error control at `1e-5` of each charge's or flux's scale, restarting at every source corner and switch flip, with selectable trapezoidal or second-order Gear (`.option method=gear`) stiff integration
- compute `.sens` dc operating-point sensitivities with respect to device and model parameters via the transpose jacobian
- solve a 500-node passive and mosfet mesh (`.op` plus 31-point `.ac`) in under `50 ms` using Markowitz sparse LU, best of `12` runs [partial: the browser engine only, checked on every push; python takes about `160 ms`]
- solve the same mesh at 2,000 nodes in under `20 ms` [not-implemented: `139 ms` at best on an Apple-silicon mac, where 500 nodes take `18 ms`]
- simulate lossless or lossy transmission lines (`T`, `O`), saturating magnetic cores, and `.pz` pole-zero extraction [not-implemented: `T`, `O`, and `.pz` are refused by name]

## interfaces

exposes:
- batch netlist analysis API returning operating-point tables, sweep axes, complex `.ac` vectors, interpolated `.tran` traces, and `.noise` / `.sens` reports
- refusal diagnostics naming unsupported cards, malformed parameters, or non-convergent nodes

depends on:
- [device-models](device-models.md) for nonlinear device currents, charges, and symbolic partial derivatives

## invariants

- reference and browser solvers agree with `ngspice` within the limits of [differential-verification](../behaviors/differential-verification.md) on all `250` seeded fuzz decks and every built-in preset [partial: the digital buck preset runs in the browser engine only]
- stiff boost and flyback switching converters run under `.option method=gear` with less than `1 mV` of lasting step-to-step ringing at the switch node, where the trapezoidal rule rings by more than `1 V`, and stay within `5e-3` of `ngspice`
- on a sparse pulse train the adaptive step takes at most a quarter of the steps of a fixed one, and is the more accurate
- a deck that cannot be read is refused with a message, never a crash
- a circuit that has one solution and is solved is never refused as singular: nodes that only `gmin` holds, resistors from `1e-15` to `1e15` ohm and negative ones that nearly cancel are kept
