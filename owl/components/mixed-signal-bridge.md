# mixed-signal-bridge

closed-loop co-simulation coupling continuous analog modified nodal analysis with event-driven four-state Verilog and `LUT4` digital RTL gates.

## state

- analog-to-digital (`.a2d`) port states: a Schmitt trigger that falls at `vil` and rises at `vih` (both `2.5 V` unless given, never `vil` above `vih`), or a converter of up to `32` bits (`10` unless given) between `lo` and `hi`, sampled on a named digital signal
- digital-to-analog (`.d2a`) Norton driver states: `lo` `0 V`, `hi` `5 V`, `rout` `50` ohm, transition time `tr` `10 ns`, and the level driven for an unknown bit, `x`, halfway between, unless given
- four-state digital register, wire, and clock state synchronized to analog transient breakpoints

## capabilities

- sample continuous analog node voltages across Schmitt-trigger `.a2d` hysteresis thresholds into four-state digital inputs
- drive analog MNA nodes from digital outputs through finite-slew, finite-impedance `.d2a` Norton equivalents
- step behavioral Verilog or `owaveform`-synthesized `LUT4` gate netlists in closed loop around switching analog stages inside the browser [partial: `.digital` runs in the browser engine only, not in the python command-line solver, cannot combine with `.optimize` or `.mc`, and zero-delay `map=lut4` gate stepping takes tens of seconds on multi-millisecond runs]
- bridge live multi-file `owaveform` picosecond-timed `ECP5` gate netlists (with inertial glitch propagation and setup/hold `X`-injection) and `ologic` bit-parallel WebGPU digital RTL sweeps directly to analog `.sel` nodes across both CLI and browser engines, with bidirectional cross-probing and unified VCD/oscilloscope export [not-implemented: today's `.digital` directive embeds a single-file zero-delay `owaveform` bundle in the browser solver only without picosecond inertial gate timing, Python CLI parity, or `ologic` GPU sweep coupling]

## interfaces

exposes:
- `.digital`, `.a2d`, and `.d2a` deck directives producing joint analog waveforms and digital logic lanes

depends on:
- [mna-solver](mna-solver.md) for analog transient integration and breakpoint scheduling
- bundled `owaveform` four-state Verilog simulator and `LUT4` synthesizer

## invariants

- digital register states at every clock edge match independent behavioral reference and Icarus Verilog (`iverilog`) simulation bit-for-bit [partial: checked on the `3 ms` reference buck run, more than `76,000` edges; `map=lut4` over its first `0.3 ms`]
- closed-loop regulated analog output agrees with independent discrete-time difference equations within `25 mV` peak (`7 mV` rms) on the reference digital buck converter, and averages within `20 mV` of `3.3 V` before and after its load step
- the buck's power stage agrees with `ngspice` driven by the same gate signal within `5 mV` at a `0.1 us` output step
