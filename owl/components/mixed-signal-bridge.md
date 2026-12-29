# mixed-signal-bridge

closed-loop co-simulation coupling continuous analog modified nodal analysis with event-driven four-state Verilog and `LUT4` digital RTL gates.

## state

- analog-to-digital (`.a2d`) Schmitt-trigger threshold and hysteresis port states (`vlo`, `vhi`)
- digital-to-analog (`.d2a`) Norton driver states (`vdd`, `vss`, `rout`, finite slew transitions)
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

- digital register states at every clock edge match independent behavioral reference and Icarus Verilog (`iverilog`) simulation bit-for-bit
- closed-loop regulated analog output agrees with independent discrete-time difference equations within `25 mV` peak (`7 mV` rms) on the reference digital buck converter
