# mixed-signal-bridge

closed-loop co-simulation coupling continuous analog modified nodal analysis with event-driven four-state verilog and lut4 digital logic.

## state

- analog-to-digital (`.a2d`) threshold and hysteresis port states (`vlo`, `vhi`)
- digital-to-analog (`.d2a`) driver states (`vdd`, `vss`, `rout`, finite slew transitions)
- four-state digital register, wire, and clock state synchronized to analog transient breakpoints

## capabilities

- sample continuous analog node voltages across schmitt-trigger `.a2d` thresholds into digital inputs
- drive analog mna nodes from digital outputs through finite-slew, finite-impedance `.d2a` Norton equivalents
- step behavioral verilog or synthesized `LUT4` gate netlists in closed loop around switching power stages inside the browser [partial: `.digital` runs in the browser solver only, not in `src/ospice.py`; gate-level `map=lut4` simulation matches behavioral registers bit-for-bit but takes tens of seconds on multi-millisecond runs]

## interfaces

exposes:
- `.digital`, `.a2d`, and `.d2a` deck directives producing joint analog waveforms and digital logic traces

depends on:
- [mna-solver](mna-solver.md) for analog transient integration and breakpoint scheduling
- embedded four-state verilog simulator and lut4 synthesizer bundle

## invariants

- digital register states at every clock edge match independent behavioral reference and icarus verilog simulation bit-for-bit
- closed-loop regulated analog output agrees with independent discrete-time difference equations within `25 mV` peak (`7 mV` rms) on the reference digital buck converter
