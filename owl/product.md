# ospice

browser-native analog spice circuit simulator and monochrome crt oscilloscope in the [Thoughtscape](https://github.com/tjamescouch/thoughtscape) instrument suite whose semiconductor device equations and jacobians are derived symbolically from selection calculus.

## components

- [device-models](components/device-models.md) - symbolic semiconductor constitutive equations, charges, and jacobians
- [mna-solver](components/mna-solver.md) - modified nodal analysis engine for operating point, dc, ac, transient, and adjoint noise or sensitivity
- [circuit-optimizer](components/circuit-optimizer.md) - automatic component sizing and parallel monte carlo yield analysis
- [mixed-signal-bridge](components/mixed-signal-bridge.md) - closed-loop analog and four-state digital co-simulation
- [schematic-workbench](components/schematic-workbench.md) - bidirectional ieee schematic editor, semantic dom tree, and crt oscilloscope

## behaviors

- [netlist-to-trace](behaviors/netlist-to-trace.md) - editing a schematic or netlist, solving analyses, and probing live waveforms
- [differential-verification](behaviors/differential-verification.md) - holding reference and browser solvers against closed-form theory, ngspice, and iverilog

## constraints

see [constraints.md](constraints.md)
