# schematic-workbench

zero-backend browser instrument combining a bidirectional ieee schematic editor, accessible dom circuit tree, and calibrated `10 x 8` phosphor crt oscilloscope.

## state

- canonical spice netlist text (sole source of truth for both text editor and schematic view)
- active probe selection, hover preview target, cursor positions, trigger threshold/slope, and calibrated `1-2-5` volts/div and time/div settings
- undo history stack for direct schematic edits

## capabilities

- auto-place netlists onto a 10-unit snap grid and route orthogonal wires automatically [partial: wire bends are routed automatically between joined pins and cannot be dragged manually]
- edit components bidirectionally by dragging parts, rotating (`R`), mirroring (`F`), wiring pins, grounding (`G`), deleting, or double-clicking values while modifying only affected netlist tokens and preserving comments
- expose every schematic part, wire net, node probe, pin, and power rail as a keyboard-focusable dom element with full aria roles, labels, pressed states, and polite live announcements
- preview operating-point telemetry (`DC`, `dV`, `I`, `P`, `gm`, `Vpp`) and highlight live phosphor traces on pointer hover or keyboard `Tab` focus without toolbar mode switches
- solo-probe or multi-probe (`Shift+Click`) nodes and differential component voltages directly on the `10 x 8` crt graticule
- render bode magnitude/phase plots, fft harmonic spectra, x-y lissajous phase portraits, `.optimize` convergence, `.mc` yield clouds, and `.digital` logic lanes
- encode and restore full circuit decks via shareable `#deck=` url fragments

## interfaces

exposes:
- static browser application served from `viewer/index.html` with background web-worker execution

depends on:
- [mna-solver](mna-solver.md), [circuit-optimizer](circuit-optimizer.md), and [mixed-signal-bridge](mixed-signal-bridge.md)

## invariants

- round-tripping any preset or generated fuzz netlist through schematic rendering and extraction preserves circuit topology and element values
- editing a part on the schematic never strips hand-authored spice comments or unrelated lines from the netlist text
