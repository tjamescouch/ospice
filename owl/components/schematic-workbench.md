# schematic-workbench

zero-backend browser instrument combining a bidirectional IEEE schematic editor, accessible DOM circuit tree, and calibrated `10 x 8` phosphor CRT oscilloscope.

## state

- canonical SPICE netlist text as sole source of truth for both text editor and schematic view
- active probe selection, hover preview target, cursor positions, trigger threshold and slope, and calibrated `1-2-5` volts/div and time/div settings
- undo history stack for direct schematic edits

## capabilities

- auto-place netlists onto a 10-unit snap grid and route orthogonal wires automatically [partial: wire bends route automatically between joined pins and cannot be dragged manually]
- edit components bidirectionally by dragging parts, rotating (`R`), mirroring (`F`), wiring pins, grounding (`G`), deleting, or double-clicking values while modifying only affected netlist tokens and preserving comments
- expose every schematic part, wire net, node probe, pin, and power rail as a keyboard-focusable element with complete ARIA roles, labels, pressed states, and polite live announcements
- preview operating-point telemetry (`DC`, `dV`, `I`, `P`, `gm`, `Vpp`) and highlight live phosphor traces on pointer hover or keyboard `Tab` focus without toolbar mode switches
- solo-probe or multi-probe (`Shift+Click`) nodes and differential component voltages directly on the `10 x 8` CRT graticule
- render Bode magnitude and phase plots, FFT harmonic spectra, X-Y Lissajous phase portraits, `.optimize` convergence curves, `.mc` yield clouds and histograms, and `.digital` logic lanes
- encode and restore full circuit decks via shareable `#deck=` URL fragments, and show every name, value and message that comes from a deck as text, never as markup
- where the last analysis is `.noise` or `.sens`, which has no curve over time or a sweep, say in the other views that its result is under NOISE & SENS

## interfaces

exposes:
- static browser application at `viewer/index.html` with background web-worker execution

depends on:
- [mna-solver](mna-solver.md), [circuit-optimizer](circuit-optimizer.md), and [mixed-signal-bridge](mixed-signal-bridge.md)

## invariants

- round-tripping any preset or any of the `250` generated fuzz netlists through schematic rendering and extraction preserves circuit topology and element values, with no overlapping parts and no wire through a part
- at most `5 %` of those drawings need a net named at its pins because no wire can reach
- editing a part on the schematic never strips hand-authored SPICE comments or unrelated lines from the netlist text
