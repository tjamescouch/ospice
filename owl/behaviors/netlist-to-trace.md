# netlist-to-trace

interactive loop from editing a circuit in text or schematic form to inspecting calibrated oscilloscope traces.

## flow

1. user loads a preset, opens a `#deck=` link, edits netlist text, or manipulates a component on the schematic canvas in [schematic-workbench](../components/schematic-workbench.md).
2. schematic editor mutates only the modified tokens in the canonical netlist string and updates the semantic SVG and accessible DOM circuit tree.
3. background worker parses the deck and dispatches the requested analyses (`.op`, `.dc`, `.ac`, `.tran`, `.noise`, `.sens`, `.optimize`, `.mc`, or `.digital`) across [mna-solver](../components/mna-solver.md), [circuit-optimizer](../components/circuit-optimizer.md), and [mixed-signal-bridge](../components/mixed-signal-bridge.md).
4. worker returns operating-point telemetry and waveform vectors without blocking the main UI thread.
5. CRT oscilloscope applies calibrated `1-2-5` volts/div and time/div scaling, edge triggering, and phosphor trace rendering.
6. hovering or tabbing across any schematic wire, pin, rail, or part previews DC and small-signal telemetry and brightens that signal's trace on the scope; clicking locks the probe selection.

## failure modes

- syntax error or unsupported SPICE card: parser halts before stamping and shows an error with the line number, the offending card, and why, while keeping the last valid schematic intact [partial: the message quotes the card but gives no line number, and unknown dot-cards are dropped, see [constraints](../constraints.md)].
- Newton-Raphson non-convergence: `.op` tries, in order, damped Newton, source stepping from `10 %` to `100 %`, and a conductance from every node to ground lowered from `1 S` to zero; if all three fail, the solver names the non-convergent node rather than plotting `NaN` [partial: it reports a singular matrix or the largest current residual, not the node].
- WebGPU unavailable in browser: `.mc` falls back to at most `256` CPU double-precision trials and reports missing WebGPU support while keeping all CPU analyses active.
