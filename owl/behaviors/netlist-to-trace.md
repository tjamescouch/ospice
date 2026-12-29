# netlist-to-trace

interactive loop from editing a circuit in text or schematic form to inspecting calibrated oscilloscope traces.

## flow

1. user loads a preset, opens a `#deck=` link, edits netlist text, or manipulates a component on the schematic canvas.
2. schematic editor updates only the modified tokens in the canonical netlist string and re-renders the semantic svg and aria dom circuit tree.
3. background worker parses the deck and dispatches the requested analyses (`.op`, `.dc`, `.ac`, `.tran`, `.noise`, `.sens`, `.optimize`, `.mc`, or `.digital`).
4. solver returns operating-point telemetry and waveform vectors to the workbench without blocking the main ui thread.
5. crt oscilloscope applies calibrated `1-2-5` volts/div and time/div scaling, edge triggering, and phosphor trace rendering.
6. hovering or tabbing across any schematic wire, pin, rail, or part displays floating dc/small-signal telemetry and brightens that signal's trace on the scope; clicking locks the probe selection.

## failure modes

- syntax error or unsupported spice card: parser halts before stamping and surfaces the line number and named refusal in the status bar while keeping the last valid schematic intact.
- newton-raphson non-convergence: `.op` escalates through damped newton, `gmin` stepping, and source stepping; if all three fail, solver reports the non-convergent node rather than plotting silent NaNs.
- webgpu unavailable in browser: `.mc` disables gpu shader dispatch cleanly and reports missing webgpu support while keeping all cpu double-precision analyses active.
