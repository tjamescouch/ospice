# differential-verification

continuous oracle verification holding both the python reference solver and the browser javascript solver against closed-form physics, `ngspice`, and `iverilog`.

## flow

1. analytical checks verify closed-form reference circuits, Millar variational co-content stationary points, `LEVEL=44` charge-pump conservation, and flicker-noise spectral density formulas.
2. seeded fuzz generator synthesizes `250` multi-family SPICE decks spanning passive ladders, diode/Zener clippers, MOSFET stages, Gummel-Poon BJTs, JFETs, and coupled transformers across `.op`, `.dc`, `.ac`, `.tran`, and `.noise`, plus every built-in workbench preset.
3. `ngspice`, the python reference solver, and the browser solver evaluate every deck independently and compare every node voltage and source current against relative (`1e-6`, `1e-9` V/A floor on `.op`/`.dc`/`.ac`; `1e-6` floor-free on `.noise`) and transient peak (`5e-3`) tolerances.
4. external corpus runner sanitizes `64` pinned decks from `19` MIT-licensed GitHub repositories plus `26` stress reference circuits, stripping `.control` blocks, `*#` shell escapes, and `*ng_script` headers and refusing file-reading or out-of-repository `.include` cards.
5. corpus runner compares every deck against `tests/corpus/baseline.json` and fails if any deck regresses or changes status (`ok`, `wrong`, `refused`, `unsolved`, `crash`, `timeout`) without an explicit baseline update [partial: `38` of `64` external MIT project decks and `25` of `26` internal stress decks pass `ok` in both engines against `ngspice`; remaining unsupported cards and mismatches are tracked explicitly in `tests/corpus/baseline.json`].
6. headless Chrome suites verify round-trip schematic editing, ARIA DOM probing, software-Vulkan WebGPU `.mc` yield runs, and closed-loop `.digital` buck co-simulation against `iverilog` and `ngspice`.

## failure modes

- `ngspice` transient step artifact on stiff external decks: oracle re-runs `ngspice` with a 4x tighter maximum timestep and scores transient agreement only when `ngspice`'s own solution shifts by less than half the tolerance.
- untrusted external SPICE deck contains shell escapes or host file reads: sanitizer strips `.control` and `*#` directives and refuses external file cards before `ngspice` executes.
