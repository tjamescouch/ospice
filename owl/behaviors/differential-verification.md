# differential-verification

continuous oracle verification holding both the python reference solver and the browser javascript solver against closed-form physics, `ngspice`, and `iverilog`.

## flow

1. test runner checks closed-form analytical circuits (`src/reference.py`), millar variational co-content stationary points, charge-pump conservation, and flicker-noise formulas.
2. seeded generator (`tests/fuzz_decks.py`) synthesizes 250 multi-family spice decks spanning passive ladders, diode/zener clippers, mosfet stages, gummel-poon bjts, jfets, and coupled transformers across `.op`, `.dc`, `.ac`, `.tran`, and `.noise`.
3. `ngspice`, `src/ospice.py`, and `viewer/spice.mjs` solve every deck independently and compare every node voltage and source current against strict relative and peak tolerances.
4. external corpus runner (`tests/corpus/corpus.py`) sanitizes 64 pinned decks from 19 mit-licensed github repositories plus 25 stress reference circuits, stripping `.control` blocks and `*#` shell directives and refusing file-reading or out-of-repo `.include` cards.
5. corpus runner compares every external deck against `tests/corpus/baseline.json` and fails if any deck regresses or changes status (`ok`, `wrong`, `refused`, `unsolved`, `crash`, `timeout`) without an explicit baseline update [partial: 22 of 64 external project decks and 10 of 25 stress decks currently pass `ok` against `ngspice`; remaining failures are tracked honestly with their first difference].
6. headless chrome suites verify round-trip schematic editing, aria dom probing, software-vulkan webgpu `.mc`, and closed-loop `.digital` buck co-simulation against `iverilog` and `ngspice`.

## failure modes

- `ngspice` transient step artifact on stiff external decks: oracle judge runs `ngspice` again with a 4x tighter maximum timestep and scores transient agreement only when `ngspice`'s own answer moves by less than half the tolerance.
- untrusted external spice deck contains shell commands or host file reads: sanitizer strips `.control`/`*#` directives and refuses external file cards before `ngspice` executes.
