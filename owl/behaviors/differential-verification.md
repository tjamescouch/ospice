# differential-verification

continuous dual-oracle verification holding both the python reference solver and the browser javascript solver side-by-side against closed-form physics, `ngspice`, and `iverilog`.

## flow

1. dual-oracle benchmarks run both `ospice` engines alongside `ngspice` and independent non-`.sel` closed-form or Radau state-space solvers (`src/reference.py`) across Shockley diode Lambert-W operating points, Millar co-content stationary points (`< 1e-10 V`), Ebers-Moll BJTs, 5-region CMOS inverter DC transfer curves and Miller `.ac` Bode responses, symbolic `.sens` derivatives across all devices, `LEVEL=44` charge-pump conservation, flicker-noise formulas, RC and 3-regime RLC step transients, `EXP` and `SFFM` waveforms, stiff Shockley diode rectifiers under Trapezoidal and Gear-2, and 3-stage/5-stage CMOS ring oscillators.
2. seeded fuzz generator writes `250` decks, `35` or `36` from each of `7` families (passive ladders, diode/Zener clippers, MOSFET stages, CMOS stages, Gummel-Poon BJTs, JFETs, coupled transformers), each with `.op` and one of `.dc` (`63`), `.ac` (`63`), `.tran` (`62`), or `.noise` (`62`).
3. `ngspice`, the python reference solver, and the browser solver evaluate every fuzz deck and every built-in preset independently, and both engines must be within these limits at every point of every node voltage and source current:

   > `.op`, `.dc`, `.ac`: `1e-6` relative plus `1e-9` V or A. `.noise`: `1e-6` relative, no floor. `.tran`: `5e-3` of the trace's largest magnitude plus `1e-9`.

4. external corpus runner sanitizes `64` decks from `19` MIT-licensed GitHub repositories, each pinned to a full commit hash, and adds `26` stress circuits of its own; it applies the same limits.
5. corpus runner gives `ngspice` and each engine `120 s` per deck, compares every status (`ok`, `wrong`, `refused`, `unsolved`, `crash`, `timeout`) with `tests/corpus/baseline.json`, and fails on any difference, improvements included; a baseline entry may allow two ways to fail, never pass or fail.
6. every deck recorded `ok` answers inside the `120 s` even on a busy machine [partial: `python-ngspice/vdubmult` in python takes `39 s` alone but `110 s` on the slowest ci run, and times out on an overloaded machine].
7. every corpus deck is `ok` in both engines [partial: `63` of `90` are, `38` of `64` external and `25` of `26` own; of the other `27`, `24` are refused by the browser for syntax or models that [mna-solver](../components/mna-solver.md) lacks, and python crashes on `2` of those; `circuit-lab/cmos-inverter` is `wrong`, `2.5 V` against `2.50009 V` at its switching point; `learning-ngspice/02-filtro-passa-banda-notch-v2` is `unsolved`, a singular matrix; `own/opamp-latch` is `wrong`, see failure modes].
8. headless Chrome suites verify round-trip schematic editing, ARIA DOM probing, software-Vulkan WebGPU `.mc` yield runs, and closed-loop `.digital` buck co-simulation against `iverilog` and `ngspice`.

## failure modes

- `ngspice` is not settled on a transient: the oracle runs it at `8` and at `32` steps per output step and judges the deck only when its own answer moves by at most half the limit; otherwise the run fails with an error, not a status.
- untrusted external SPICE deck contains shell escapes or host file reads: the sanitizer strips `.control` blocks and `*#` lines, keeps only the analyses a block asks for, and refuses a first line that is a command, unknown cards, parts that read files, and includes outside the repository, before `ngspice` executes.
- a circuit has more than one operating point, as `own/opamp-latch` does with its positive feedback: an engine may settle on another than `ngspice` and still be `ok`, if that point is one the deck lists as known, satisfies the circuit equations within the Newton tolerance of [mna-solver](../components/mna-solver.md), and is stable; the report calls it "another valid point", never a match with `ngspice`, and a point the deck does not list is `wrong` [not-implemented: decks list no known points, stability is not checked, and `own/opamp-latch` is recorded as `wrong` in both engines].
