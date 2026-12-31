# constraints

system-wide rules governing single-source symbolic device physics, runtime stack, dual-oracle verification against ngspice and analytical theory, notation, and layout across ospice.

## single source of device physics

> write nonlinear semiconductor current and charge equations once in `sel/devices.sel`; never hand-author partial derivatives (`gm`, `gds`, junction conductances, parameter sensitivities, or transcapacitances) in python, javascript, or wgsl.

- commit generated device and ensemble artifacts (`viewer/devices.sel.mjs`, `viewer/devices.wgsl.mjs`, `viewer/live/*.wgsl`, `viewer/buck.cir`) so contributors and ci run without installing `sel2metal` or `sel2rtl`
- regenerate committed `.mjs`, `.wgsl`, and `.cir` artifacts whenever `sel/*.sel` changes

## stack

- reference solver and test suite: python 3 (`>= 3.10`), numpy, scipy, and pytest, using `ngspice` and `iverilog` strictly inside `tests/` as independent differential verification oracles
- browser workbench: vanilla es modules, single static `viewer/index.html`, web workers, canvas 2d / svg, and webgpu wgsl
- mixed-signal digital kernel: bundled `owaveform` four-state verilog and `LUT4` synthesizer module (`viewer/owaveform.mjs`)
- zero backend server: run `viewer/` entirely client-side from static files

## verification & safety

- hold every shared analysis feature (`.op`, `.dc`, `.ac`, `.tran`, `.noise`, and `.sens`) in both the python reference solver and the browser solver side-by-side against `ngspice` and independent non-`.sel` analytical oracles (`src/reference.py`) in automated tests, at the limits in [differential-verification](behaviors/differential-verification.md)
- hold what `ngspice` lacks (`LEVEL=44`, `.optimize`, `.mc`, `.digital`) to analytical theory or to a second independent implementation
- sanitize any external spice deck before passing it to `ngspice` in batch mode: strip `.control` blocks, `*#` shell escapes, and `*ng_script` headers, and reject out-of-repository `.include` or file-reading cards
- refuse unsupported spice elements, analysis directives, model levels, waveforms, and options explicitly by name rather than ignoring unknown tokens [partial: element letters, `LEVEL`s, instance settings, unknown `NAME(...)` source waveforms, `.lib`, `.include`, `.if`, `.func`, and most model parameters that `ngspice` acts on are refused; both engines silently drop any other unknown dot-card (`.pz`, `.tf`, `.step`, a misspelling), unknown options (`gmin=`, `reltol=`), and model parameters outside the refusal list]
- never answer a question the deck did not ask [partial: `.dc` over a resistor or `temp` returns a flat curve, and `POLY(...)` on `E` or `G` is read as a node name; both have to work or be refused]

## notation, layout & style

- refer to the umbrella studio and engine ecosystem as **[Thoughtscape](https://github.com/tjamescouch/thoughtscape)**
- display an equivalent rendered `TeX` (` ```math ... ``` `) equation block immediately above every Selection Calculus (` ```sel ... ``` `) code block across `README.md`, `owl/`, `docs/`, and `examples/`
- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tests/`, `owl/`)
- maintain a monochrome bench-instrument visual aesthetic with accessible aria dom semantics on every interactive circuit element
- license all original source and documentation under mit (`LICENSE`)
