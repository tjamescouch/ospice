# constraints

## single source of device physics

> write nonlinear semiconductor current and charge equations once in `sel/devices.sel`; never hand-author partial derivatives (`gm`, `gds`, junction conductances, or transcapacitances) in python, javascript, or wgsl.

- commit generated artifacts (`viewer/devices.sel.mjs`, `viewer/devices.wgsl.mjs`, `viewer/live/*.wgsl`, `viewer/buck.cir`) so contributors and ci can run and test without installing `sel2metal` or `sel2rtl`.
- regenerate committed `.mjs`, `.wgsl`, and `.cir` artifacts through `src/live.py` and `src/buck.py` whenever `sel/*.sel` changes.

## stack

- reference solver and test harness: python 3, numpy, scipy, pytest.
- browser workbench: vanilla es modules (`viewer/*.mjs`), single static `viewer/index.html`, web workers, canvas 2d / svg, and webgpu wgsl.
- mixed-signal digital kernel: bundled `owaveform` es module (`viewer/owaveform.mjs`).
- zero backend server: `viewer/` must run entirely client-side from any static file host or github pages.

## verification & safety

- hold every shared analysis feature in `src/ospice.py` and `viewer/spice.mjs` against `ngspice` in automated tests.
- sanitize any external spice deck before passing it to `ngspice` in batch mode; strip `.control` blocks and `*#` shell escapes and reject out-of-tree `.include` or file-reading cards.
- refuse unsupported spice elements, analysis directives, or model levels explicitly by name rather than silently ignoring tokens.

## layout & style

- keep repository root minimal (`LICENSE`, `README.md`, `pyproject.toml`, `requirements.txt`, `sel/`, `src/`, `viewer/`, `docs/`, `examples/`, `tests/`, `owl/`).
- maintain a monochrome, print-like bench-instrument visual aesthetic with accessible aria dom semantics on every interactive circuit element.
- license all original source and documentation under mit (`LICENSE`).
