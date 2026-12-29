"""Compiles sel/buck.sel with sel2rtl and puts the Verilog into viewer/buck.cir.   python buck.py"""
from __future__ import annotations

import pathlib
import re
import tempfile

import numpy as np
from sel2rtl import slice as rtl

HERE = pathlib.Path(__file__).resolve().parent.parent
SIDECAR = {
    "name": "buck",
    "function": "buck",
    "streams": ["v"],
    "format": {"width": 16, "fraction": 13},
    "float_check": {"call": "buck(v)", "register": "d", "max_error": 0.01},
}


def design():
    return rtl.read_design((HERE / "sel" / "buck.sel").read_text(), SIDECAR)


def verilog() -> str:
    """sel2rtl refuses if the fixed-point registers stray from SEL's own answer on this stream."""
    v = 3.3 * (1 - np.exp(-np.arange(1024) / 300))
    with tempfile.TemporaryDirectory() as tmp:
        rtl.build(HERE / "sel" / "buck.sel", SIDECAR, pathlib.Path(tmp), {"v": v})
        return (pathlib.Path(tmp) / "buck.v").read_text()


def deck(text: str, design: str) -> str:
    """The deck with its Verilog block replaced."""
    return re.sub(r"(?ms)^\.verilog\n.*?^\.endverilog$", lambda _: f".verilog\n{design}.endverilog", text)


if __name__ == "__main__":
    path = HERE / "viewer" / "buck.cir"
    path.write_text(deck(path.read_text(), verilog()))
