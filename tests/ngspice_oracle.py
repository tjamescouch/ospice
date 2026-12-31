"""Run a SPICE deck through ngspice in batch mode and read back its binary rawfile.

ngspice is the independent answer here: nothing in this module imports ospice's solver.
The deck is handed over unchanged except for one `.options` line (tolerances and
temperature) and, for `.tran`, a maximum internal step.

Temperature: ngspice carries the 2014 CODATA k and q, ospice the 2018 ones, which differ by
3.5e-7 in kT/q. A junction held at a fixed voltage magnifies that by V/Vt (about 30 times),
so ngspice's own constants are read back and its temperature is moved by the same 3.5e-7
(about 0.1 mK), giving both simulators the same kT/q. TNOM moves with it, so no model
parameter is rescaled.
"""
from __future__ import annotations

import functools
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

NGSPICE = shutil.which("ngspice")

PLOTS = {
    "Operating Point": "op",
    "DC transfer characteristic": "dc",
    "AC Analysis": "ac",
    "Transient Analysis": "tran",
    "Noise Spectral Density Curves": "noise",
    "Sensitivity Analysis": "sens",
}

_SUFFIX = (
    ("meg", 1e6), ("mil", 25.4e-6), ("t", 1e12), ("g", 1e9), ("x", 1e6), ("k", 1e3),
    ("m", 1e-3), ("u", 1e-6), ("n", 1e-9), ("p", 1e-12), ("f", 1e-15),
)


def _spice_float(tok: str) -> float:
    s = tok.strip().strip("{}")
    m = re.match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)$", s)
    if not m:
        return float(s)
    v, suf = float(m.group(1)), m.group(2).lower()
    for k, scale in _SUFFIX:
        if suf.startswith(k):
            return v * scale
    return v


class NgspiceError(RuntimeError):
    pass


def parse_raw(blob: bytes) -> list[dict]:
    """Every plot in a binary rawfile, as {name, vars, data[var] -> array}."""
    plots, at = [], 0
    while True:
        start = blob.find(b"Title:", at)
        if start < 0:
            return plots
        mark = blob.index(b"Binary:\n", start)
        head = blob[start:mark].decode("latin-1")
        field = lambda k: re.search(rf"^{re.escape(k)}:\s*(.*?)\s*$", head, flags=re.M).group(1)
        nvar, npts = int(field("No. Variables")), int(field("No. Points"))
        dtype = np.complex128 if "complex" in field("Flags") else np.float64
        names = [ln.split()[1].lower() for ln in head.split("Variables:\n", 1)[1].splitlines()[:nvar]]
        body = mark + len(b"Binary:\n")
        at = body + nvar * npts * np.dtype(dtype).itemsize
        if at > len(blob):
            raise NgspiceError(f"rawfile is truncated inside {field('Plotname')!r}")
        table = np.frombuffer(blob[body:at], dtype=dtype).reshape(npts, nvar)
        plots.append(dict(name=field("Plotname"), vars=names, data={n: table[:, i] for i, n in enumerate(names)}))


def _batch(deck: str, raw: bool, timeout: float = 120) -> tuple[bytes, str]:
    if NGSPICE is None:
        raise NgspiceError("ngspice is not on PATH (brew install ngspice / apt-get install ngspice)")
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        (d / "deck.cir").write_text(deck)
        cmd = [NGSPICE, "-b", *(["-r", "rawfile.raw"] if raw else []), "deck.cir"]
        p = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=timeout)
        log = p.stdout + p.stderr
        out = d / "rawfile.raw"
        if raw and (p.returncode != 0 or not out.exists()):
            raise NgspiceError(f"ngspice exit {p.returncode}\n{log[-2000:]}")
        return (out.read_bytes() if raw else b""), log


@functools.lru_cache(maxsize=1)
def constants() -> tuple[float, float]:
    """(k, q) as this ngspice build defines them."""
    _, log = _batch("* constants\nV1 a 0 1\nR1 a 0 1\n.control\nset numdgt=17\nprint boltz echarge\n.endc\n.end\n", raw=False)
    got = dict(re.findall(r"^(boltz|echarge)\s*=\s*(\S+)", log, flags=re.M))
    return float(got["boltz"]), float(got["echarge"])


def matched_temp_c(vt: float) -> float:
    """The Celsius temperature at which this ngspice's kT/q equals `vt` volts."""
    k, q = constants()
    return vt * q / k - 273.15


def run(deck: str, vt: float, gmin: float = 1e-12, tran_refine: int = 32) -> dict[str, dict[str, np.ndarray]]:
    """Analyse `deck` with ngspice; returns {analysis: {vector: samples}}.

    .tran is integrated with a step no longer than tstep / tran_refine at tight tolerance, so
    that ngspice's own integration error is small beside the one being measured.
    """
    lines = deck.splitlines()
    temp = matched_temp_c(vt)
    # Newton can reach these in a static solve; at a pulse corner they would stall ngspice's step control.
    tran = re.search(r"^\.tran\b", deck, flags=re.M | re.I)
    tols = "reltol=1e-6 abstol=1e-10 vntol=1e-8" if tran else "reltol=1e-7 abstol=1e-15 vntol=1e-11"
    out = [lines[0], f".options {tols} trtol=1 itl1=500 itl2=500 itl4=200 "
                     f"gmin={gmin:g} temp={temp:.12g} tnom={temp:.12g}"]
    for ln in lines[1:]:
        if ln.lower().split()[:1] == [".tran"]:
            raw_toks = ln.split(";")[0].split()[1:]
            uic = " uic" if any(t.lower() == "uic" for t in raw_toks) else ""
            nums = [_spice_float(t) for t in raw_toks if t.lower() != "uic"]
            tstep, tstop = nums[0], nums[1]
            tstart = nums[2] if len(nums) > 2 else 0.0
            tmax = min(nums[3], tstep / tran_refine) if len(nums) > 3 and nums[3] > 0 else tstep / tran_refine
            ln = f".tran {tstep:.12g} {tstop:.12g} {tstart:.12g} {tmax:.9g}{uic}"
        out.append(ln)
    blob, log = _batch("\n".join(out) + "\n", raw=True)
    res = {PLOTS[p["name"]]: p["data"] for p in parse_raw(blob) if p["name"] in PLOTS}
    want = {m.lower() for m in re.findall(r"^\.(op|dc|ac|tran|noise|sens)\b", deck, flags=re.M | re.I)}
    if want - set(res):
        raise NgspiceError(f"ngspice returned no {sorted(want - set(res))} plot\n{log[-2000:]}")
    return res
