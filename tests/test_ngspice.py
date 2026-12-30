"""Hold both ospice engines (ospice.py and viewer/spice.mjs) to ngspice on 250 seeded decks.

Limits, from PLAN.md stage 1:
  .op .dc .ac   1e-6 relative at every point, with a 1e-9 V (or A) floor
  .noise        1e-6 relative at every frequency, with NO floor: densities are themselves
                around 1e-9 V/sqrt(Hz), so a 1e-9 floor would pass anything
  .tran         5e-3 of the trace's largest magnitude, at every output time
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.join(_ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import fuzz_decks
import ngspice_oracle
import ospice

REL, FLOOR, TRAN_REL = 1e-6, 1e-9, 5e-3


def python_engine(text: str) -> dict:
    r = ospice.simulate(text)
    out = {"op": (None, {k: np.array([v]) for k, v in r["op"]["values"].items()})}
    if "dc" in r:
        out["dc"] = (r["dc"]["sweep"], r["dc"]["traces"])
    if "ac" in r:
        out["ac"] = (r["ac"]["freq"], r["ac"]["traces"])
    if "tran" in r:
        out["tran"] = (r["tran"]["time"], r["tran"]["traces"])
    if "noise" in r:
        out["noise"] = (r["noise"]["freq"], {k: r["noise"][k] for k in ("onoise", "inoise")})
    return out


def browser_engine(text: str) -> dict:
    p = subprocess.run(["node", "tests/run_deck.mjs"], input=text, text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    out = {}
    for kind, r in json.loads(p.stdout).items():
        if kind == "op":
            out[kind] = (None, {k: np.array(v) for k, v in r.items()})
        elif kind == "ac":
            out[kind] = (np.array(r["x"]), {k: np.array(r["re"][k]) + 1j * np.array(r["im"][k]) for k in r["re"]})
        else:
            out[kind] = (np.array(r["x"]), {k: np.array(v) for k, v in r["v"].items()})
    return out


def worst(ours: dict, ng: dict) -> list[tuple[float, str]]:
    """Every compared vector as (error / limit, description), largest first."""
    found = []
    for kind, ref in ng.items():
        x, traces = ours[kind]
        if kind in ("ac", "noise"):
            f = ref["frequency"].real
            assert len(f) == len(x) and np.allclose(f, x, rtol=1e-9, atol=0), f"{kind}: frequency grids differ ({len(x)} points, ngspice {len(f)})"
        for name, v in traces.items():
            r = ref.get(f"{name}_spectrum" if kind == "noise" else name)
            assert r is not None, f"ngspice has no {name} in .{kind}"
            if kind == "tran":
                r = np.interp(x, ref["time"], r)
                err, lim = np.abs(v - r), TRAN_REL * np.max(np.abs(r)) + FLOOR
            else:
                assert len(v) == len(r), f"{kind} {name}: {len(v)} points, ngspice {len(r)}"
                err, lim = np.abs(v - r), REL * np.abs(r) + (0.0 if kind == "noise" else FLOOR)
            ratio = err / lim
            j = int(np.argmax(ratio))
            found.append((float(ratio[j]), f".{kind} {name}[{j}] ospice={v[j]:.9g} ngspice={r[j]:.9g} err={err[j]:.2e}"))
    return sorted(found, reverse=True)


@pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])
@pytest.mark.parametrize("i", range(fuzz_decks.COUNT))
def test_fuzz_deck_agrees_with_ngspice(i, engine):
    case = fuzz_decks.deck(i)
    ng = ngspice_oracle.run(case.text, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)
    got = worst(engine(case.text), ng)
    bad = [d for r, d in got if not r <= 1.0]
    assert not bad, f"deck {i} ({case.family}, .{case.analysis}):\n  " + "\n  ".join(bad[:6]) + "\n\n" + case.text


@pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])
@pytest.mark.parametrize("part", [
    "Q1 out b 0 N\n.model N NPN(IS=1e-15 BF=200 VAF=100 KF=1e-16)",
    "Q1 0 v out P\n.model P PNP(IS=1e-15 BF=80 VAF=60)",
    "Q1 out b 0 N\n.model N NPN(IS=1e-15 BF=200 RB=100 RC=10 RE=1)",
    "D1 0 out D\n.model D D(IS=1e-15 KF=1e-16)",
    "J1 out b 0 J\n.model J NJF(VTO=-0.1 BETA=1m KF=1e-16)",
    "M1 out b 0 0 M W=10u L=1u\n.model M NMOS(VTO=1 KP=100u KF=1e-26)",
], ids=["npn", "pnp", "npn-resistances", "diode", "jfet", "mos"])
def test_the_noise_of_a_part_that_is_off(part, engine):
    """All that it conducts is GMIN's current, which ngspice counts too. A much larger load would
    show that its .ac leaves out the GMIN between collector and substrate that its .op has."""
    deck = f"* off\nVB b1 0 -0.5 AC 1\nVCC v 0 12\nRC v out 100k\nRB b1 b 1meg\n{part}\n.op\n.noise v(out) VB dec 5 1 100\n.end\n"
    got = [g for g in worst(engine(deck), ngspice_oracle.run(deck, vt=ospice.VT_NOM, gmin=ospice.GMIN_DEFAULT)) if "onoise" in g[1] or ".op" in g[1]]
    assert got[0][0] <= 1.0, got[:3]
