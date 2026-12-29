"""Every preset of the page runs in both engines and agrees with ngspice."""
from __future__ import annotations

import pathlib
import re
import sys

import pytest

import ospice

sys.path.insert(0, str(pathlib.Path(__file__).parent / "corpus"))
import corpus

PRESETS = dict(re.findall(r"^  (\w+): `(.*?)`,?$", (ospice.HERE / "viewer" / "index.html").read_text(), flags=re.M | re.S))


@pytest.mark.parametrize("name", PRESETS)
def test_preset_agrees_with_ngspice(name):
    # ngspice has no .optimize or .mc; test_optimize.py and test_mc.py hold those. Here the deck runs as drawn.
    deck = re.sub(r"^\.(optimize|mc)\b.*\n(\+.*\n)*", "", PRESETS[name], flags=re.M | re.I)
    got = corpus.judge(deck + "\n")
    assert {k: r["status"] for k, r in got.items()} == {"python": "ok", "browser": "ok"}, {k: r["detail"] for k, r in got.items()}
    assert all(r["vectors"] for r in got.values())      # something was compared


def test_the_colpitts_preset_oscillates():
    v = ospice.simulate(PRESETS["colpitts"])["tran"]["traces"]["v(tank)"]
    late = v[len(v) // 2:]
    assert late.max() - late.min() > 2.0


def test_every_preset_of_the_menu_is_here():
    menu = set(re.findall(r'<option value="(\w+)"', (ospice.HERE / "viewer" / "index.html").read_text()))
    assert menu - {"buck"} == set(PRESETS)      # the buck's deck is generated: test_digital.py
