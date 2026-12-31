"""Regressions for parser crashes, silent wrong answers, and refused decks."""
from __future__ import annotations

import json
import subprocess

import pytest

import ospice
from test_ngspice import browser_engine, python_engine

both = pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])


def refused(engine, deck: str, says: str) -> None:
    with pytest.raises(Exception, match=says):
        ospice.simulate(deck) if engine is python_engine else browser_engine(deck)


@both
def test_a_title_that_starts_like_an_element_is_still_the_title(engine):
    deck = "RC lowpass\nV1 in 0 1\nR1 in out 1k\nC1 out 0 1n\n.op\n.end\n"
    values = engine(deck)["op"][1]
    assert values["v(out)"][0] == pytest.approx(1.0)


@both
def test_a_negative_resistor_keeps_its_sign(engine):
    deck = "* neg\nV1 1 0 1\nR1 1 0 -1k\n.op\n.end\n"
    values = engine(deck)["op"][1]
    assert values["i(v1)"][0] == pytest.approx(1e-3)


@both
def test_a_zero_ohm_resistor_is_a_milliohm_short(engine):
    deck = "* zero\nV1 1 0 1\nR1 1 0 0\n.op\n.end\n"
    values = engine(deck)["op"][1]
    assert values["i(v1)"][0] == pytest.approx(-1e3)


@pytest.mark.parametrize("engine", [python_engine, browser_engine], ids=["python", "browser"])
@pytest.mark.parametrize("deck,says", [
    ("* exp\nV1 in 0 EXP(0 1 1n 1n 5n 1n)\nR1 in 0 1k\n.op\n.end\n", "EXP"),
    ("* sffm\nV1 in 0 SFFM(0 1 1k 0.5 10k)\nR1 in 0 1k\n.op\n.end\n", "SFFM"),
    ("* k\nL1 1 0 1m\nK1 L1 L2 0.9\nR1 1 0 1k\n.op\n.end\n", "(?i)l2"),
    ("* e\nV1 1 0 1\nE1 2 0 VALUE={V(1)}\nR1 2 0 1k\n.op\n.end\n", "VALUE"),
    ("* g\nV1 1 0 1\nG1 2 0 VALUE={V(1)}\nR1 2 0 1k\n.op\n.end\n", "VALUE"),
    ("* tran\nV1 1 0 1\nR1 1 0 1k\n.tran 0 1u\n.end\n", "positive"),
    ("* noise\nVin in 0 0 AC 1\nR1 in out 1k\nC1 out 0 1n\n.noise V(out) Vin dec 5 0 1e6\n.end\n", "positive"),
    ("* method\nV1 1 0 PULSE(0 1 0 1n 1n 1u 2u)\nR1 1 2 1k\nC1 2 0 1n\n.option method=foo\n.tran 10n 1u\n.end\n", "method"),
])
def test_unsupported_or_impossible_decks_are_refused(engine, deck, says):
    refused(engine, deck, says)
