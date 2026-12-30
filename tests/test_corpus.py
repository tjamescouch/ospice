"""The corpus runner itself, without the network. tests/corpus/corpus.py runs the corpus."""
import json
import pathlib
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "corpus"))
import corpus

MIT = "MIT License\n\nPermission is hereby granted, free of\ncharge, to any person"
MANIFEST = json.loads((corpus.HERE / "manifest.json").read_text())
BASELINE = json.loads((corpus.HERE / "baseline.json").read_text())


def reader(**files):
    names = {k.replace("__", "/").replace("_", "."): v for k, v in files.items()}
    return lambda path: names[path]


def test_manifest_is_pinned_and_mit():
    keys = [k for k, _, _ in corpus.targets(MANIFEST)]
    assert len(keys) == len(set(keys)) and MANIFEST["version"] == 1
    for repo in MANIFEST["repos"]:
        assert repo["license"] == "MIT" and re.fullmatch(r"[0-9a-f]{40}", repo["commit"]), repo["id"]
    assert {t["deck"] for t in MANIFEST["own"]} == {p.name for p in (corpus.HERE / "circuits").glob("*.cir")}


def test_baseline_has_every_deck_in_both_engines():
    assert set(BASELINE) == {k for k, _, _ in corpus.targets(MANIFEST)}
    assert all(set(v) == set(corpus.ENGINES) for v in BASELINE.values())
    words = [s.split("|") for v in BASELINE.values() for s in v.values()]
    assert all(set(w) <= set(corpus.STATUSES) and (len(w) == 1 or "ok" not in w) for w in words)     # two ways to fail, never pass or fail


@pytest.mark.parametrize("evil", [
    ".control\nshell touch pwned\nrun\n.endc", " .CONTROL\nshell touch pwned\n.ENDC", "*# shell touch pwned", "  *#shell touch pwned"])
def test_no_command_reaches_ngspice(evil):
    deck = corpus.prepare(reader(a_cir=f"title\nR1 a 0 1\n{evil}\nV1 a 0 1\n.end\n"), "a.cir")
    assert "shell" not in deck and "control" not in deck.lower() and "V1 a 0 1" in deck and ".op" in deck


@pytest.mark.parametrize("first", ["*ng_script", "*# shell x", ".control", " .CONTROL", ".include x"])
def test_a_first_line_that_is_a_command_is_refused(first):
    with pytest.raises(corpus.CorpusError, match="command"):
        corpus.prepare(reader(a_cir=f"{first}\nR1 a 0 1\n"), "a.cir")


def test_analyses_are_lifted_and_output_cards_dropped():
    text = "title\nV1 a 0 1\nR1 a 0 1\n.print tran v(a)\n+ v(b)\n.control\ntran 1u 1m\ntran 1u 2m\nplot v(a)\n.endc\n.end\nR2 junk 0 1\n"
    assert corpus.prepare(reader(a_cir=text), "a.cir") == "title\nV1 a 0 1\nR1 a 0 1\n.tran 1u 1m\n.end\n"


def test_includes_and_library_sections():
    read = reader(d__a_cir="t\n.include 'm.inc'\n.lib ../x.lib fast\n.end\n", d__m_inc=".model D D\n", x_lib=".lib slow\nR9 a 0 9\n.endl\n.lib FAST\nR1 a 0 1\n.endl\n")
    read2 = lambda p: read(corpus.posixpath.normpath(p))
    assert [ln for ln in corpus.prepare(read2, "d/a.cir").split("\n") if ln][1:4] == [".model D D", "R1 a 0 1", ".op"]


@pytest.mark.parametrize("card", ["A1 a f\n.model f d_source\n+ (input_file=\"/etc/passwd\")", "V2 b 0 PWL\n+ FILE = x", ".hdl x.va", ".model f filesource (file=\"/etc/passwd\")", ".exec ls"])
def test_unknown_cards_and_file_readers_are_refused(card):
    with pytest.raises(corpus.CorpusError):
        corpus.prepare(reader(a_cir=f"t\nR1 a 0 1\n{card}\n"), "a.cir")


def repo(tmp_path, licence=MIT, **over):
    entry = {"repo": "o/r", "license": "MIT", "licenseFile": "LICENSE", "commit": "a" * 40, **over}
    d = tmp_path / f"o__r-{'a' * 12}"
    d.mkdir(exist_ok=True)
    (d / "LICENSE").write_text(licence)
    return entry


def test_only_mit_and_only_inside_the_repository(tmp_path):
    r = corpus.Repo(repo(tmp_path), tmp_path, offline=True)
    for path in ("../../secret", "/etc/passwd", "a/../../b"):
        with pytest.raises(corpus.CorpusError, match="outside"):
            r.read(path)
    with pytest.raises(corpus.CorpusError, match="not in the cache"):
        r.read("missing.cir")
    for bad in (dict(license="GPL-3.0"), dict(commit="main"), dict(licence="All rights reserved")):
        with pytest.raises(corpus.CorpusError):
            corpus.Repo(repo(tmp_path, **bad), tmp_path, offline=True)


def test_names_inside_subcircuits():
    assert corpus.our_name("v(x1.x2.n)") == "v(1_2_n)" and corpus.our_name("i(v1)") == "i(v1)"
    assert corpus.our_name("v(d1#internal)") is None and corpus.our_name("v(v-sweep)") is None


def test_gaps():
    ref = {"time": np.array([0.0, 1.0]), "v(a)": np.array([0.0, 1.0])}
    x = np.array([0.0, 0.5, 1.0])
    assert corpus.gaps("tran", x, {"v(a)": np.array([0, 0.504, 1])}, ref)[0][0] < 1 < corpus.gaps("tran", x, {"v(a)": np.array([0, 0.506, 1])}, ref)[0][0]
    for theirs, ours in (("i(v1)", "i(v1)"), ("i(a$poly$e1)", "i(e1)"), ("i(v.x1.x2.v3)", "i(v1_2_3)"), ("i(a$poly$e.x1.e2)", "i(e1_2)"), ("i(be7)", "i(be7)")):                      # a missing current
        assert corpus.gaps("op", None, {"v(a)": np.ones(1)}, {"v(a)": np.ones(1), theirs: np.ones(1)})[0] == (np.inf, f".op: no {ours}")
    for theirs in ("i(@r1[i])",):                                                              # what no source of the deck carries
        assert corpus.gaps("op", None, {"v(a)": np.ones(1)}, {"v(a)": np.ones(1), theirs: np.ones(1)})[0][0] == 0
    assert corpus.gaps("tran", x, {}, ref)[0][0] == np.inf                                     # a missing node
    assert corpus.gaps("tran", x, {"v(a)": np.array([0, np.nan, 1])}, ref)[0][0] == np.inf


def test_every_source_of_the_deck_is_compared():
    """Those in subcircuits and B sources named BE or BG too, but not the B source that ngspice makes of an E or G with an expression."""
    deck = ("* names\nV1 a 0 1\nX1 a S\nBE7 k 0 V=2\nR7 k 0 1\nE4 h 0 VALUE={v(a)}\nR8 h 0 1\n.subckt S p\nV2 p q 0\nR1 q 0 1k\nL1 p r 1m\nR2 r 0 1k\nE1 s 0 VALUE={v(p)*2}\nG1 t 0 VALUE={v(p)*1m}\n"
            "R3 s 0 1k\nR4 t 0 1k\nE2 u 0 POLY(1) p 0 1 2\nR5 u 0 1k\nBG3 z 0 V=v(p)\nR9 z 0 1\nX2 p T\n.ends\n.subckt T p\nV3 p g 0\nR1 g 0 1k\n.ends\n.op\n.end\n")
    ref = corpus.oracle(deck, 8)["op"]
    for command in corpus.ENGINES.values():
        ours = corpus.engine(command, deck)[2]["op"]
        assert corpus.gaps("op", *ours, ref)[0][0] <= 1
        sources = [k for k in ours[1] if k.startswith("i(")]
        assert len(sources) == 9 and set(sources) == {corpus.our_name(k) for k in ref if k.startswith("i(")}
        for k in sources:
            assert corpus.gaps("op", None, {n: v for n, v in ours[1].items() if n != k}, ref)[0][1] == f".op: no {k}"


def test_a_recorded_pair_allows_either_failure():
    was = {"a": {"python": "unsolved|wrong", "browser": "ok"}}
    r = lambda s: {"a": {"python": {"status": s, "detail": ""}, "browser": {"status": "ok", "detail": ""}}}
    assert corpus.compare(r("wrong"), was) == corpus.compare(r("unsolved"), was) == ([], [])
    assert len(corpus.compare(r("crash"), was)[0]) == len(corpus.compare(r("ok"), was)[1]) == 1


def test_compare_reports_every_change():
    was = {"a": {"python": "ok", "browser": "wrong"}, "b": {"python": "wrong", "browser": "wrong"}}
    r = lambda p, b: {"python": {"status": p, "detail": ""}, "browser": {"status": b, "detail": ""}}
    worse, better = corpus.compare({"a": r("wrong", "ok"), "b": r("refused", "wrong"), "c": r("ok", "ok"), "d": {"error": "ngspice"}}, was)
    assert [w.split(".")[0] for w in worse] == ["a [python]: ok -> wrong", "b [python]: wrong -> refused", "c [python]: not recorded -> ok", "c [browser]: not recorded -> ok", "d: ngspice"]
    assert [b.split(".")[0] for b in better] == ["a [browser]: wrong -> ok"]


LATCH = next(t for t in MANIFEST["own"] if t["id"] == "opamp-latch")


def latch(at: float) -> tuple[str, dict[str, float]]:
    """The latch, and the operating point that the python engine finds from v(inn) = at."""
    deck = (corpus.HERE / "circuits" / LATCH["deck"]).read_text()
    op = corpus.ospice.simulate("\n".join(ln for ln in deck.split("\n") if ln[:4] not in (".ac ", ".noi", ".tra")).replace(".op", f".nodeset v(inn)={at}\n.op"))["op"]["values"]
    return deck, op


@pytest.mark.parametrize("at", [-1, 1])
def test_a_listed_point_that_solves_and_is_stable_is_valid(at):
    assert corpus.at_rest(*latch(at), LATCH["points"]) == ""


def test_other_points_are_not():
    deck, op = latch(0)                                                                         # where ngspice settles
    assert "not a listed" in corpus.at_rest(deck, op, LATCH["points"])
    assert "unstable" in corpus.at_rest(deck, op, [{"out": op["v(out)"]}])                       # listing it is not enough
    deck, op = latch(-1)
    assert "are left over" in corpus.at_rest(deck, {**op, "v(c1)": op["v(c1)"] + 1e-6}, LATCH["points"])     # nor is being near it
    assert "to check" in corpus.at_rest(deck, {k: v for k, v in op.items() if k != "v(c1)"}, LATCH["points"])


FLIP = "* a bistable pair\nVcc vcc 0 5\nR1 vcc a 1k\nR2 vcc b 1k\nR3 a x 10k\nR4 b y 10k\nQ1 a y 0 QN\nQ2 b x 0 QN\n.model QN NPN(IS=1e-15 BF=100{})\n{}.op\n.end\n"
RLC = "* a tuned circuit\nV1 v 0 0\nL1 v a 1u\nC1 a 0 1n\nR0 a 0 10k\nG1 a 0 a 0 {}\n.op\n.end\n"
TANKS = "* four alike\nV1 v 0 0\n" + "".join(f"L{i} v a{i} 1u\nC{i} a{i} 0 1n\nR{i} a{i} 0 {{0}}\n" for i in range(4)) + "G1 a0 0 a0 0 {1}\nEa a 0 a0 0 1\nRa a 0 1k\n.op\n.end\n"
SELF = "* a source that sets itself\nB1 a 0 V=tanh({}*v(a))\n{}.op\n.end\n"
SLOW = "Rs vcc s 1g\nCs s 0 1m\n"             # 1e6 s


@pytest.mark.parametrize("deck,grow", [
    *[(FLIP.format(model, more), 1) for model in ("", " CJE=1p CJC=1p TF=1n") for more in ("", SLOW)],
    *[(FLIP.format(model, more + ".nodeset v(a)=.1 v(b)=4.5\n"), 0) for model in ("", " CJE=1p CJC=1p TF=1n") for more in ("", SLOW)],
    (RLC.format("1m"), 0), (RLC.format("-1m"), 2),
    *[(TANKS.format(r, 0), 0) for r in ("10k", "1meg", "1g")], (TANKS.format("1meg", "-1m"), 2),
    *[(SELF.format(gain, more), int(gain > 1)) for gain in (.5, 3) for more in ("", "R1 a 0 1k\n", "R1 a 0 1k\nC1 a 0 1u\n")]])
def test_stability_at_any_speed(deck, grow):
    """With no capacitance at all, beside a node so slow that the fast modes are lost in its rounding, where sharp resonances fall together, and
    around a loop of ideal sources alone."""
    op = corpus.ospice.simulate(deck)["op"]["values"]
    why = corpus.at_rest(deck, op, [{"a": op["v(a)"]}])
    assert why == (f"an unstable operating point: {grow} of its modes grow" if grow else "")


def test_another_valid_point_is_ok_and_said_to_be_another(monkeypatch):
    deck, _ = latch(-1)
    for name, r in corpus.judge(deck, LATCH["points"]).items():
        assert r["status"] == "ok" and r["detail"].startswith("another valid point"), (name, r)
    assert all(r["status"] == "wrong" for r in corpus.judge(deck).values())                     # only where the points are listed
    good = corpus.engine                                                                        # right point, wrong gain
    monkeypatch.setattr(corpus, "engine", lambda c, d: (lambda s, t, o: (s, t, {**o, "ac": (o["ac"][0], {k: 1.001 * v for k, v in o["ac"][1].items()})}))(*good(c, d)))
    assert all(r["status"] == "wrong" and "from the same operating point" in r["detail"] for r in corpus.judge(deck, LATCH["points"]).values())
