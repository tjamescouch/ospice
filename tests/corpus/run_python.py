"""The Python engine's side of tests/run_deck.mjs: a deck on stdin, every analysis as JSON on stdout."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import ospice

r = ospice.simulate(sys.stdin.read())
lists = lambda d: {k: [float(y) for y in v] for k, v in d.items()}
out = {"op": {k: [float(v)] for k, v in r["op"]["values"].items()}} if "op" in r else {}
if "tran" in r:
    out["tran"] = {"x": [float(t) for t in r["tran"]["time"]], "v": lists(r["tran"]["traces"])}
if "dc" in r:       # the curves of a nested sweep end to end, as ngspice has them
    curves = r["dc"].get("curves") or [r["dc"]]
    out["dc"] = {"x": [float(t) for t in r["dc"]["sweep"]] * len(curves), "v": lists({k: [y for c in curves for y in c["traces"][k]] for k in curves[0]["traces"]})}
if "ac" in r:
    t = r["ac"]["traces"]
    out["ac"] = {"x": [float(f) for f in r["ac"]["freq"]], "re": lists({k: v.real for k, v in t.items()}), "im": lists({k: v.imag for k, v in t.items()})}
if "noise" in r:
    out["noise"] = {"x": [float(f) for f in r["noise"]["freq"]], "v": lists({k: r["noise"][k] for k in ("onoise", "inoise")})}
print(json.dumps(out))
