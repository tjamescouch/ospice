"""Run pinned MIT-licensed SPICE projects, and circuits of our own, through both engines and ngspice.

    python tests/corpus/corpus.py [--filter x] [--offline] [--update-baseline] [--report-md f] [--report-json f]

manifest.json names the decks and the commit each comes from; baseline.json records how each fares.
A circuit with several operating points lists those it may rest at as "points", some node voltages each; see at_rest.
Where rounding decides how a deck fails, its entry reads "unsolved|wrong"; add the second word by hand.
A downloaded deck is untrusted. ngspice runs commands, shell commands among them, from a .control block, a line
that starts with *# and a file that starts with *ng_script, so none of these reaches it: only the analyses a
block asks for are kept, as cards. Included files have to lie inside the same repository.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import posixpath
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import scipy.linalg

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(HERE.parent)]
import equations
import ngspice_oracle
import ospice

ENGINES = {"python": [sys.executable, str(HERE / "run_python.py")], "browser": ["node", str(ROOT / "tests" / "run_deck.mjs")]}
REL, FLOOR, TRAN_REL = 1e-6, 1e-9, 5e-3         # test_ngspice.py's limits
SECONDS = 120     # ends a hang; a slow machine needs twice the time of a fast one for the same steps
ANALYSES = ("op", "dc", "ac", "tran", "noise")
# ok        every node voltage and source current is within the limits, if need be from another operating point: at_rest
# wrong     the engine answered, and the answer is not ngspice's
# refused   it said that it cannot read the deck
# unsolved  it read the deck and found no solution
# crash     any other error            timeout   no answer in SECONDS
ANOTHER = "another valid point"
NEARER = "ngspice agrees once it is asked nearer to one time or value"
STATUSES = ("ok", "wrong", "refused", "unsolved", "crash", "timeout")


class CorpusError(RuntimeError):
    """The deck, its repository or ngspice is at fault, not ospice."""


# ---- Fetching

class Repo:
    """Files of one repository at one commit, downloaded one at a time and kept."""

    def __init__(self, entry: dict, cache: pathlib.Path, offline: bool = False):
        self.name, self.commit, self.offline = entry["repo"], entry["commit"], offline
        if entry["license"] != "MIT":
            raise CorpusError(f"{self.name}: only MIT, not {entry['license']}")
        if not re.fullmatch(r"[0-9a-f]{40}", self.commit) or not re.fullmatch(r"[\w.-]+/[\w.-]+", self.name):
            raise CorpusError(f"{self.name}@{self.commit}: needs owner/name and a full commit hash")
        self.dir = cache / f"{self.name.replace('/', '__')}-{self.commit[:12]}"
        if "Permission is hereby granted, free of charge" not in " ".join(self.read(entry["licenseFile"]).split()):
            raise CorpusError(f"{self.name}: {entry['licenseFile']} is not the MIT licence")

    def read(self, path: str) -> str:
        path = posixpath.normpath(path)
        if path.startswith(("/", "..")) or "\\" in path:
            raise CorpusError(f"{path} is outside the repository")
        kept = self.dir / path
        if not kept.exists():
            if self.offline:
                raise CorpusError(f"{self.name}: {path} is not in the cache")
            url = f"https://raw.githubusercontent.com/{self.name}/{self.commit}/{urllib.parse.quote(path)}"
            for wait in (1, 4, None):
                try:
                    blob = urllib.request.urlopen(url, timeout=30).read()
                    break
                except OSError as e:
                    if wait is None or getattr(e, "code", 0) == 404:
                        raise CorpusError(f"{self.name}: {path}: {e}") from e
                    time.sleep(wait)
            kept.parent.mkdir(parents=True, exist_ok=True)
            part = kept.with_name(f"{kept.name}.{os.getpid()}.{id(self)}")
            part.write_bytes(blob)
            part.replace(kept)
        blob = kept.read_bytes()
        try:
            return blob.decode("utf-8-sig")
        except UnicodeDecodeError:
            return blob.decode("latin-1")


# ---- Preparing

OUTPUT = {".print", ".plot", ".save", ".probe", ".meas", ".measure", ".four", ".width", ".title", ".backanno"}
CARDS = {".model", ".subckt", ".ends", ".param", ".params", ".func", ".global", ".ic", ".nodeset", ".option", ".options", ".temp",
         ".if", ".elseif", ".else", ".endif", *(f".{a}" for a in ANALYSES)}


COMMAND = re.compile(r"\s*\*\s*(#|ng_script)", re.I)
READS_FILE = re.compile(r"\w*file\w*\s*=|\bfilesource\b", re.I)


def prepare(read, path: str) -> str:
    """The deck as both simulators get it: includes in place, no .control block, one analysis of each kind."""
    lines = read(path).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if COMMAND.match(lines[0]) or lines[0].lower().split()[:1] in ([".control"], [".include"], [".inc"], [".lib"]):
        raise CorpusError("its first line is a command")
    kept, lifted = [lines[0]], []

    def walk(lines: list[str], base: str, depth: int) -> bool:
        control = dropping = False
        for raw in lines:
            word = (raw.split() or [""])[0].lower()
            if not control and word[:1] not in ("*", ";", "$") and READS_FILE.search(raw):
                raise CorpusError(f"a part that reads a file: {raw.strip()}")
            if word == ".control":
                control = True
            elif word == ".endc":
                control = False
            elif control:
                if word in ANALYSES:
                    lifted.append(f".{raw.strip()}")
                elif word in ("alter", "altermod", "alterparam", "set", "option") and not lifted and "temp" in raw.lower() + ("temp" if word.startswith("alter") else ""):
                    raise CorpusError(f"its .control block changes the circuit first: {raw.strip()}")
            elif word.startswith("+"):
                if not dropping:
                    kept.append(raw)
            elif not word or word[0] in "*;$":
                if not COMMAND.match(raw):
                    kept.append(raw)
            elif word == ".end":
                return True
            else:
                dropping = word in OUTPUT
                if word in (".include", ".inc", ".lib") and len(raw.split()) > 1:
                    if depth > 8:
                        raise CorpusError("includes go round in a circle")
                    name, section = raw.split(None, 1)[1].split(";")[0].strip(), None
                    if word == ".lib" and (m := re.fullmatch(r"""("[^"]+"|'[^']+'|\S+)\s+(\S+)""", name)):
                        name, section = m[1], m[2].lower()
                    inner = posixpath.join(base, name.strip("\"'"))
                    text = read(inner).replace("\r\n", "\n").split("\n")
                    if section:
                        words = [ln.lower().split() for ln in text]
                        first = next((i for i, w in enumerate(words) if w == [".lib", section]), None)
                        if first is None:
                            raise CorpusError(f"{inner} has no section {section}")
                        text = text[first + 1:next((i for i in range(first, len(words)) if words[i][:1] == [".endl"]), len(text))]
                    if walk(text, posixpath.dirname(inner), depth + 1):
                        return True
                elif word[0] == "." and word not in CARDS and not dropping:
                    raise CorpusError(f"no support for {word}")
                elif not dropping:
                    kept.append(raw)
        return False

    walk(lines[1:], posixpath.dirname(path), 0)
    out, seen, skipping = [], set(), False
    for raw in kept + lifted:
        kind = (raw.split() or [""])[0].lower()
        if kind[1:] in ANALYSES and kind[:1] == ".":
            skipping = kind in seen
            seen.add(kind)
        elif not raw.startswith("+"):
            skipping = False
        if not skipping:
            out.append(raw)
    return "\n".join(out) + "\n" + ("" if seen else ".op\n") + ".end\n"


# ---- ngspice

LOOSE = re.compile(r"\b(reltol|abstol|vntol|trtol|chgtol|pivtol|pivrel|itl\d|temp|tnom|acct|list|node|opts|nopage|nomod)\b(\s*=\s*\S+)?", re.I)


FOREIGN = {"if": ".func if(c,a,b) {ternary_fcn(c,a,b)}", "limit": ".func limit(x,a,b) {min(max(x,a),b)}"}


def oracle(deck: str, refine: int) -> dict[str, dict[str, np.ndarray]]:
    """The deck's own temperature, start time, step limit and UIC, with tight tolerances and at least `refine` steps to a tstep."""
    lines, temp, tnom = deck.split("\n"), 27.0, 27.0
    for m in re.finditer(r"^\.(?:temp\s+(\S+)|options?\b.*)", deck, flags=re.I | re.M):
        if m[1]:
            temp = ospice.parse_val(m[1])
        for key, val in re.findall(r"\b(temp|tnom)\s*=\s*(\S+)", m[0], flags=re.I):
            temp, tnom = (ospice.parse_val(val), tnom) if key.lower() == "temp" else (temp, ospice.parse_val(val))
    scale = (ngspice_oracle.matched_temp_c(ospice.VT_NOM) + 273.15) / 300.15
    matched = lambda c: (c + 273.15) * scale - 273.15
    tran = re.search(r"^\.tran\b", deck, flags=re.I | re.M)
    tols = "reltol=1e-6 abstol=1e-10 vntol=1e-8" if tran else "reltol=1e-7 abstol=1e-15 vntol=1e-11"
    out = [lines[0], f".options {tols} trtol=1 itl1=500 itl2=500 itl4=200 temp={matched(temp):.12g} tnom={matched(tnom):.12g}"]
    # ngspice has no if(), and its limit() is a random number: these are those of LTspice and PSpice, as its manual writes them (12.11).
    out += [card for name, card in FOREIGN.items() if re.search(rf"(?<![\w.]){name}\s*\(", deck, flags=re.I) and not re.search(rf"^\.func\s+{name}\b", deck, flags=re.I | re.M)]
    for ln in lines[1:]:
        word = (ln.split() or [""])[0].lower()
        if word == ".temp":
            continue
        if word in (".option", ".options"):
            ln = LOOSE.sub("", ln)
        if word == ".tran":
            toks, uic = [t for t in ln.split(";")[0].split()[1:] if t.lower() != "uic"], " uic" * bool(re.search(r"\buic\b", ln, flags=re.I))
            try:
                nums = [ospice.parse_val(t) for t in toks]
            except ValueError as e:
                raise CorpusError(f"{ln}: {e}") from e
            if len(nums) < 2:
                raise CorpusError(f"{ln}: no stop time")
            start, limit = (nums[2:3] or [0])[0], (nums[3:4] or [np.inf])[0]
            ln = f".tran {nums[0]:.12g} {nums[1]:.12g} {start:.12g} {min(limit, nums[0] / refine, nums[1] / 50):.9g}{uic}"
        out.append(ln)
    try:
        blob, log = ngspice_oracle._batch("\n".join(out), raw=True, timeout=SECONDS)
    except subprocess.TimeoutExpired as e:
        raise CorpusError("ngspice took too long") from e
    except ngspice_oracle.NgspiceError as e:
        raise CorpusError(str(e)) from e
    plots = {ngspice_oracle.PLOTS[p["name"]]: p["data"] for p in ngspice_oracle.parse_raw(blob) if p["name"] in ngspice_oracle.PLOTS}
    want = {m.lower() for m in re.findall(r"^\.(op|dc|ac|tran|noise)\b", deck, flags=re.M | re.I)}
    if want - set(plots) or any(not len(v) or not np.all(np.isfinite(v)) for p in plots.values() for v in p.values()):
        raise CorpusError(f"ngspice gave no usable {sorted(want - set(plots)) or 'numbers'}: {' '.join(log.split())[-600:]}")
    if not any(our_name(k) for kind in want - {"noise"} for k in plots[kind]) and want != {"noise"}:
        raise CorpusError("it has no node to compare")
    return {k: plots[k] for k in want}


# ---- Comparing

def our_name(vector: str) -> str | None:
    """ngspice's v(x1.x2.n) is v(1_2_n) here. None for what ospice has no word for, such as the node e1_int1 that ngspice puts inside VALUE=."""
    m = re.fullmatch(r"([vi])\((.+)\)", vector)
    if not m or "#" in m[2] or re.search(r"(^|\.)[eg]\w*_int\d+$", m[2]) or m[2].endswith("-sweep") or (m[1] == "i" and "." in m[2]):
        return None
    *inside, last = m[2].split(".")
    return f"{m[1]}({''.join(f'{x[1:]}_' for x in inside)}{last})" if all(x.startswith("x") for x in inside) else None


def gaps(kind: str, x, traces: dict, ref: dict) -> list[tuple[float, str, float]]:
    """(error / limit, what, where on the x axis) for every vector, worst first."""
    found = []
    if kind == "noise":
        pairs = [(k, k + "_spectrum") for k in ("onoise", "inoise")]
    else:
        pairs = [(our_name(k), k) for k in ref if our_name(k)]
    if kind in ("ac", "noise"):
        f = ref["frequency"].real
        if len(f) != len(x) or not np.allclose(f, x, rtol=1e-9, atol=0):
            return [(np.inf, f".{kind}: {len(x)} frequencies, ngspice {len(f)}", np.nan)]
    for name, theirs in pairs:
        r = ref[theirs]
        if name not in traces:
            if name.startswith("i("):       # a current that ospice does not report
                continue
            return [(np.inf, f".{kind}: no {name}", np.nan)]
        v = np.asarray(traces[name])
        if kind == "tran":
            inside = np.asarray(x) >= ref["time"][0] - 1e-15
            if not inside.any() or x[-1] < ref["time"][-1] * (1 - 1e-6):
                return [(np.inf, ".tran: other times", np.nan)]
            v, r = v[inside], np.interp(np.asarray(x)[inside], ref["time"], r)
            # An edge that both draw at one time may fall on either side of it, by rounding alone.
            near = 1e-9 * ref["time"][-1]
            for t in (x[inside] - near, x[inside] + near):
                other = np.interp(t, ref["time"], ref[theirs])
                r = np.where(np.abs(v - other) < np.abs(v - r), other, r)
            err, lim = np.abs(v - r), TRAN_REL * np.max(np.abs(ref[theirs])) + FLOOR
        else:
            if len(v) != len(r):
                return [(np.inf, f".{kind}: {len(v)} points, ngspice {len(r)}", np.nan)]
            err, lim = np.abs(v - r), REL * np.abs(r) + (0.0 if kind == "noise" else FLOOR)
        ratio = np.where(np.isfinite(err), err / np.maximum(lim, 1e-300), np.inf)
        j = int(np.argmax(ratio))
        where = np.asarray(x)[inside] if kind == "tran" else x
        found.append((float(ratio[j]), f".{kind} {name}[{j}] {v[j]:.6g}, ngspice {r[j]:.6g}", float(where[j]) if where is not None else np.nan))
    return sorted(found, reverse=True) or [(np.inf, f".{kind}: nothing to compare", np.nan)]


def settled(deck: str, coarse: dict, fine: dict) -> None:
    """ngspice has to agree with itself, at half the limit and at the times ospice prints, to be the judge of a transient."""
    m = re.search(r"^\.tran\s+(\S+)", deck, flags=re.I | re.M)
    if m:
        t = coarse["tran"]["time"]
        x = np.append(np.arange(t[0], t[-1], ospice.parse_val(m[1])), t[-1])
        names = {our_name(k): np.interp(x, t, v) for k, v in coarse["tran"].items() if our_name(k)}
        ratio, what, _ = gaps("tran", x, names, fine["tran"])[0]
        if not ratio <= 0.5:
            raise CorpusError(f"ngspice disagrees with itself when its step changes: {what}")


def engine(command: list[str], deck: str) -> tuple[str, str, dict]:
    try:
        p = subprocess.run(command, input=deck, text=True, capture_output=True, cwd=str(ROOT), timeout=SECONDS)
    except subprocess.TimeoutExpired:
        return "timeout", f"no answer in {SECONDS} s", {}
    if p.returncode == 0:
        out = {}
        for kind, r in json.loads(p.stdout).items():
            if kind == "op":
                out[kind] = (None, {k: np.array(v) for k, v in r.items()})
            elif kind == "ac":
                out[kind] = (np.array(r["x"]), {k: np.array(r["re"][k]) + 1j * np.array(r["im"][k]) for k in r["re"]})
            else:
                out[kind] = (np.array(r["x"]), {k: np.array([np.nan if y is None else y for y in v]) for k, v in r["v"].items()})
        return "ok", "", out
    said = [ln.strip() for ln in p.stderr.splitlines() if re.match(r"\s*(\w+\.)*(\w*Error|Drift|Uncaught)\b.*?:", ln)]
    line = (said or p.stderr.strip().splitlines() or ["it stopped without a word"])[-1 if "run_python" in " ".join(command) else 0][:200]
    if re.search(r"KCL|converge|singular", line, flags=re.I):
        return "unsolved", line, {}
    return ("refused" if re.search(r"Cannot parse|Unsupported|Unknown|expects|needs", line) else "crash"), line, {}


def reference(deck: str) -> dict[str, dict[str, np.ndarray]]:
    ref = oracle(deck, 32)
    if re.search(r"^\.tran\b", deck, flags=re.I | re.M):
        settled(deck, oracle(deck, 8), ref)
    return ref


def nearer(deck: str, ours: dict, ref: dict, edges: list[float]) -> dict:
    """ngspice's answers, read more exactly where they are apart from ours; every limit is applied as before.

    .dc: ngspice adds up the steps of a sweep, so it is a few 1e-14 off the value that the deck asks for, which a gain of 1e9
    shows. It is asked again at that value, from its own solution beside it.
    .tran: it knows an edge only to within its own step. It is given a time point close before and after, no further than what
    counts as one time in gaps(). `edges` collects those places.
    """
    places = {kind: {at for ratio, _, at in gaps(kind, *ours[kind], ref[kind]) if 1 < ratio < np.inf} for kind in ("dc", "tran") if kind in ref}
    ref = dict(ref)
    if places.get("tran"):
        edges.extend(places["tran"])
        end = float(ref["tran"]["time"][-1])
        corners = sorted({t + side * 1e-9 * end for t in edges for side in (-1, 0, 1) if t > 1e-9 * end})
        lines = deck.split("\n")
        extra = f"vnearer nearer 0 PWL({' '.join(f'{t!r} 0' for t in [0.0, *corners])})\nrnearer nearer 0 1"
        plots = oracle("\n".join([lines[0], extra, *lines[1:]]), 32)
        ref["tran"] = {n: v for n, v in plots["tran"].items() if "nearer" not in n}
    card = re.search(r"^\.dc\s+(\S+)\s+\S+\s+\S+\s+\S+\s*$", deck, flags=re.I | re.M)
    for at in places.get("dc", ()) if card else ():
        sweep = next(v for k, v in ref["dc"].items() if "-sweep" in k)
        j = int(np.argmin(abs(sweep - at)))
        if sweep[j] == at:
            continue
        title, rest = re.sub(r"^\.(op|ac|tran|noise|nodeset)\b.*\n", "", deck.replace(card[0], f".dc {card[1]} {at!r} {at!r} 1"), flags=re.I | re.M).split("\n", 1)
        start = [f".nodeset {k}={float(v[j])!r}" for k, v in ref["dc"].items() if k.startswith("v(") and "#" not in k and "sweep" not in k]
        point = oracle("\n".join([title, *start, rest]), 32)["dc"]
        ref["dc"] = {k: np.where(np.arange(len(v)) == j, point[k][0], v) for k, v in ref["dc"].items()}
    return ref


def apart(ours: dict, ref: dict) -> tuple[float, str, float]:
    """The worst gap of all analyses."""
    return max((gaps(k, *ours[k], ref[k])[0] if k in ours else (np.inf, f"no .{k}", np.nan)) for k in ref)


def at_rest(deck: str, values: dict[str, float], points: list[dict[str, float]]) -> str:
    """Why the circuit cannot rest at these voltages and currents, or "" if it can.

    It has to be a point that the deck's entry lists, solve the equations as closely as Newton's method has to, and be
    stable: x' = -C^-1 G x must die out, so the eigenvalues of G^-1 C, its time constants, are not negative.
    """
    if not any(all(abs(values.get(f"v({n})", np.inf) - v) <= 1e-5 * abs(v) + FLOOR for n, v in p.items()) for p in points):
        return "not a listed operating point"
    circuit = ospice.MNACircuit(ospice.parse_deck(deck))
    names = [f"v({n})" for n in circuit.node_idx] + [f"i({el.name})" for el in circuit.branch_elems]
    if missing := [n for n in names if n not in values]:
        return f"no {missing[0]} to check the operating point with"
    circuit.solve_nr()                              # puts the switches where they rest
    x = np.array([values[n] for n in names])
    f, G, _ = circuit.eval_residual_and_jacobian(x)
    kcl, step = float(abs(f).max()), float(abs(np.linalg.solve(G, f)).max())
    if not equations.settled(kcl, step):
        return f"not an operating point: {kcl:.1e} A are left over"
    times = scipy.linalg.eigvals(np.linalg.solve(G, circuit.equations.capacitance(x))).real
    if times.min() < -1e-12 * abs(times).max():     # rounding makes zeros of either sign
        return f"an unstable operating point: it is left with a time constant of {-times.min():.1e} s"
    return ""


def from_point(deck: str, values: dict[str, float], ref: dict) -> str:
    """The deck with ngspice's search started at these voltages."""
    title, rest = deck.split("\n", 1)
    near = [f"{k}={values[our_name(k)]!r}" for k in ref["op"] if k.startswith("v(") and our_name(k) in values]
    return "\n".join([title, *(f".nodeset {n}" for n in near), rest])


def judge(deck: str, points: list[dict[str, float]] = ()) -> dict[str, dict]:
    ref, out = reference(deck), {}
    for name, command in ENGINES.items():
        began = time.monotonic()
        status, detail, ours = engine(command, deck)
        ratio = None
        if status == "ok":
            ratio, detail, at = apart(ours, ref)
            sharp, edges = ref, []
            for _ in range(3 if 1 < ratio < np.inf else 0):     # is it only where ngspice's answer was read?
                sharp = nearer(deck, ours, sharp, edges)
                again = apart(ours, sharp)[0]
                if again <= 1:
                    ratio, detail = again, f"{NEARER}: {detail.split('[')[0]} at {at:.6g}"
                    break
            if not ratio <= 1 and points:
                op = {k: float(v[0]) for k, v in ours["op"][1].items()}
                why = at_rest(deck, op, points)
                if not why:         # then ngspice has to give the same answers from there
                    ratio, detail, _ = apart(ours, reference(from_point(deck, op, ref)))
                    why = "ngspice from the same operating point"
                    if ratio <= 1:
                        detail = f"{ANOTHER}, not the one ngspice settles on: " + ", ".join(f"v({n}) = {op[f'v({n})']:.6g}" for n in points[0])
                        why = ""
                detail += f" ({why})" if why else ""
            status = "ok" if ratio <= 1 else "wrong"
        out[name] = {"status": status, "detail": detail, "ratio": ratio, "ms": round(1000 * (time.monotonic() - began)),
                     "vectors": sum(len([k for k in v if our_name(k)]) for v in ref.values())}
    return out


# ---- The command

def targets(manifest: dict, only: str = "") -> list[tuple[str, dict, dict]]:
    out = [(f"{repo['id']}/{t['id']}", repo, t) for repo in manifest["repos"] for t in repo["targets"]]
    out += [(f"own/{t['id']}", {"category": "own circuits"}, t) for t in manifest["own"]]
    return [t for t in out if only.lower() in f"{t[0]} {t[1]['category']}".lower()]


def run(chosen: list, cache: pathlib.Path, offline: bool, jobs: int) -> dict[str, dict]:
    def one(item):
        key, repo, target = item
        try:
            if "repo" in repo:
                deck = prepare(Repo(repo, cache, offline).read, target["deck"])
            else:
                deck = (HERE / "circuits" / target["deck"]).read_text()
            return key, judge(deck, target.get("points", ()))
        except CorpusError as e:
            return key, {"error": str(e)}
    with concurrent.futures.ThreadPoolExecutor(jobs) as pool:
        return dict(pool.map(one, chosen))


def compare(results: dict, baseline: dict) -> tuple[list[str], list[str]]:
    """What got worse or is new, and what got better. Anything but the recorded status is one of the two."""
    worse, better = [], []
    for key, r in results.items():
        if "error" in r:
            worse.append(f"{key}: {r['error']}")
            continue
        for name in ENGINES:
            was, now = baseline.get(key, {}).get(name), r[name]["status"]
            if now not in (was or "").split("|"):
                (better if was and now == "ok" else worse).append(f"{key} [{name}]: {was or 'not recorded'} -> {now}. {r[name]['detail']}")
    return worse, better


def report(chosen: list, results: dict, worse: list[str], better: list[str]) -> str:
    counts = {n: collections.Counter(r[n]["status"] for r in results.values() if n in r) for n in ENGINES}
    out = ["# SPICE corpus against ngspice", ""]
    out += [f"- **{n}**: " + ", ".join(f"{c[s]} {s}" for s in STATUSES if c[s]) for n, c in counts.items()]
    for title, lines in (("Worse than recorded", worse), ("Better than recorded", better)):
        out += ["", f"## {title}", "", *(f"- {ln}" for ln in lines)] if lines else []
    out += ["", "| Deck | Python | Browser | Detail |", "| --- | --- | --- | --- |"]
    for key, repo, _ in chosen:
        r = results[key]
        cells = [r[n]["status"] for n in ENGINES] if "error" not in r else ["error", "error"]
        told = [r[n]["detail"] for n in sorted(ENGINES, key=lambda n: r[n]["status"] == "ok") if r[n]["status"] != "ok" or r[n]["detail"].startswith((ANOTHER, NEARER))] if "error" not in r else [r["error"]]
        detail = (told or [""])[0]
        name = f"[{key}](https://github.com/{repo['repo']})" if "repo" in repo else key
        out.append(f"| {name} | {cells[0]} | {cells[1]} | {' '.join(detail.split())[:140].replace('|', chr(92) + '|')} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--filter", default="")
    ap.add_argument("--cache", type=pathlib.Path, default=pathlib.Path(os.environ.get("OSPICE_CORPUS_CACHE", ROOT / ".cache" / "corpus")))
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--report-md", type=pathlib.Path)
    ap.add_argument("--report-json", type=pathlib.Path)
    args = ap.parse_args()
    manifest, path = json.loads((HERE / "manifest.json").read_text()), HERE / "baseline.json"
    baseline = json.loads(path.read_text()) if path.exists() else {}
    chosen = targets(manifest, args.filter)
    if not chosen:
        ap.error(f"nothing matches {args.filter!r}")
    results = run(chosen, args.cache, args.offline, args.jobs)
    worse, better = compare(results, baseline)
    text = report(chosen, results, worse, better)
    print(text)
    if args.report_md:
        args.report_md.write_text(text)
    if args.report_json:
        args.report_json.write_text(json.dumps(results, indent=1) + "\n")
    broken = [k for k, r in results.items() if "error" in r]
    if args.update_baseline:
        if broken:
            print("not recorded, because these did not run:", *broken, file=sys.stderr)
            return 1
        baseline.update({k: {n: was if (now := r[n]["status"]) in (was := baseline.get(k, {}).get(n, "")).split("|") else now for n in ENGINES} for k, r in results.items()})
        if not args.filter:
            baseline = {k: baseline[k] for k in results}
        path.write_text(json.dumps(dict(sorted(baseline.items())), indent=1) + "\n")
        return 0
    if better:
        print("Some decks do better than recorded. Record it with --update-baseline.", file=sys.stderr)
    return 1 if worse or better else 0


if __name__ == "__main__":
    sys.exit(main())
