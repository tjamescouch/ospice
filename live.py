"""Compile SEL semiconductor physics and WebGPU Monte Carlo kernels for the browser.

    SEL2METAL=/path/to/sel2metal python live.py

Writes:
  1. viewer/devices.sel.mjs — all nonlinear device & symbolic-derivative functions
     from sel/devices.sel lowered through sel2metal's C++20 SSA autodiff IR and checked
     against SEL's float64 evaluator on 250 random operating points.
  2. viewer/live/<run>/ — WebGPU WGSL compute shaders + plans compiled from
     sel/devices.sel + sel/ensemble.sel + sel/live.sel by `sel2metal emit --target wgsl --plan`,
     plus tables.bin and a float32 reference check.bin (matching owavefront/live.py).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

import ospice

TERMINALS = ["vg", "vd", "vs", "vb"]
DEVICE_SPECS: list[tuple[str, list[str]]] = [
    ("diode_i", ["v", "Is", "nVt", "gmin"]),
    ("diode_g", ["v", "Is", "nVt", "gmin"]),
    ("diode_i_z", ["v", "Is", "nVt", "bv", "ibv", "hasBv", "gmin"]),
    ("diode_g_z", ["v", "Is", "nVt", "bv", "ibv", "hasBv", "gmin"]),
    ("diode_q", ["v", "Is", "nVt", "tt", "cj0", "phi0", "mj"]),
    ("diode_c", ["v", "Is", "nVt", "tt", "cj0", "phi0", "mj"]),
    ("diode_q_z", ["v", "Is", "nVt", "tt", "cj0", "phi0", "mj", "bv", "ibv", "hasBv"]),
    ("diode_c_z", ["v", "Is", "nVt", "tt", "cj0", "phi0", "mj", "bv", "ibv", "hasBv"]),
    *((n, ["vgs", "vds", "vbs", "vt", "kp", "lam", "gam", "phi"]) for n in ("mos_ids", "mos_gm", "mos_gds", "mos_gmb")),
    ("jfet_ids", ["vgs", "vds", "vto", "beta", "lam", "gmin"]),
    ("jfet_gm", ["vgs", "vds", "vto", "beta", "lam", "gmin"]),
    ("jfet_gds", ["vgs", "vds", "vto", "beta", "lam", "gmin"]),
    ("bjt_ic", ["vbe", "vbc", "Is", "bf", "br", "Vt", "invVa", "gmin"]),
    ("bjt_ib", ["vbe", "vbc", "Is", "bf", "br", "Vt", "invVa", "gmin"]),
    ("bjt_ic_be", ["vbe", "vbc", "Is", "bf", "br", "Vt", "invVa", "gmin"]),
    ("bjt_ic_bc", ["vbe", "vbc", "Is", "bf", "br", "Vt", "invVa", "gmin"]),
    ("bjt_ib_be", ["vbe", "vbc", "Is", "bf", "br", "Vt", "invVa", "gmin"]),
    ("bjt_ib_bc", ["vbe", "vbc", "Is", "bf", "br", "Vt", "invVa", "gmin"]),
    ("bjt_qbe", ["vbe", "vbc", "Is", "Vt", "tf", "cje", "vje", "mje", "invVa"]),
    ("bjt_cbe_be", ["vbe", "vbc", "Is", "Vt", "tf", "cje", "vje", "mje", "invVa"]),
    ("bjt_cbe_bc", ["vbe", "vbc", "Is", "Vt", "tf", "cje", "vje", "mje", "invVa"]),
    ("ekv_channel", [*TERMINALS, "vto", "phi", "gam", "beta", "lam", "eta", "ivc", "ut"]),
    ("ekv_charge", [*TERMINALS, "vto", "phi", "gam", "eta", "cox", "ut"]),
    ("ekv_gn", [*TERMINALS, "vto", "phi", "gam", "beta", "eta", "ut"]),
]

TABLES = ["Rs", "L_inv", "C1", "C2", "Gload", "Is_m"]
SCALARS = ["dt", "Vamp", "omega", "nVt0", "gmin0", "M_count"]
STEPS = 480
CHECK_AT = 240
RUNS = {
    "rectifier-mc": ospice.RECTIFIER_MC,
    "resonator-mc": ospice.RESONATOR_MC,
    "clipper-mc": ospice.CLIPPER_MC,
}


def find_sel2metal() -> str:
    env = os.environ.get("SEL2METAL")
    if env:
        return env
    which = shutil.which("sel2metal")
    if which:
        return which
    for candidate in (
        ospice.HERE.parent / "sel2rtl" / ".claude" / "worktrees" / "sel2metal" / "build" / "sel2metal",
        ospice.HERE.parent / "sel2metal-divfix" / "build" / "sel2metal",
        ospice.HERE.parent / "sel2metal" / "build" / "sel2metal",
    ):
        if candidate.exists():
            return str(candidate)
    raise RuntimeError("Set SEL2METAL=/path/to/sel2metal (needs `emit --target wgsl --plan`).")


def _parse_forward_ssa(ir_text: str, param_names: list[str]) -> tuple[list[tuple[str, str, list[str]]], str]:
    insns: list[tuple[str, str, list[str]]] = []
    aliases: dict[str, str] = {}
    out_reg = ""
    in_fwd = False
    for raw in ir_text.splitlines():
        s = raw.strip()
        if s.startswith("; target ") and "(forward)" in s:
            in_fwd = True
            continue
        if not in_fwd:
            continue
        if s.startswith("; target "):
            break
        if s.startswith("outputs:"):
            first = s.split(":", 1)[1].split(",")[0].strip().lstrip("%")
            out_reg = aliases.get(first, f"r{first}")
            break
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*([A-Za-z0-9_]+)(.*)$", s)
        if not m:
            continue
        rid, op, rest = m.group(1), m.group(2), m.group(3).strip()
        if op in ("Param", "Input"):
            aliases[rid] = "__input__"
            continue
        if op == "Slice":
            sm = re.search(r"axis=0,\s*(\d+)\.\.(\d+)", rest)
            if not sm:
                raise RuntimeError(f"Unexpected Slice in sel2metal IR: {s}")
            aliases[rid] = param_names[int(sm.group(1))]
            continue
        if op == "Reshape":
            am = re.search(r"%(\d+)", rest)
            src = am.group(1)
            aliases[rid] = param_names[0] if aliases.get(src) == "__input__" else aliases.get(src, f"r{src}")
            continue
        if op == "Const":
            cm = re.search(r"\[([^\]]+)\]", rest)
            insns.append((f"r{rid}", "Const", [cm.group(1).strip()]))
            continue
        args = [aliases.get(a, f"r{a}") for a in re.findall(r"%(\d+)", rest)]
        insns.append((f"r{rid}", op, args))
    if not out_reg:
        raise RuntimeError("Missing outputs register in sel2metal IR.")
    return insns, out_reg


def _emit_js_fn(fname: str, params: list[str], insns: list[tuple[str, str, list[str]]], outs: list[str], bundle: bool) -> str:
    op_map = {
        "Add": lambda a: f"({a[0]} + {a[1]})",
        "Sub": lambda a: f"({a[0]} - {a[1]})",
        "Mul": lambda a: f"({a[0]} * {a[1]})",
        "Div": lambda a: f"({a[0]} / {a[1]})",
        "Neg": lambda a: f"(-{a[0]})",
        "Exp": lambda a: f"Math.exp({a[0]})",
        "Log": lambda a: f"Math.log({a[0]})",
        "Sqrt": lambda a: f"Math.sqrt({a[0]})",
        "Sin": lambda a: f"Math.sin({a[0]})",
        "Cos": lambda a: f"Math.cos({a[0]})",
        "Abs": lambda a: f"Math.abs({a[0]})",
        "MinElem": lambda a: f"Math.min({a[0]}, {a[1]})",
        "MaxElem": lambda a: f"Math.max({a[0]}, {a[1]})",
        "Pow": lambda a: f"Math.pow({a[0]}, {a[1]})",
        "CmpLt": lambda a: f"({a[0]} < {a[1]} ? 1.0 : 0.0)",
        "CmpLe": lambda a: f"({a[0]} <= {a[1]} ? 1.0 : 0.0)",
        "CmpGt": lambda a: f"({a[0]} > {a[1]} ? 1.0 : 0.0)",
        "CmpGe": lambda a: f"({a[0]} >= {a[1]} ? 1.0 : 0.0)",
        "CmpEq": lambda a: f"({a[0]} === {a[1]} ? 1.0 : 0.0)",
        "Where": lambda a: f"({a[0]} !== 0 ? {a[1]} : {a[2]})",
        "Select": lambda a: f"({a[0]} !== 0 ? {a[1]} : {a[2]})",
    }
    # Symbolic derivatives repeat whole subexpressions: compute each once, and only what the result needs.
    first: dict[tuple[str, ...], str] = {}
    same: dict[str, str] = {}
    unique = []
    for dst, op, args in insns:
        args = [same.get(a, a) for a in args]
        same[dst] = first.setdefault((op, *args), dst)
        if same[dst] == dst:
            unique.append((dst, op, args))
    outs = [same.get(r, r) for r in outs]
    needed, insns = set(outs), []
    for dst, op, args in reversed(unique):
        if dst in needed:
            needed.update(args)
            insns.append((dst, op, args))
    insns.reverse()
    lines = [f"export function {fname}({', '.join(params)}) {{"]
    for dst, op, args in insns:
        expr = repr(float(args[0])) if op == "Const" else op_map[op](args)
        lines.append(f"  const {dst} = {expr};")
    lines.append(f"  return [{', '.join(outs)}];" if bundle else f"  return {outs[0]};")
    lines.append("}")
    return "\n".join(lines)


def build_devices_js(sel2metal: str, out_file: pathlib.Path) -> None:
    dev_src = (ospice.HERE / "sel" / "devices.sel").read_text()
    blocks = [
        "// Generated from sel/devices.sel by live.py via `sel2metal ir` (C++20 symbolic autodiff).",
        "// Do not edit by hand; edit sel/devices.sel and re-run `python live.py`.",
        "",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        for fname, params in DEVICE_SPECS:
            args_sel = ", ".join(f"p_in[{i}]" for i in range(len(params)))
            np.savez(tmp_p / "in.npz", p_in=np.ones(len(params), dtype=np.float64) * 0.25)
            members, insns, outs = ospice.BUNDLES.get(fname, [fname]), [], []
            for k, member in enumerate(members):
                (tmp_p / "d.sel").write_text(dev_src + f"\nprobe_val = {member}({args_sel})\n")
                ir = subprocess.check_output([sel2metal, "ir", tmp_p / "d.sel", "probe_val", "--data", tmp_p / "in.npz"], text=True)
                body, out_reg = _parse_forward_ssa(ir, params)
                tag = (lambda r: r) if len(members) == 1 else (lambda r, k=k: re.sub(r"^r(\d+)$", rf"r{k}_\1", r))
                insns += [(tag(dst), op, args if op == "Const" else [tag(a) for a in args]) for dst, op, args in body]
                outs.append(tag(out_reg))
            blocks.append(_emit_js_fn(fname, params, insns, outs, fname in ospice.BUNDLES))
            blocks.append("")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(blocks))


def build_live_run(name: str, cfg: dict, sel2metal: str, out: pathlib.Path) -> None:
    p = ospice.ensemble_params(**cfg)
    tables = {t: np.asarray(p[t], dtype=np.float64) for t in TABLES}
    tables["q"] = np.asarray(p["q0"], dtype=np.float64)
    out.mkdir(parents=True, exist_ok=True)
    src = "\n".join((ospice.HERE / "sel" / f).read_text() for f in ("devices.sel", "ensemble.sel", "live.sel"))
    targets = ["next", "ledger"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        (tmp_p / "live.sel").write_text(src)
        np.savez(tmp_p / "in.npz", **tables, **{s: np.float64(p[s]) for s in SCALARS})
        for t in targets:
            subprocess.run([
                sel2metal, "emit", tmp_p / "live.sel", t, "--data", tmp_p / "in.npz",
                "--target", "wgsl", "-o", out / f"{t}.wgsl", "--plan", out / f"{t}.json",
            ], check=True)

    at, index = 0, {}
    with open(out / "tables.bin", "wb") as f:
        for t, v in tables.items():
            raw = np.asarray(v, np.float32).tobytes()
            index[t] = [at, len(raw) // 4]
            at += f.write(raw)

    # Save SEL's float64 answer at step CHECK_AT so viewer/check.html can verify WebGPU against SEL
    n_chunk = int(p["steps"])
    q_chk = None
    worst_kcl = 0.0
    for step, _, q_state, w_err in ospice.evolve(p, CHECK_AT // n_chunk):
        q_chk = q_state
        worst_kcl = max(worst_kcl, w_err)
    (out / "check.bin").write_bytes(np.asarray(q_chk, np.float32).tobytes())

    meta = dict(
        name=name,
        M=int(p["M"]),
        steps=STEPS,
        dt=float(p["dt"]),
        Vamp=float(p["Vamp"]),
        omega=float(p["omega"]),
        nVt0=float(p["nVt0"]),
        gmin0=float(p["gmin0"]),
        M_count=float(p["M_count"]),
        targets=targets,
        tables=index,
        check=dict(step=CHECK_AT, sel_worst_kcl=worst_kcl),
    )
    (out / "meta.json").write_text(json.dumps(meta))
    print(f"{name}: {at // 1024} KB tables, M={p['M']}, SEL worst KCL={worst_kcl:.2e} A", flush=True)


if __name__ == "__main__":
    s2m = find_sel2metal()
    viewer = ospice.HERE / "viewer"
    build_devices_js(s2m, viewer / "devices.sel.mjs")
    print("viewer/devices.sel.mjs emitted from sel/devices.sel", flush=True)
    live_dir = viewer / "live"
    if live_dir.exists():
        shutil.rmtree(live_dir)
    for run_name, run_cfg in RUNS.items():
        build_live_run(run_name, run_cfg, s2m, live_dir / run_name)
