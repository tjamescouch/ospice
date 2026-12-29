"""viewer/sparse.mjs against numpy's dense solver, and a 500-node mesh against ngspice (PLAN.md 2.3)."""
from __future__ import annotations

import json
import subprocess

import numpy as np

import ngspice_oracle
import ospice
from test_ngspice import browser_engine, worst


def node(script: str, data) -> dict:
    p = subprocess.run(["node", "--input-type=module", "-e", script], input=json.dumps(data), text=True, capture_output=True, cwd=str(ospice.HERE))
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


SOLVE = """
import fs from 'node:fs'; import {Accumulator, Pattern, SparseLU} from './viewer/sparse.mjs';
const {n, at, runs} = JSON.parse(fs.readFileSync(0, 'utf8'));
const pattern = new Pattern(n), lu = new SparseLU(pattern), acc = new Accumulator(pattern), out = [];
const fill = v => { acc.clear(); at.forEach(([r, c], i) => acc.add(r, c, v[i])); return acc.values(); };
for (const {re, im, br, bi} of runs) {
  lu.factor(fill(re), im && fill(im));
  out.push({x: lu.solve(br, bi), xt: lu.solve(br, bi, true), orderings: lu.orderings});
}
process.stdout.write(JSON.stringify(out, (k, v) => v instanceof Float64Array ? Array.from(v) : v));
"""


def random_mna(rng: np.random.Generator, n: int, branches: int) -> list[tuple[int, int]]:
    """Positions of a sparse matrix shaped like MNA: the last rows have no diagonal entry."""
    nodes = n - branches
    at = {(i, i) for i in range(nodes)}
    for _ in range(3 * nodes):
        i, j = rng.integers(0, nodes, 2)
        at |= {(int(i), int(j)), (int(j), int(i))}
    for b, i in enumerate(rng.choice(nodes, branches, replace=False)):
        at |= {(nodes + b, int(i)), (int(i), nodes + b)}
    return sorted(at)


def test_sparse_lu_matches_dense_and_keeps_its_ordering():
    rng = np.random.default_rng(7)
    for n, branches in ((1, 0), (2, 1), (9, 3), (40, 8), (150, 20)):
        at = random_mna(rng, n, branches)
        rows, cols = np.array(at).T
        runs, dense = [], []
        for k in range(6):
            cplx = k >= 3
            v = rng.normal(size=len(at)) + (1j * rng.normal(size=len(at)) if cplx else 0.0)
            v = v + np.where((rows == cols), 6.0, 0.0)
            A = np.zeros((n, n), dtype=complex)
            A[rows, cols] = v
            b = rng.normal(size=n) + (1j * rng.normal(size=n) if cplx else 0.0)
            runs.append(dict(re=v.real.tolist(), im=v.imag.tolist() if cplx else None, br=b.real.tolist(), bi=b.imag.tolist() if cplx else None))
            dense.append((A, b, cplx))
        for r, (A, b, cplx) in zip(node(SOLVE, dict(n=n, at=at, runs=runs)), dense):
            for got, M in ((r["x"], A), (r["xt"], A.T)):
                x = np.array(got[0]) + 1j * np.array(got[1]) if cplx else np.array(got)
                ref = np.linalg.solve(M, b)
                assert np.max(np.abs(x - ref)) < 1e-9 * np.linalg.cond(M) ** 0.5 * np.max(np.abs(ref))
        assert r["orderings"] <= 2, "the pivot order should be reused between solves"


def test_sparse_lu_orders_again_when_a_pivot_vanishes():
    at = [(0, 0), (0, 1), (1, 0), (1, 1)]
    runs = [dict(re=[4.0, 1.0, 1.0, 3.0], im=None, br=[1.0, 2.0], bi=None), dict(re=[0.0, 1.0, 1.0, 0.0], im=None, br=[1.0, 2.0], bi=None)]
    first, second = node(SOLVE, dict(n=2, at=at, runs=runs))
    assert np.allclose(first["x"], np.linalg.solve([[4.0, 1.0], [1.0, 3.0]], [1.0, 2.0]))
    assert np.allclose(second["x"], [2.0, 1.0])
    assert (first["orderings"], second["orderings"]) == (1, 2)


def test_500_node_mesh_matches_ngspice():
    deck = subprocess.run(["node", "--input-type=module", "-e", "import {mesh} from './tests/mesh_deck.mjs'; process.stdout.write(mesh(500, ['.op', '.ac dec 5 1e3 1e9']))"],
                          text=True, capture_output=True, cwd=str(ospice.HERE), check=True).stdout
    ratio, where = worst(browser_engine(deck), ngspice_oracle.run(deck, vt=ospice.VT_NOM))[0]
    assert ratio < 1.0, where
