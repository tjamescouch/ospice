// Sparse LU for the MNA matrices: one Markowitz ordering, replayed for every Newton step and
// frequency point that shares the sparsity pattern.

const PIVOT_ORDER = 1e-3;    // an ordering pivot is at least this fraction of its column
const PIVOT_DIAGONAL = 0.1; // a diagonal one this large is taken without looking further: it keeps a symmetric pattern symmetric, so less fills in
const PIVOT_REPLAY = 1e-7;   // a replayed one may shrink to this before the matrix is ordered again
const TINY = 1e-30;          // stands in for the pivot of a singular column

// The positions that have ever been stamped. Values live in Accumulators, so J and C share one pattern.
export class Pattern {
  constructor(n) { this.n = n; this.slot = new Map(); this.row = []; this.col = []; }
  at(r, c) {
    const key = r * this.n + c;
    let s = this.slot.get(key);
    if (s === undefined) { s = this.row.length; this.slot.set(key, s); this.row.push(r); this.col.push(c); }
    return s;
  }
}

export class Accumulator {
  constructor(pattern) { this.pattern = pattern; this.v = new Float64Array(64); this.keys = []; this.slots = []; this.p = 0; }
  clear() { this.v.fill(0); this.p = 0; return this; }
  add(r, c, x) {
    // Stamps arrive in nearly the same order every time, so the last pass usually knows the slot.
    const key = r * this.pattern.n + c, p = this.p++;
    let s = this.slots[p];
    if (this.keys[p] !== key) { s = this.pattern.at(r, c); this.keys[p] = key; this.slots[p] = s; }
    if (s >= this.v.length) { const v = new Float64Array(2 * s); v.set(this.v); this.v = v; }
    this.v[s] += x;
  }
  values() { const v = new Float64Array(this.pattern.row.length); v.set(this.v.subarray(0, v.length)); return v; }
}

const padded = (v, m) => { if (v.length >= m) return v; const out = new Float64Array(m); out.set(v); return out; };

export class SparseLU {
  constructor(pattern) { this.pattern = pattern; this.n = pattern.n; this.plan = null; this.orderings = 0; }

  // Factor the matrix with values vr + j vi (vi null for a real one).
  factor(vr, vi = null) {
    const m = this.pattern.row.length;
    this.singular = -1;                                // the column of the first unknown that the equations leave open
    vr = padded(vr, m); if (vi) vi = padded(vi, m);
    if (this.plan?.m === m && this.#replay(vr, vi, PIVOT_REPLAY)) return this;
    this.#order(vr, vi);
    this.#replay(vr, vi, 0);
    return this;
  }

  // Choose pivots by Markowitz count among entries that are not small, and record the fill.
  #order(vr, vi) {
    const n = this.n, {row, col} = this.pattern, m = row.length;
    this.orderings++;
    // Row r holds slots rowSlot[r] of (re, im) at columns rowCol[r]; column c has the same entries at rows colRow[c].
    let re = new Float64Array(4 * m + 64), im = new Float64Array(4 * m + 64), used = m;
    re.set(vr.subarray(0, m)); if (vi) im.set(vi.subarray(0, m));
    const fresh = () => {
      if (used === re.length) { const a = new Float64Array(2 * used), b = new Float64Array(2 * used); a.set(re); b.set(im); re = a; im = b; }
      return used++;
    };
    const lists = () => Array.from({length: n}, () => []), rowCol = lists(), rowSlot = lists(), colRow = lists(), colSlot = lists(), size = new Int32Array(n);
    const enter = (r, c, e) => { rowCol[r].push(c); rowSlot[r].push(e); colRow[c].push(r); colSlot[c].push(e); };
    const drop = (keys, slots, k) => {
      let i = keys.indexOf(k);
      for (const end = keys.length - 1; i < end; i++) { keys[i] = keys[i + 1]; slots[i] = slots[i + 1]; }
      keys.pop(); slots.pop();
    };
    for (let s = 0; s < m; s++) enter(row[s], col[s], s);
    const rowAt = new Int32Array(n).fill(-1), colAt = new Int32Array(n).fill(-1), prow = new Int32Array(n), pcol = new Int32Array(n);
    for (let c = 0; c < n; c++) size[c] = colRow[c].length;
    const lower = [], upper = [], near = new Int32Array(4), few = new Int32Array(4), where = new Int32Array(n), NONE = 1 << 30;
    let bestR = -1, bestC = -1, bestRel = 0, least = Infinity;
    const consider = c => {
      const at = colRow[c], slots = colSlot[c];
      let big = 0;
      for (let i = 0; i < at.length; i++) { const e = slots[i], a = Math.abs(re[e]) + Math.abs(im[e]); if (a > big) big = a; }
      if (!(big > 0)) return;
      const take = (i, enough) => {
        const e = slots[i], rel = (Math.abs(re[e]) + Math.abs(im[e])) / big;
        if (rel < enough) return false;
        const cost = (size[c] - 1) * (rowCol[at[i]].length - 1);
        if (cost < least || (cost === least && rel > bestRel)) { least = cost; bestR = at[i]; bestC = c; bestRel = rel; }
        return true;
      };
      const diagonal = at.indexOf(c);
      if (diagonal >= 0 && take(diagonal, PIVOT_DIAGONAL)) return;
      for (let i = 0; i < at.length; i++) take(i, PIVOT_ORDER);
    };
    for (let k = 0; k < n; k++) {
      // Look at the four emptiest columns; more rarely finds a better pivot.
      bestR = -1; least = Infinity;
      few.fill(NONE);
      for (let i = 0; i < n; i++) {
        const s = size[i];
        if (s >= few[3]) continue;
        let t = 3;
        for (; t > 0 && s < few[t - 1]; t--) { few[t] = few[t - 1]; near[t] = near[t - 1]; }
        few[t] = s; near[t] = i;
      }
      for (let t = 0; t < 4 && few[t] < NONE; t++) {
        consider(near[t]);
        if (least <= (few[t] - 1) * (few[t] - 1)) break;
      }
      if (bestR < 0) for (let c = 0; c < n && bestR < 0; c++) if (colAt[c] < 0) consider(c);
      if (bestR < 0) {                                // singular: pair up what is left
        bestR = rowAt.indexOf(-1); bestC = colAt.indexOf(-1);
        if (!rowCol[bestR].includes(bestC)) { const e = fresh(); re[e] = im[e] = 0; enter(bestR, bestC, e); }
      }
      const pr = bestR, pc = bestC, ucol = rowCol[pr], uval = rowSlot[pr], pe = uval[ucol.indexOf(pc)], da = re[pe], db = im[pe], den = da * da + db * db || TINY;
      rowAt[pr] = k; colAt[pc] = k; prow[k] = pr; pcol[k] = pc;
      drop(ucol, uval, pc); drop(colRow[pc], colSlot[pc], pr);
      const below = colRow[pc], slots = colSlot[pc];
      lower.push(below); upper.push(ucol);
      for (const c of ucol) { drop(colRow[c], colSlot[c], pr); size[c]--; }
      for (let t = 0; t < below.length; t++) {
        const r = below[t], x = slots[t], fa = (re[x] * da + im[x] * db) / den, fb = (im[x] * da - re[x] * db) / den;
        const cols = rowCol[r], vals = rowSlot[r];
        drop(cols, vals, pc);
        for (let i = 0; i < cols.length; i++) where[cols[i]] = vals[i] + 1;
        for (let i = 0; i < ucol.length; i++) {
          const c = ucol[i], u = uval[i];
          let e = where[c] - 1;
          if (e < 0) { e = fresh(); re[e] = im[e] = 0; enter(r, c, e); size[c]++; }
          re[e] -= fa * re[u] - fb * im[u]; im[e] -= fa * im[u] + fb * re[u];
        }
        for (let i = 0; i < cols.length; i++) where[cols[i]] = 0;
      }
      size[pc] = NONE;
    }
    // The same factors as compressed columns, in pivot order.
    const count = lists => lists.reduce((a, l) => a + l.length, 0);
    const Lp = new Int32Array(n + 1), Li = new Int32Array(count(lower)), Up = new Int32Array(n + 1), Ui = new Int32Array(count(upper));
    for (let k = 0, at = 0; k < n; k++) { for (const r of lower[k]) Li[at++] = rowAt[r]; Lp[k + 1] = at; }
    const ucols = Array.from({length: n}, () => []);
    for (let k = 0; k < n; k++) for (const c of upper[k]) ucols[colAt[c]].push(k);
    for (let k = 0, at = 0; k < n; k++) { for (const i of ucols[k]) Ui[at++] = i; Up[k + 1] = at; }
    const acols = Array.from({length: n}, () => []);
    for (let s = 0; s < m; s++) acols[colAt[col[s]]].push(s);
    const Ap = new Int32Array(n + 1), As = new Int32Array(m), Ar = new Int32Array(m);
    for (let k = 0, at = 0; k < n; k++) { for (const s of acols[k]) { As[at] = s; Ar[at++] = rowAt[row[s]]; } Ap[k + 1] = at; }
    const z = l => new Float64Array(l);
    this.plan = {m, prow, pcol, Lp, Li, Up, Ui, Ap, As, Ar,
                 Lr: z(Li.length), Lm: z(Li.length), Ur: z(Ui.length), Um: z(Ui.length), Dr: z(n), Dm: z(n), wr: z(n), wm: z(n)};
  }

  // Left-looking numeric factorization on the recorded pattern. False if a pivot has become too small.
  // The real and complex loops are apart because this is where the time goes.
  #replay(vr, vi, limit) { this.complex = !!vi; return vi ? this.#replayComplex(vr, vi, limit) : this.#replayReal(vr, limit); }

  #replayReal(vr, limit) {
    const n = this.n, {Lp, Li, Up, Ui, Ap, As, Ar, Lr, Ur, Dr, wr} = this.plan;
    for (let j = 0; j < n; j++) {
      const u0 = Up[j], u1 = Up[j + 1], l0 = Lp[j], l1 = Lp[j + 1];
      for (let p = Ap[j], end = Ap[j + 1]; p < end; p++) wr[Ar[p]] = vr[As[p]];
      for (let p = u0; p < u1; p++) {
        const k = Ui[p], x = wr[k];
        wr[k] = 0; Ur[p] = x;
        if (x !== 0) for (let q = Lp[k], end = Lp[k + 1]; q < end; q++) wr[Li[q]] -= Lr[q] * x;
      }
      let d = wr[j], big = 0;
      wr[j] = 0;
      for (let p = l0; p < l1; p++) { const a = Math.abs(wr[Li[p]]); if (a > big) big = a; }
      const mag = Math.abs(d);
      if (limit > 0 && !(mag > limit * big && mag > 0)) { wr.fill(0); return false; }
      if (!(mag > 0)) { d = TINY; if (this.singular < 0) this.singular = this.plan.pcol[j]; }
      Dr[j] = d;
      for (let p = l0; p < l1; p++) { const i = Li[p]; Lr[p] = wr[i] / d; wr[i] = 0; }
    }
    return true;
  }

  #replayComplex(vr, vi, limit) {
    const n = this.n, {Lp, Li, Up, Ui, Ap, As, Ar, Lr, Lm, Ur, Um, Dr, Dm, wr, wm} = this.plan;
    for (let j = 0; j < n; j++) {
      const u0 = Up[j], u1 = Up[j + 1], l0 = Lp[j], l1 = Lp[j + 1];
      for (let p = Ap[j], end = Ap[j + 1]; p < end; p++) { const i = Ar[p], s = As[p]; wr[i] = vr[s]; wm[i] = vi[s]; }
      for (let p = u0; p < u1; p++) {
        const k = Ui[p], x = wr[k], y = wm[k];
        wr[k] = 0; wm[k] = 0; Ur[p] = x; Um[p] = y;
        if (x !== 0 || y !== 0) for (let q = Lp[k], end = Lp[k + 1]; q < end; q++) {
          const i = Li[q], a = Lr[q], b = Lm[q];
          wr[i] -= a * x - b * y; wm[i] -= a * y + b * x;
        }
      }
      let c = wr[j], d = wm[j], big = 0;
      wr[j] = 0; wm[j] = 0;
      for (let p = l0; p < l1; p++) { const i = Li[p], a = Math.abs(wr[i]) + Math.abs(wm[i]); if (a > big) big = a; }
      const mag = Math.abs(c) + Math.abs(d);
      if (limit > 0 && !(mag > limit * big && mag > 0)) { wr.fill(0); wm.fill(0); return false; }
      if (!(mag > 0)) { c = TINY; if (this.singular < 0) this.singular = this.plan.pcol[j]; }
      Dr[j] = c; Dm[j] = d;
      const den = c * c + d * d || TINY;
      for (let p = l0; p < l1; p++) { const i = Li[p], a = wr[i], b = wm[i]; Lr[p] = (a * c + b * d) / den; Lm[p] = (b * c - a * d) / den; wr[i] = 0; wm[i] = 0; }
    }
    return true;
  }

  // Solve A x = b, or A^T x = b. Real: returns x. Complex: returns [re, im].
  solve(br, bi = null, transpose = false) {
    const n = this.n, {prow, pcol, Lp, Li, Up, Ui, Lr, Lm, Ur, Um, Dr, Dm} = this.plan, z = this.complex;
    const xr = new Float64Array(n), xm = new Float64Array(n), from = transpose ? pcol : prow, to = transpose ? prow : pcol;
    for (let k = 0; k < n; k++) { xr[k] = br[from[k]]; if (z && bi) xm[k] = bi[from[k]]; }
    const divide = k => {
      if (!z) { xr[k] /= Dr[k]; return; }
      const a = xr[k], b = xm[k], den = Dr[k] * Dr[k] + Dm[k] * Dm[k] || TINY;
      xr[k] = (a * Dr[k] + b * Dm[k]) / den; xm[k] = (b * Dr[k] - a * Dm[k]) / den;
    };
    const spread = (k, p0, p1, I, R, M) => {         // x[I] -= column * x[k]
      const a = xr[k], b = xm[k];
      if (z) for (let p = p0; p < p1; p++) { xr[I[p]] -= R[p] * a - M[p] * b; xm[I[p]] -= R[p] * b + M[p] * a; }
      else if (a !== 0) for (let p = p0; p < p1; p++) xr[I[p]] -= R[p] * a;
    };
    const gather = (k, p0, p1, I, R, M) => {         // x[k] -= column . x[I]
      let a = xr[k], b = xm[k];
      if (z) for (let p = p0; p < p1; p++) { a -= R[p] * xr[I[p]] - M[p] * xm[I[p]]; b -= R[p] * xm[I[p]] + M[p] * xr[I[p]]; }
      else for (let p = p0; p < p1; p++) a -= R[p] * xr[I[p]];
      xr[k] = a; xm[k] = b;
    };
    if (!transpose) {
      for (let k = 0; k < n; k++) spread(k, Lp[k], Lp[k + 1], Li, Lr, Lm);
      for (let k = n - 1; k >= 0; k--) { divide(k); spread(k, Up[k], Up[k + 1], Ui, Ur, Um); }
    } else {
      for (let k = 0; k < n; k++) { gather(k, Up[k], Up[k + 1], Ui, Ur, Um); divide(k); }
      for (let k = n - 1; k >= 0; k--) gather(k, Lp[k], Lp[k + 1], Li, Lr, Lm);
    }
    const or = new Float64Array(n), om = new Float64Array(n);
    for (let k = 0; k < n; k++) { or[to[k]] = xr[k]; om[to[k]] = xm[k]; }
    return z ? [or, om] : or;
  }
}
