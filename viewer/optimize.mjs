// .optimize: size the parts of a deck so that it meets targets. See optimize.py for the syntax and
// the method; this is the same problem with the browser engine and its own bounded L-BFGS.
import {circuit} from './spice.mjs';

const STARTS = 8, DIFF = 1e-5, DIFF_TRAN = 1e-4, MARGIN = 0.05;
const PARTS = 'RCLEFGHVI', TARGETS = ['ac_db', 'ac_phase', 'ugf', 'pm', 'dc', 'tran'], DEG = 180 / Math.PI;

// "pm(v(out))=60 ac_db(v(out), 1k)>-3" as a list. An empty op means no limit, which only .mc allows.
export function parseTargets(card, text, val, norm) {
  const re = /(\w+)\(\s*v\(\s*([^()\s]+)\s*\)\s*(?:,\s*([^()]+?)\s*)?\)(?:\s*([<>]=?|=)\s*([^\s,()]+))?/g;
  const rest = text.replace(re, '').replace(/^[\s,]+|[\s,]+$/g, '');
  if (rest) throw new Error(`${card} cannot read '${rest}'`);
  const targets = [...text.matchAll(re)].map(k => ({kind: k[1].toLowerCase(), node: norm(k[2]), at: k[3] ? val(k[3]) : null, op: k[4]?.[0] ?? '', want: k[5] ? val(k[5]) : null}));
  for (const t of targets) {
    if (!TARGETS.includes(t.kind)) throw new Error(`${card} has no target '${t.kind}'; it knows ${TARGETS.join(', ')}`);
    if ((t.at === null) !== ['ugf', 'pm', 'dc'].includes(t.kind)) throw new Error(`${card} ${t.kind}: ${t.at === null ? 'needs a frequency or time' : 'takes only a node'}`);
    if (t.kind === 'ugf' && t.op && !(t.want > 0)) throw new Error(`${card} ugf: needs a positive frequency`);
  }
  return targets;
}

export function parseOptimize(line, val, norm) {
  const m = line.match(/^\.optimi[sz]e\s+(.*?)\s+targets?\s+(.*)$/i);
  if (!m) throw new Error('.optimize needs parts and targets: .optimize R1(100..100k) target ac_db(v(out), 1k)=0');
  const partRe = /([A-Za-z][\w.#]*)\(\s*([^().]*(?:\.[^().]+)?)\s*\.\.\s*([^()]+?)\s*\)/g;
  const rest = m[1].replace(partRe, '').replace(/^[\s,]+|[\s,]+$/g, '');
  if (rest) throw new Error(`.optimize cannot read '${rest}'`);
  const parts = [...m[1].matchAll(partRe)].map(k => ({name: k[1].toLowerCase(), lo: val(k[2]), hi: val(k[3])})), targets = parseTargets('.optimize', m[2], val, norm);
  for (const p of parts) if (!(p.lo < p.hi)) throw new Error(`.optimize ${p.name}: the range ${p.lo}..${p.hi} is empty`);
  for (const t of targets) if (!t.op) throw new Error(`.optimize ${t.kind}(v(${t.node})): needs =, < or > and a value`);
  return {parts, targets};
}

const label = t => `${t.kind}(v(${t.node})${t.at === null ? '' : `, ${t.at}`})${t.op}${t.want}`;

// (got - want) in units of 1 dB, 5 degrees, 10 % of a frequency or 1 % of a voltage, and its derivative.
function miss(t, got) {
  if (t.kind === 'ugf') return [Math.log(got / t.want) / 0.1, 1 / (0.1 * got)];
  const unit = t.kind === 'ac_db' ? 1 : t.kind === 'ac_phase' || t.kind === 'pm' ? 5 : 0.01 * Math.abs(t.want) || 0.01;
  let d = got - t.want;
  if (t.kind === 'ac_phase') d -= 360 * Math.round(d / 360);
  return [d / unit, 1 / unit];
}

// Squared miss, and its derivative. An inequality costs nothing once it holds with a little to spare.
function penalty(t, got) {
  let [m, dm] = miss(t, got);
  if (t.op !== '=') m = t.op === '<' ? Math.max(0, m + MARGIN) : Math.min(0, m - MARGIN);
  return [m * m, 2 * m * dm];
}

const isMet = (t, got) => { const [m] = miss(t, got); return t.op === '=' ? Math.abs(m) <= 0.1 : t.op === '<' ? m <= 0 : m >= 0; };

// The deck as a function of its parts. u is ln(value), or the fraction of the range if that reaches zero.
export class Problem {
  constructor(deck) {
    const {parts, targets, card = '.optimize'} = deck.optimize;
    this.deck = deck = {...deck, elements: deck.elements.map(e => ({...e, ...(e.extra && {extra: {...e.extra}})}))};
    this.parts = parts; this.targets = targets; this.evals = 0;
    this.ckt = circuit(deck);
    const byName = Object.fromEntries(deck.elements.map(e => [e.name, e]));
    this.slots = parts.map(({name}) => {
      const el = byName[name], cut = name.lastIndexOf('.'), stem = byName[name.slice(0, cut)], field = name.slice(cut + 1);
      if (el && PARTS.includes(el.kind)) return [el, 'VI'.includes(el.kind) ? 'dc' : 'val'];
      if ((field === 'w' || field === 'l') && stem?.kind === 'M') return [stem, field];
      throw new Error(`.optimize: no part '${name}'`);
    });
    this.log = parts.map(p => p.lo > 0);
    this.lo = parts.map((p, k) => this.log[k] ? Math.log(p.lo) : 0);
    this.hi = parts.map((p, k) => this.log[k] ? Math.log(p.hi) : 1);
    this.start = this.slots.map(([el, f], k) => this.toU(k, f === 'w' ? this.ckt.mosSize(el)[0] : f === 'l' ? this.ckt.mosSize(el)[1] : el[f]));
    for (const t of targets) if (!(t.node in this.ckt.nodeIdx)) throw new Error(`${card}: no node '${t.node}'`);
    const ac = deck.analyses.find(a => a.kind === 'ac');
    this.span = ac ? [ac.args[2], ac.args[3]] : [1, 1e10];              // where ugf and pm look
    this.tran = deck.analyses.find(a => a.kind === 'tran')?.args;
    const timed = targets.filter(t => t.kind === 'tran');
    if (timed.length) {
      if (!this.tran || timed.some(t => !(t.at >= 0 && t.at <= this.tran[1]))) throw new Error(`${card} tran: needs a .tran that covers the time`);
      this.fixed = circuit({...deck, options: {...deck.options, step: 'fixed'}});
    }
  }

  toU(k, v) { const p = this.parts[k]; v = Math.min(p.hi, Math.max(p.lo, v)); return this.log[k] ? Math.log(v) : (v - p.lo) / (p.hi - p.lo); }
  value(k, u) { const p = this.parts[k]; return this.log[k] ? Math.exp(u) : p.lo + u * (p.hi - p.lo); }
  set(k, v) {
    const [el, f] = this.slots[k];
    if (f === 'w' || f === 'l') el.extra[f] = v; else el[f] = v;
    this.ckt.reset(); this.fixed?.reset();
  }

  // G + j 2 pi f C, factored; and the response to the deck's .ac sources.
  respond(m, f) { return this.ckt.lu.factor(m.G, m.C.map(c => 2 * Math.PI * f * c)).solve(m.br, m.bi); }

  // Where the gain first falls through 1, and the phase margin there.
  crossing(m, node) {
    const i = this.ckt.nodeIdx[node], at = f => { const [r, j] = this.respond(m, f); return [Math.hypot(r[i], j[i]), Math.atan2(j[i], r[i]) * DEG]; };
    const [f0, f1] = this.span, n = Math.max(2, Math.ceil(20 * Math.log10(f1 / f0)));
    let first = null, phase = 0, before = null;
    for (let k = 0; k <= n; k++) {
      const lf = Math.log(f0) + (k / n) * Math.log(f1 / f0), [mag, ph] = at(Math.exp(lf));
      if (first === null) first = phase = ph;
      if (before && before.mag >= 1 && mag < 1) {
        let lo = before.lf, hi = lf;
        for (let it = 0; it < 60; it++) { const mid = 0.5 * (lo + hi); if (mid === lo || mid === hi) break; if (at(Math.exp(mid))[0] >= 1) lo = mid; else hi = mid; }
        const p = at(Math.exp(lo))[1];
        phase += p - phase - 360 * Math.round((p - phase) / 360);
        return [Math.exp(lo), 180 + phase - 180 * Math.round(first / 180)];     // an inverting amplifier starts at 180
      }
      phase += ph - phase - 360 * Math.round((ph - phase) / 360);
      before = {lf, mag};
    }
    throw new Error(`the gain at v(${node}) never falls through 1`);
  }

  // Every target's value, and with grad its derivative by u (one row per target).
  measure(u, grad = false, search = false) {
    this.evals++;
    const {ckt, parts, targets} = this, {nodeIdx, dim, lu} = ckt, n = parts.length;
    const vals = Array.from(u, (x, k) => this.value(k, x));
    vals.forEach((v, k) => this.set(k, v));
    const x0 = ckt.solveNR().x, matrices = x => { const G = ckt.evalFJ(x).J.values(), {Cac, br, bi} = ckt.buildAcReactive(x); return {G, C: Cac, br, bi}; };
    const base = matrices(x0), moves = [];
    if (grad && targets.some(t => t.kind !== 'tran')) for (let k = 0; k < n; k++) {
      const near = [1, -1].map(s => this.value(k, u[k] + s * DIFF));
      const f = near.map(v => { this.set(k, v); return Float64Array.from(ckt.evalFJ(x0).f); });
      const dx = lu.factor(base.G).solve(f[0].map((a, i) => -(a - f[1][i]) / (2 * DIFF)));
      const [p, m] = near.map((v, j) => { this.set(k, v); return matrices(x0.map((a, i) => a + (j ? -1 : 1) * DIFF * dx[i])); });
      this.set(k, vals[k]);
      const diff = (a, b) => Float64Array.from({length: Math.max(a.length, b.length)}, (_, i) => ((a[i] ?? 0) - (b[i] ?? 0)) / (2 * DIFF));
      moves.push({dx, dG: diff(p.G, m.G), dC: diff(p.C, m.C)});
    }
    const {row, col} = lu.pattern;
    let runs = null;
    const got = [], dgot = [];
    for (const t of targets) {
      const i = nodeIdx[t.node];
      if (t.kind === 'dc') { got.push(x0[i]); dgot.push(moves.map(m => m.dx[i])); continue; }
      if (t.kind === 'tran') {
        runs ??= this.transients(u, vals, grad, search);
        const at = r => { const w = t.at / r.time[1], k = Math.min(r.time.length - 2, Math.floor(w)), v = r.traces[`v(${t.node})`]; return v[k] + (w - k) * (v[k + 1] - v[k]); };
        got.push(at(runs[0])); dgot.push(grad ? vals.map((_, k) => (at(runs[1 + 2 * k]) - at(runs[2 + 2 * k])) / (2 * DIFF_TRAN)) : []);
        continue;
      }
      const cross = t.kind === 'ugf' || t.kind === 'pm', [f, pm] = cross ? this.crossing(base, t.node) : [t.at, 0], w = 2 * Math.PI * f;
      const [xr, xi] = this.respond(base, f), hr = xr[i], hi = xi[i], h2 = hr * hr + hi * hi;
      if (!(h2 > 0)) throw new Error(`no signal at v(${t.node})`);
      got.push({ac_db: 10 * Math.log10(h2), ac_phase: Math.atan2(hi, hr) * DEG, ugf: f, pm}[t.kind]);
      if (!grad) { dgot.push([]); continue; }
      const e = new Float64Array(dim); e[i] = 1;
      const [lr, li] = lu.solve(e, null, true);
      // -(lambda . (dG + j w dC) x) / H: the change of ln H
      const dln = (dG, dC) => {
        let sr = 0, si = 0;
        for (let s = 0; s < row.length; s++) {
          const g = dG?.[s] ?? 0, c = w * (dC[s] ?? 0);
          if (g === 0 && c === 0) continue;
          const a = lr[row[s]], b = li[row[s]], p = xr[col[s]], q = xi[col[s]], re = a * p - b * q, im = a * q + b * p;
          sr += re * g - im * c; si += re * c + im * g;
        }
        return [-(sr * hr + si * hi) / h2, -(si * hr - sr * hi) / h2];
      };
      const slope = cross ? dln(null, base.C) : null;                   // by ln f
      dgot.push(moves.map(m => {
        const [re, im] = dln(m.dG, m.dC);
        if (!cross) return t.kind === 'ac_db' ? (20 / Math.LN10) * re : im * DEG;
        const dlnf = -re / slope[0];                                    // |H| stays 1
        return t.kind === 'ugf' ? f * dlnf : (im + slope[1] * dlnf) * DEG;
      }));
    }
    return [got, dgot];
  }

  transients(u, vals, grad, search) {
    const ckt = grad || search ? this.fixed : this.ckt, runs = [ckt.runTran(...this.tran)];
    if (grad) vals.forEach((v, k) => {
      for (const s of [1, -1]) { this.set(k, this.value(k, u[k] + s * DIFF_TRAN)); runs.push(ckt.runTran(...this.tran)); }
      this.set(k, v);
    });
    return runs;
  }

  cost(u) {
    let got, dgot;
    try { [got, dgot] = this.measure(u, true, true); }
    catch { return [Infinity, new Float64Array(u.length)]; }            // no operating point, or no crossing
    const g = new Float64Array(u.length);
    let sum = 0;
    this.targets.forEach((t, i) => { const [p, dp] = penalty(t, got[i]); sum += p; for (let k = 0; k < g.length; k++) g[k] += dp * dgot[i][k]; });
    return [sum, g];
  }
}

// Minimise fg(x) -> [f, gradient] inside lo..hi. L-BFGS on the variables that are free to move, with a
// backtracking search along the path that stops at the bounds.
export function lbfgsb(fg, x, lo, hi, {maxIter = 500, memory = 20, onStep = null} = {}) {
  const n = x.length, clip = v => v.map((a, i) => Math.min(hi[i], Math.max(lo[i], a)));
  x = clip(Float64Array.from(x));
  let [f, g] = fg(x), pairs = [], stale = 0;
  for (let it = 0; it < maxIter && Number.isFinite(f); it++) {
    const free = Array.from(x, (a, i) => !(a <= lo[i] && g[i] > 0) && !(a >= hi[i] && g[i] < 0));
    const dot = (a, b) => { let s = 0; for (let i = 0; i < n; i++) if (free[i]) s += a[i] * b[i]; return s; };
    const size = Math.sqrt(dot(g, g));
    if (size < 1e-9 || f < 1e-14) break;
    const q = Float64Array.from(g, (a, i) => free[i] ? a : 0), used = pairs.filter(({s, y}) => dot(s, y) > 1e-10 * Math.sqrt(dot(s, s) * dot(y, y))), alpha = [];
    for (let k = used.length - 1; k >= 0; k--) { const {s, y} = used[k]; alpha[k] = dot(s, q) / dot(s, y); for (let i = 0; i < n; i++) if (free[i]) q[i] -= alpha[k] * y[i]; }
    const last = used[used.length - 1], scale = last ? dot(last.s, last.y) / dot(last.y, last.y) : Math.min(1, 1 / size);
    for (let i = 0; i < n; i++) q[i] *= scale;
    used.forEach(({s, y}, k) => { const b = alpha[k] - dot(y, q) / dot(s, y); for (let i = 0; i < n; i++) if (free[i]) q[i] += b * s[i]; });
    let next = null;
    for (let t = 1, tries = 0; tries < 40; tries++) {
      const xt = clip(x.map((a, i) => a - t * q[i]));
      let slope = 0;
      for (let i = 0; i < n; i++) slope += g[i] * (xt[i] - x[i]);
      if (!(slope < 0)) break;
      const [ft, gt] = fg(xt);
      if (ft <= f + 1e-4 * slope) { next = [xt, ft, gt]; break; }
      t *= Number.isFinite(ft) ? Math.min(0.5, Math.max(0.1, -slope / (2 * (ft - f - slope)))) : 0.25;
    }
    if (!next) { if (!pairs.length) break; pairs = []; continue; }      // try once more, straight downhill
    const [xt, ft, gt] = next;
    pairs = [...pairs.slice(1 - memory), {s: xt.map((a, i) => a - x[i]), y: gt.map((a, i) => a - g[i])}];
    stale = f - ft <= 1e-13 * Math.max(f, ft, 1) ? stale + 1 : 0;
    x = xt; f = ft; g = gt;
    onStep?.(f);
    if (stale >= 3) break;
  }
  return {x, f};
}

const halton = (i, base) => { let f = 1, r = 0; for (; i; i = Math.floor(i / base)) { f /= base; r += f * (i % base); } return r; };
const primes = n => { const out = []; for (let c = 2; out.length < n; c++) if (out.every(p => c % p)) out.push(c); return out; };

// The deck with its parts sized, and what came of it. The parts are rounded to six digits first.
export function optimize(deck, onStep = null) {
  const prob = new Problem(deck), {parts, targets, lo, hi} = prob, bases = primes(parts.length);
  let best = null;
  for (let s = 0; s < STARTS; s++) {
    const u0 = s === 0 ? prob.start : lo.map((a, k) => a + (hi[k] - a) * halton(s, bases[k]));
    const {x} = lbfgsb(u => prob.cost(u), u0, lo, hi, {onStep: onStep && (f => onStep({start: s + 1, cost: f, evaluations: prob.evals}))});
    const vals = parts.map((p, k) => Math.min(p.hi, Math.max(p.lo, Number(prob.value(k, x[k]).toPrecision(6)))));
    let got;
    try { [got] = prob.measure(vals.map((v, k) => prob.toU(k, v))); } catch { continue; }
    const met = targets.map((t, i) => isMet(t, got[i])), hits = met.filter(Boolean).length, cost = targets.reduce((a, t, i) => a + penalty(t, got[i])[0], 0);
    if (!best || hits > best.hits || (hits === best.hits && cost < best.cost)) best = {hits, cost, vals, got, met, starts: s + 1};
    if (hits === targets.length) break;
  }
  if (!best) throw new Error('.optimize: the circuit could not be solved at any starting point');
  best.vals.forEach((v, k) => prob.set(k, v));
  return {deck: prob.deck, result: {
    kind: 'optimize', values: Object.fromEntries(parts.map((p, k) => [p.name, best.vals[k]])), met: best.met.every(Boolean), starts: best.starts, evaluations: prob.evals,
    targets: targets.map((t, i) => ({target: label(t), got: best.got[i], met: best.met[i]})),
  }};
}
