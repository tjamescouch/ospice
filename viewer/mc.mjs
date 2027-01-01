// .mc: many copies of a deck with parts drawn at random, and how many of them meet the limits.
//
//   .mc 4096 R*(5%) C1(10%) M1.VTO(5m gauss) NM.KP(10%) seed=3
//   + target pm(v(out))>60 ac_db(v(out), 1k)>-3 dc(v(out))
//
// A part is an element (R C L E F G H, or the DC value of V I), a MOSFET's .W or .L, a parameter of one
// device's model (M1.VTO), or a model by name (NM.VTO), which moves all its devices together. * matches
// any letters, and each match is drawn on its own. "5%" is uniform within +-5 %; "5% gauss" has a standard
// deviation of 5 %; without the % the number is in the part's own unit. Targets are those of .optimize; one
// without a limit is only measured. See mckernel.mjs for how WebGPU solves them.
import {circuit} from './spice.mjs';
import {SparseLU} from './sparse.mjs';
import {Problem} from './optimize.mjs';
import {kernel, layout, PARAMS, KINDS, STEP} from './mckernel.mjs';

const LINEAR = 'RCLEFGHVIK', DEG = 180 / Math.PI, TRIALS = 4096, MAX_TRIALS = 65536;
const DOUBLE_LIMIT = 256;                                 // most trials handed to the double-precision engine
const FREQS = 32;                                         // frequencies per dispatch
const TERMINAL_R = ['rc', 'rb', 're', 'rs', 'rd', 'rsh'];

export function parseMc(line, val, parseTargets) {
  const m = line.match(/^\.mc\b\s*(.*?)(?:\s+targets?\s+(.*))?$/i), mc = {trials: TRIALS, seed: 1, parts: [], targets: m[2] ? parseTargets('.mc', m[2]) : []};
  let rest = m[1].replace(/([A-Za-z*][\w.#*]*)\(\s*([^()\s%]+)\s*(%?)\s*(gauss|uniform)?\s*\)/gi, (_, name, tol, pct, dist) => {
    mc.parts.push({name: name.toLowerCase(), tol: val(tol) * (pct ? 0.01 : 1), relative: !!pct, gauss: /gauss/i.test(dist ?? '')});
    return '';
  });
  rest = rest.replace(/\bseed\s*=\s*(\S+)/i, (_, s) => { mc.seed = Math.round(val(s)); return ''; });
  rest = rest.replace(/^\s*(\d\S*)/, (_, n) => { mc.trials = Math.round(val(n)); return ''; }).replace(/[\s,]+/g, ' ').trim();
  if (rest) throw new Error(`.mc cannot read '${rest}'`);
  if (!(mc.trials >= 1 && mc.trials <= MAX_TRIALS)) throw new Error(`.mc runs 1 to ${MAX_TRIALS} trials`);
  for (const p of mc.parts) if (!(p.tol > 0) || (p.relative && !p.gauss && p.tol >= 1)) throw new Error(`.mc ${p.name}: a tolerance is above 0, and below 100 % if uniform`);
  for (const t of mc.targets) if (t.op === '=') throw new Error('.mc targets take < or >, or no limit');
  return mc;
}

// What to do with a deck that has no .mc line: every R, C and L within 5 %, and one plain measurement.
export function defaultMc(deck) {
  const node = deck.elements.some(e => e.nodes.includes('out')) ? 'out' : deck.elements.flatMap(e => e.nodes).filter(n => n !== '0').pop();
  const last = [...deck.analyses].reverse().find(a => a.kind === 'ac' || a.kind === 'tran');
  const target = last?.kind === 'ac' ? {kind: 'ac_db', at: Math.sqrt(last.args[2] * last.args[3])} : last ? {kind: 'tran', at: last.args[1]} : {kind: 'dc', at: null};
  const parts = [...'rcl'].filter(k => deck.elements.some(e => e.kind.toLowerCase() === k)).map(k => ({name: `${k}*`, tol: 0.05, relative: true, gauss: false}));
  return {trials: TRIALS, seed: 1, parts, targets: [{...target, node, op: '', want: null}]};
}

// Uniform numbers in 0..1 that depend only on the seed (mulberry32).
function stream(seed) {
  let a = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b) >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

export const describe = t => `${t.kind}(v(${t.node})${t.at === null ? '' : `, ${t.at}`})${t.op}${t.op ? t.want : ''}`;
export const passes = (t, got) => Number.isFinite(got) && (!t.op || (t.op === '<' ? got <= t.want : got >= t.want));

// The deck with its parts drawn: set(m) makes it trial m, set(-1) the nominal circuit.
export class Trials {
  constructor(source) {
    const mc = source.mc ?? defaultMc(source);
    const deck = {...source, models: Object.fromEntries(Object.entries(source.models).map(([k, v]) => [k, {...v, params: {...v.params}}]))};
    this.mc = mc; this.count = mc.trials; this.targets = mc.targets;
    this.prob = new Problem({...deck, optimize: {parts: [], targets: mc.targets, card: '.mc'}});
    this.deck = this.prob.deck; this.ckt = this.prob.ckt;
    this.linear = circuit({...this.deck}, undefined, {only: LINEAR});
    this.parts = mc.parts.flatMap(p => this.#find(p).map(slot => ({...p, ...slot})));
    if (!this.parts.length) throw new Error('.mc has nothing to vary');
    const seen = new Set();
    for (const p of this.parts) { if (seen.has(p.label)) throw new Error(`.mc varies ${p.label} twice`); seen.add(p.label); }
    this.parts.forEach((p, k) => { p.values = this.#draw(p, stream(mc.seed * 7919 + k)); });
  }

  #find({name}) {
    const {elements, models} = this.deck, like = s => new RegExp(`^${s.replace(/[.#]/g, '\\$&').replace(/\*/g, '.*')}$`);
    const cut = name.lastIndexOf('.'), stem = name.slice(0, cut), field = name.slice(cut + 1), out = [];
    for (const el of elements) if ('RCLEFGHVI'.includes(el.kind) && like(name).test(el.name)) {
      const f = 'VI'.includes(el.kind) ? 'dc' : 'val';
      if (f === 'dc' && el.wave) throw new Error(`.mc ${el.name}: only a source with a plain DC value can vary`);
      out.push({label: el.name, nominal: el[f], put: v => { el[f] = v; }});
    }
    if (out.length || cut < 0) { if (out.length) return out; throw new Error(`.mc: no part '${name}'`); }
    if (TERMINAL_R.includes(field)) throw new Error(`.mc ${name}: terminal resistances cannot vary`);
    const parameter = (label, params) => {
      if (!(field in params)) throw new Error(`.mc ${label}: its model does not give ${field.toUpperCase()}`);
      return {label, nominal: params[field], put: v => { params[field] = v; }};
    };
    for (const el of elements) if ('DMJQ'.includes(el.kind) && like(stem).test(el.name)) {
      if (el.kind === 'M' && (field === 'w' || field === 'l')) {
        out.push({label: `${el.name}.${field}`, nominal: this.ckt.mosSize(el)[field === 'w' ? 0 : 1], put: v => { el.extra[field] = v; }});
        continue;
      }
      // A model of its own, so that the others keep theirs.
      const own = `${el.model}@${el.name}`;
      if (el.model.endsWith(`@${el.name}`)) { out.push(parameter(`${el.name}.${field}`, models[el.model].params)); continue; }
      if (!models[el.model]) throw new Error(`.mc ${el.name}: it has no .model`);
      models[own] = {...models[el.model], params: {...models[el.model].params}};
      for (const c of [this.ckt, this.linear]) for (const e of c.deck.elements) if (e.name === el.name) e.model = own;
      el.model = own;
      out.push(parameter(`${el.name}.${field}`, models[own].params));
    }
    if (!out.length) for (const [k, model] of Object.entries(models)) if (!k.includes('@') && like(stem).test(k)) out.push(parameter(`${k}.${field}`, model.params));
    if (!out.length) throw new Error(`.mc: no part '${name}'`);
    return out;
  }

  // A draw that would flip the sign of a part is made again.
  #draw(p, random) {
    const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
    return Float64Array.from({length: this.count}, () => {
      for (let tries = 0; tries < 100; tries++) {
        const z = p.gauss ? normal() : 2 * random() - 1, v = p.relative ? p.nominal * (1 + p.tol * z) : p.nominal + p.tol * z;
        if (!p.relative || v * p.nominal > 0 || p.nominal === 0) return v;
      }
      throw new Error(`.mc ${p.label}: the tolerance is too wide`);
    });
  }

  set(m) { for (const p of this.parts) p.put(m < 0 ? p.nominal : p.values[m]); this.ckt.reset(); this.linear.reset(); }

  // Every target of trial m from the double-precision engine. NaN if it has no answer.
  measure(m) {
    this.set(m);
    const timed = this.targets.filter(t => t.kind === 'tran');
    let runs = null;
    try { if (timed.length) { const record = []; this.ckt.runTran(...this.prob.tran, {record, stops: timed.map(t => t.at)}); runs = record; } } catch { runs = null; }
    const got = this.targets.map(t => {
      try {
        if (t.kind === 'tran') return runs ? at(runs, t.at).x[this.ckt.nodeIdx[t.node]] : NaN;
        this.prob.targets = [t];
        return this.prob.measure([])[0][0];
      } catch { return NaN; }
    });
    this.prob.targets = this.targets;
    return got;
  }
}

const at = (record, t) => record.reduce((a, s) => (Math.abs(s.t - t) < Math.abs(a.t - t) ? s : a));

// A device's parameters, in the order that mckernel.mjs reads them.
function deviceParams(ckt, el) {
  const out = new Float64Array(PARAMS[el.kind]);
  if (el.kind === 'D') { const d = ckt.diodeParams(el); out.set([...d.junction, ...d.rest, d.charged ? 1 : 0]); }
  else if (el.kind === 'M') {
    const m = ckt.mosParams(el);
    out.set([m.pol, m.ekv ? 1 : 0, m.cgs, m.cgd, m.cgb, 0, 0, m.charge ? 1 : 0]); out.set(m.channel, 8); out.set(m.charge ?? [], 16); out.set(m.bulk[0], 22); out.set(m.bulk[1], 29);
  } else if (el.kind === 'J') {
    const {pol, channel, gate: [Is, ut, cgs, cgd, pb]} = ckt.jfetParams(el);
    out.set([pol, ...channel, Is, cgs, cgd, pb, ut]);
  } else {
    const m = ckt.bjtParams(el);
    out.set([m.pol, m.be ? 1 : 0, m.bc ? 1 : 0, ...m.currents]); out.set(m.be ?? [], 16); out.set(m.bc ?? [], 30); out.set([m.lateral ? 1 : 0, m.substrate ? 1 : 0, ...(m.substrate ?? [])], 36);
  }
  return out;
}
const terminals = el => (el.kind === 'M' ? [1, 0, 2, 3] : el.kind === 'Q' ? [0, 1, 2, 3] : [0, 1, 2]).map(k => el.nodes[k]).filter(n => n !== undefined);

// Everything about the deck that does not depend on the trial, plus fill(m), which packs one trial.
function compile(tr) {
  const {ckt, linear, parts} = tr, {nodeIdx, dim, lu} = ckt, pattern = lu.pattern;
  tr.set(-1);
  const place = n => (n === undefined || n === '0' ? -1 : nodeIdx[n]);
  const devices = ckt.deck.elements.filter(e => KINDS.includes(e.kind)), dev = [], nominal = [];
  for (const el of devices) {
    const at = [0, 1, 2, 3].map(k => place(terminals(el)[k]));
    dev.push(KINDS.indexOf(el.kind), nominal.length, -1, ...at);
    for (const r of at) for (const c of at) dev.push(r < 0 || c < 0 ? -1 : pattern.at(r, c));
    nominal.push(...deviceParams(ckt, el));
  }
  const ic = Object.entries(tr.deck.ic ?? {}).filter(([n]) => n in nodeIdx).flatMap(([n]) => [nodeIdx[n], pattern.at(nodeIdx[n], nodeIdx[n])]);

  // The linear parts of the matrices and sources, which one double-precision pass gives for any trial.
  const zero = new Float64Array(dim);
  const stamps = () => { const r = linear.evalFJ(zero), a = linear.buildAcReactive(zero); return {G: r.J.values(), C: a.Cac, S: r.f, br: a.br, bi: a.bi}; };
  stamps();                                               // meets every place once, so that the lists below have their full length
  const base = stamps(), own = linear.lu.pattern, slot = own.row.map((r, k) => pattern.at(r, own.col[k]));
  const x0 = ckt.solveNR().x;
  ckt.evalFJ(x0); ckt.buildAcReactive(x0);
  const nnz = pattern.row.length, G = new Float64Array(nnz), C = new Float64Array(nnz);
  slot.forEach((s, k) => { G[s] += base.G[k]; C[s] += base.C[k] ?? 0; });

  // Which of those, and which devices, some part moves: try each part at one of its draws.
  const places = new Set(), sources = new Set(), moved = new Set(), before = devices.map(el => deviceParams(ckt, el));
  for (const p of parts) for (const v of [p.values[0], p.values[Math.min(1, p.values.length - 1)]]) {
    p.put(v); ckt.reset(); linear.reset();
    const now = stamps();
    now.G.forEach((g, k) => { if (g !== base.G[k] || (now.C[k] ?? 0) !== (base.C[k] ?? 0)) places.add(k); });
    now.S.forEach((g, k) => { if (g !== base.S[k]) sources.add(k); });
    devices.forEach((el, e) => { if (deviceParams(ckt, el).some((a, k) => a !== before[e][k])) moved.add(e); });
    p.put(p.nominal);
  }
  tr.set(-1);
  const varied = [...places], src = [...sources], own_ = [...moved];
  const V = layout({dG: varied.length, dC: varied.length, dS: src.length, ...Object.fromEntries(own_.map(e => [`p${e}`, PARAMS[devices[e].kind]]))});
  for (const e of own_) dev[23 * e + 2] = V.at[`p${e}`];
  const fill = (m, out, M, k) => {
    tr.set(m);
    const now = stamps(), put = (i, v) => { out[i * M + k] = v; };
    varied.forEach((s, j) => { put(V.at.dG + j, now.G[s] - base.G[s]); put(V.at.dC + j, (now.C[s] ?? 0) - (base.C[s] ?? 0)); });
    src.forEach((s, j) => put(V.at.dS + j, now.S[s] - base.S[s]));
    for (const e of own_) deviceParams(ckt, devices[e]).forEach((v, i) => put(V.at[`p${e}`] + i, v));
  };
  return {ckt, dim, nnz, pattern, devices, dev, nominal, ic, G, C, br: base.br, bi: base.bi, x0, varied: varied.map(s => slot[s]), src, V, fill};
}

// Tables for one shader: a pivot order chosen for this kind of matrix, and the constants.
function tables(c, plan, outs, trials, complex, steps = [{x: c.x0}]) {
  const inverse = new Int32Array(c.dim);
  plan.pcol.forEach((n, k) => { inverse[n] = k; });
  const ints = {row: c.pattern.row, col: c.pattern.col, var: c.varied, src: c.src, ic: c.ic, dev: c.dev, out: outs, at: inverse,
    prow: plan.prow, pcol: plan.pcol, Lp: plan.Lp, Li: plan.Li, Up: plan.Up, Ui: plan.Ui, Ap: plan.Ap, As: plan.As, Ar: plan.Ar};
  const swing = i => steps.reduce((a, s) => Math.max(a, Math.abs(s.x[i])), 0);
  const floor = Float64Array.from({length: c.dim}, (_, i) => (i < c.ckt.nNodes ? 1e-6 * Math.max(1, swing(i)) : 1e-7 + 1e-5 * swing(i)));
  const floats = {G: c.G, C: c.C, par: c.nominal, br: c.br, bi: c.bi, floor};
  const pack = (lists, Kind) => {
    const {at, size} = layout(Object.fromEntries(Object.entries(lists).map(([k, v]) => [k, v.length]))), out = new Kind(Math.max(1, size));
    for (const [k, v] of Object.entries(lists)) out.set(v, at[k]);
    return [at, out];
  };
  const [T, ti] = pack(ints, Int32Array), [K, kf] = pack(floats, Float32Array);
  for (let e = 0; e < c.devices.length; e++) ti[T.dev + 23 * e + 1] += K.par;
  const shape = {trials, dim: c.dim, nNodes: c.ckt.nNodes, nnz: c.nnz, nVar: c.varied.length, nSrc: c.src.length, nDev: c.devices.length, nIc: c.ic.length / 2, nOut: outs.length,
    nL: plan.Li.length, nU: plan.Ui.length, T, K, V: c.V.at, complex, kinds: [...new Set(c.devices.map(d => d.kind))].join(''), gmin: c.ckt.deck.gmin, maxIter: 40};
  return {ti, kf, ...kernel(shape)};
}

// What only the double-precision engine has: such decks run there, one trial after another.
export function beyondGpu({ckt, targets}) {
  for (const el of ckt.deck.elements) {
    if (el.kind === 'B' || el.kind === 'S') return `${el.name} is ${el.kind === 'B' ? 'an expression source' : 'a switch'}`;
    if (el.kind === 'Q' && ckt.bjtParams(el).outer) return `${el.name} has XCJC`;
    if (el.kind === 'M' && !ckt.mosParams(el).ekv && ckt.mosParams(el).charge && targets.some(t => t.kind === 'tran' || t.kind.startsWith('ac_') || t.kind === 'ugf' || t.kind === 'pm')) return `${el.name} has Meyer's gate capacitances`;
  }
  return ckt.deck.tran?.uic ? '.tran starts with uic' : null;
}

export async function openGpu() {
  const adapter = await navigator.gpu?.requestAdapter({powerPreference: 'high-performance'});
  if (!adapter) return null;
  const {maxStorageBufferBindingSize, maxBufferSize} = adapter.limits;
  return adapter.requestDevice({requiredLimits: {maxStorageBufferBindingSize, maxBufferSize}});
}

const USAGE = {storage: 0x80 | 0x4 | 0x8, uniform: 0x40 | 0x8, read: 0x1 | 0x8};   // STORAGE COPY_SRC COPY_DST; UNIFORM; MAP_READ

class Gpu {
  constructor(device, trials) {
    this.device = device; this.trials = trials; this.mine = [];
    this.layout = device.createBindGroupLayout({entries: ['uniform', ...Array(4).fill('read-only-storage'), 'storage', 'storage', 'read-only-storage'].map((type, binding) => ({binding, visibility: 4, buffer: {type}}))});
    this.run = this.buffer(16, USAGE.uniform);
  }
  buffer(bytes, usage = USAGE.storage) { const b = this.device.createBuffer({size: Math.max(16, 4 * Math.ceil(bytes / 4)), usage}); this.mine.push(b); return b; }
  upload(data) { const b = this.buffer(data.byteLength); this.device.queue.writeBuffer(b, 0, data); return b; }
  async pipeline(code) {
    const module = this.device.createShaderModule({code}), bad = (await module.getCompilationInfo()).messages.find(e => e.type === 'error');
    if (bad) throw new Error(`WGSL ${bad.lineNum}: ${bad.message}: ${code.split('\n')[bad.lineNum - 1]?.trim()}`);
    return this.device.createComputePipelineAsync({layout: this.device.createPipelineLayout({bindGroupLayouts: [this.layout]}), compute: {module, entryPoint: 'main'}});
  }
  group(buffers) { return this.device.createBindGroup({layout: this.layout, entries: [this.run, ...buffers].map((buffer, binding) => ({binding, resource: {buffer}}))}); }
  dispatch(pipeline, group, run) {
    this.device.queue.writeBuffer(this.run, 0, new Int32Array(run));
    const enc = this.device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(Math.ceil(this.trials / 64)); pass.end();
    this.device.queue.submit([enc.finish()]);
  }
  async read(buffer, floats) {
    const back = this.device.createBuffer({size: 4 * floats, usage: USAGE.read}), enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(buffer, 0, back, 0, 4 * floats); this.device.queue.submit([enc.finish()]);
    await back.mapAsync(1);
    const v = new Float32Array(back.getMappedRange()).slice(); back.destroy(); return v;
  }
  close() { for (const b of this.mine) b.destroy(); }
}

// Every target of every trial: {got: one Float64Array per target, failed: trials without a solution here}.
// most: the largest batch, if less than what fits.
export async function solveOnGpu(device, tr, onProgress = () => {}, most = Infinity) {
  const c = compile(tr), {ckt, dim} = c, {targets, count} = tr, uniq = l => [...new Set(l)], nodeOf = t => ckt.nodeIdx[t.node];
  const got = targets.map(() => new Float64Array(count).fill(NaN)), failed = new Uint8Array(count);
  const timed = targets.filter(t => t.kind === 'tran'), swept = targets.filter(t => t.kind.startsWith('ac_') || t.kind === 'ugf' || t.kind === 'pm');
  const outs = uniq(targets.map(nodeOf)), nOut = outs.length;

  // Pivot orders from the nominal matrices.
  const order = (vr, vi = null) => { const lu = new SparseLU(c.pattern); lu.factor(vr, vi); return lu.plan; };
  const G0 = ckt.evalFJ(c.x0).J.values(), C0 = ckt.buildAcReactive(c.x0).Cac;
  const span = tr.prob.span, wMid = 2 * Math.PI * (swept.find(t => t.at)?.at ?? Math.sqrt(span[0] * span[1]));
  const static_ = order(G0), sine = swept.length ? order(G0, C0.map(v => v * wMid)) : null;

  // The nominal .tran, step by step, landing on every time that a target asks for.
  let steps = null, transient = null;
  if (timed.length) {
    steps = []; ckt.runTran(...tr.prob.tran, {record: steps, stops: timed.map(t => t.at)});
    const mid = steps[Math.max(1, steps.length >> 1)], a = 1 / mid.h, J = ckt.evalFJ(mid.x, mid.t, null, {ag0: a, hist: {}}).J.values();
    transient = order(J);
  }
  const packSteps = (list, wanted) => {
    const N = new Float32Array(list.length * (STEP + 2 * dim)), gear = tr.deck.options.method === 'gear';
    list.forEach((s, k) => {
      const at = k * (STEP + 2 * dim), {h, hPrev: p} = s;
      if (h) N.set(s.first ? [1 / h, 0, 0] : gear ? [(2 * h + p) / (h * (h + p)), -h / (p * (h + p)), 0] : [2 / h, 0, -1], at);
      N[at + 3] = wanted.indexOf(k); N.set(s.x, at + STEP); if (k) N.set(s.x.map((v, i) => v - list[k - 1].x[i]), at + STEP + dim);
    });
    return N;
  };

  // As many trials at once as fit in a storage buffer.
  const shape = (plan, trials, complex, run) => tables(c, plan, outs, trials, complex, run);
  const perTrial = Math.max(...[[static_, false], [transient, false], [sine, true]].filter(([p]) => p).map(([p, z]) => shape(p, 1, z).floats), c.V.size, 2 * FREQS * nOut, 1 + timed.length * nOut);
  const M = Math.min(count, most, Math.max(1, Math.floor(device.limits.maxStorageBufferBindingSize / (4 * perTrial))));
  const stopAt = timed.map(t => steps.indexOf(at(steps, t.at)));
  const gpu = new Gpu(device, M);
  try {
    const V = gpu.buffer(4 * M * c.V.size), F = gpu.buffer(4 * M * FREQS), S = gpu.buffer(4 * M * perTrial), O = gpu.buffer(4 * M * perTrial);
    const make = async (plan, complex, N, run) => {
      const t = shape(plan, M, complex, run);
      return {pipe: await gpu.pipeline(t.code), group: gpu.group([gpu.upload(t.ti), gpu.upload(t.kf), V, gpu.upload(N), S, O, F])};
    };
    const N0 = packSteps([{x: c.x0}], [0]);
    let run = null;
    if (steps) { const ic = Object.keys(tr.deck.ic ?? {}).length > 0; run = {ic, N: packSteps(steps, stopAt)}; }
    const [dc, ac, tran] = await Promise.all([make(static_, false, N0), sine && make(sine, true, N0), run && make(transient, false, run.N, steps)]);

    for (let from = 0; from < count; from += M) {
      const n = Math.min(M, count - from), pack = new Float32Array(M * c.V.size);
      for (let k = 0; k < M; k++) c.fill(from + Math.min(k, n - 1), pack, M, k);
      tr.set(-1);
      device.queue.writeBuffer(V, 0, pack);
      const flag = d => { for (let k = 0; k < n; k++) if (d[k] !== 0) failed[from + k] = 1; };
      const each = (t, f) => { const out = got[targets.indexOf(t)]; for (let k = 0; k < n; k++) out[from + k] = f(k); };

      gpu.dispatch(dc.pipe, dc.group, [0, 1, 0, 0]);
      const d = await gpu.read(O, (1 + nOut) * M);
      flag(d);
      for (const t of targets) if (t.kind === 'dc') each(t, k => c.x0[nodeOf(t)] + d[(1 + outs.indexOf(nodeOf(t))) * M + k]);

      if (sine) {
        // freq(i, k) is the i-th frequency of trial k; use(i, H) gets the responses, H(j, k) for node j.
        const sweep = async (nf, freq, use) => {
          for (let a = 0; a < nf; a += FREQS) {
            const b = Math.min(FREQS, nf - a), w = new Float32Array(b * M);
            for (let i = 0; i < b; i++) for (let k = 0; k < M; k++) w[i * M + k] = 2 * Math.PI * freq(a + i, k);
            device.queue.writeBuffer(F, 0, w);
            gpu.dispatch(ac.pipe, ac.group, [0, b, 0, 0]);
            const h = await gpu.read(O, 2 * b * nOut * M);
            for (let i = 0; i < b; i++) use(a + i, (j, k) => { const s = 2 * (i * nOut + j) * M + k; return [h[s], h[s + M]]; });
          }
        };
        const fixed = swept.filter(t => t.at !== null), freqs = uniq(fixed.map(t => t.at));
        if (freqs.length) await sweep(freqs.length, i => freqs[i], (i, H) => {
          for (const t of fixed) if (t.at === freqs[i]) each(t, k => { const [r, j] = H(outs.indexOf(nodeOf(t)), k); return t.kind === 'ac_db' ? 20 * Math.log10(Math.hypot(r, j)) : Math.atan2(j, r) * DEG; });
        });
        for (const node of uniq(swept.filter(t => t.at === null).map(nodeOf))) {
          const [f, pm] = await crossings(sweep, outs.indexOf(node), M, span);
          for (const t of swept) if (t.at === null && nodeOf(t) === node) each(t, k => (t.kind === 'ugf' ? f[k] : pm[k]));
        }
      }
      if (run) {
        let size = 2;
        for (let s = 0; s < steps.length;) {
          const begun = performance.now(), many = Math.min(size, steps.length - s);
          gpu.dispatch(tran.pipe, tran.group, [s, many, run.ic ? 1 : 0, 0]);
          await device.queue.onSubmittedWorkDone();
          onProgress((from + (n * (s + many)) / steps.length) / count);
          s += many;
          size = performance.now() - begun < 60 ? 2 * size : Math.max(1, size >> 1);      // short enough not to hold up the screen
        }
        const v = await gpu.read(O, (1 + timed.length * nOut) * M);
        flag(v);
        for (const t of timed) { const s = stopAt[timed.indexOf(t)], keep = stopAt.indexOf(s), x = steps[s].x[nodeOf(t)]; each(t, k => x + v[(1 + keep * nOut + outs.indexOf(nodeOf(t))) * M + k]); }
      }
      onProgress((from + n) / count);
    }
  } finally { gpu.close(); }
  return {got, failed, batch: M, steps: steps?.length ?? 0};
}

// Where each trial's gain first falls through 1, and its phase margin; the rule is Problem.crossing's.
async function crossings(sweep, j, M, [f0, f1]) {
  const n = Math.max(2, Math.ceil(20 * Math.log10(f1 / f0))), ln = i => Math.log(f0) + (i / n) * Math.log(f1 / f0);
  const first = new Float64Array(M), phase = new Float64Array(M), before = new Float64Array(M), lo = new Float64Array(M), hi = new Float64Array(M), a = new Float64Array(M), b = new Float64Array(M), found = new Uint8Array(M);
  const turn = (from, to) => to - from - 360 * Math.round((to - from) / 360);
  await sweep(n + 1, i => Math.exp(ln(i)), (i, H) => {
    for (let k = 0; k < M; k++) {
      if (found[k]) continue;
      const [r, q] = H(j, k), g = Math.log(Math.hypot(r, q)), ph = Math.atan2(q, r) * DEG;
      if (i === 0) first[k] = phase[k] = ph;
      else if (before[k] >= 0 && g < 0) { found[k] = 1; lo[k] = ln(i - 1); hi[k] = ln(i); a[k] = before[k]; b[k] = g; continue; }
      phase[k] += turn(phase[k], ph); before[k] = g;
    }
  });
  // Regula falsi, halving the end that does not move (Illinois).
  const f = new Float64Array(M).fill(NaN), pm = new Float64Array(M).fill(NaN), at = new Float64Array(M), least = new Float64Array(M).fill(Infinity), side = new Int8Array(M);
  for (let pass = 0; pass < 8; pass++) {
    for (let k = 0; k < M; k++) at[k] = found[k] ? (lo[k] * b[k] - hi[k] * a[k]) / (b[k] - a[k]) : ln(0);
    await sweep(1, (_, k) => Math.exp(at[k]), (_, H) => {
      for (let k = 0; k < M; k++) {
        if (!found[k]) continue;
        const [r, q] = H(j, k), g = Math.log(Math.hypot(r, q));
        if (Math.abs(g) < least[k]) {
          least[k] = Math.abs(g); f[k] = Math.exp(at[k]);
          pm[k] = 180 + phase[k] + turn(phase[k], Math.atan2(q, r) * DEG) - 180 * Math.round(first[k] / 180);
        }
        if (g >= 0) { lo[k] = at[k]; a[k] = g || 1e-30; if (side[k] === 1) b[k] /= 2; side[k] = 1; }
        else { hi[k] = at[k]; b[k] = g; if (side[k] === -1) a[k] /= 2; side[k] = -1; }
      }
    });
  }
  return [f, pm];
}

// The whole run. Trials that 32-bit Newton cannot settle go to the double-precision engine, and so does
// a sample of the others, to show how far the two are apart. device null: the double-precision engine only.
export async function monteCarlo(deck, device, {onProgress, sample = 8} = {}) {
  const tr = new Trials(deck), {targets, count} = tr, begun = performance.now();
  const nominal = tr.measure(-1), beyond = device ? beyondGpu(tr) : null;
  if (beyond) device = null;
  let got, failed, info = {batch: 0, steps: 0};
  if (device) ({got, failed, ...info} = await solveOnGpu(device, tr, onProgress));
  else { got = targets.map(() => new Float64Array(count)); failed = new Uint8Array(count).fill(1); }
  const solved = performance.now(), redo = [], apart = targets.map(() => 0);
  for (let m = 0; m < count; m++) if (failed[m]) redo.push(m);
  const again = device ? redo.slice(0, DOUBLE_LIMIT) : redo;
  for (const m of redo) targets.forEach((_, i) => { got[i][m] = NaN; });
  for (const [k, m] of again.entries()) { const v = tr.measure(m); v.forEach((x, i) => { got[i][m] = x; }); if (!device) onProgress?.((k + 1) / count); }
  const good = [];
  for (let m = 0; m < count && good.length < sample; m++) if (!failed[m]) good.push(m);
  for (const m of good) tr.measure(m).forEach((v, i) => { const e = Math.abs(v - got[i][m]); apart[i] = Math.max(apart[i], Number.isNaN(v) && Number.isNaN(got[i][m]) ? 0 : Number.isNaN(e) ? Infinity : targets[i].kind === 'ac_phase' ? Math.min(e, 360 - e) : e); });
  tr.set(-1);
  let pass = 0;
  for (let m = 0; m < count; m++) if (targets.every((t, i) => passes(t, got[i][m]))) pass++;
  return {trials: count, pass, redone: again.length, unsolved: redo.length - again.length, compared: good.length, beyond, ...info, gpuMs: solved - begun, ms: performance.now() - begun,
    parts: tr.parts.map(({label, nominal, values}) => ({label, nominal, values})),
    targets: targets.map((t, i) => ({...t, label: describe(t), nominal: nominal[i], got: got[i], apart: apart[i], pass: got[i].reduce((a, v) => a + passes(t, v), 0)}))};
}
