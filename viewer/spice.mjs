// General-topology float64 SPICE engine (MNA + Adjoint Sensitivity & Noise + FFT) for the browser and Node parity tests.
// Every nonlinear device evaluation and Jacobian conductance comes from ./devices.sel.mjs,
// compiled directly from sel/devices.sel via `sel2metal ir`.

import * as SEL from './devices.sel.mjs';
import {optimize, parseOptimize, parseTargets} from './optimize.mjs';
import {parseMc} from './mc.mjs';
import {Accumulator, Pattern, SparseLU, oneRoundingAway, singular} from './sparse.mjs';
import * as cards from './models.mjs';
import * as expr from './expr.mjs';
import {BOLTZMANN_K, EPS_OX, Q_ELEM} from './models.mjs';

// .tran step control: truncation error of each charge or flux, and interpolation error of each
// output, both relative to the largest value that quantity has reached.
const PREDICTED_ITERATIONS = 20; // a .tran step that starts from a prediction and needs more starts again from the last point
const TRAN_RELTOL = 1e-5, INTERP_RELTOL = 1e-3, Q_FLOOR = 1e-18;
const TEMP_K = 300.15; // SPICE's default 27 C, for junctions and noise alike
const DRIFT = 1e-5; // worst allowed nodal KCL imbalance, in amperes
const STALE = 3; // Newton steps in a row that are no smaller than one before them: the rest is rounding
const NO_BREAKDOWN = [100, 0, 0]; // bv, ibv, hasBv for diode_i_z
const GMIN_DEFAULT = 1e-12;
const SINGULAR = 'The circuit has no single solution, its equations are singular: look for a negative resistance or a controlled source that cancels the rest';
// What a resistor's value divides by: never zero, and of the sign it was given.
const ohms = r => (Math.abs(r) >= 1e-15 ? r : r < 0 ? -1e-15 : 1e-15);
const SUFFIX = {
  meg: 1e6, mil: 25.4e-6, t: 1e12, g: 1e9, k: 1e3,
  m: 1e-3, u: 1e-6, n: 1e-9, p: 1e-12, f: 1e-15,
};

export function parseVal(tok, params = null) {
  const s = String(tok).trim().replace(/^[{}]+|[{}]+$/g, '');
  if (params && Object.prototype.hasOwnProperty.call(params, s.toLowerCase())) return Number(params[s.toLowerCase()]);
  const m = s.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)$/);
  if (!m) throw new Error(`Cannot parse SPICE value: ${tok}`);
  const val = Number(m[1]), suf = m[2].toLowerCase();
  if (!suf) return val;
  for (const k of ['meg', 'mil', 't', 'g', 'k', 'm', 'u', 'n', 'p', 'f']) {
    if (suf.startsWith(k)) return val * SUFFIX[k];
  }
  return val;
}

function evalWave(wave, t) {
  if (!wave) return 0;
  const a = wave.args;
  if (wave.kind === 'dc') return a[0] ?? 0;
  if (wave.kind === 'sin') {
    const vo = a[0] ?? 0, va = a[1] ?? 0, freq = a[2] ?? 0, td = a[3] ?? 0, theta = a[4] ?? 0, phi = ((a[5] ?? 0) * Math.PI) / 180;
    if (t < td) return vo + va * Math.sin(phi);
    const dt = t - td;
    return vo + va * Math.exp(-dt * theta) * Math.sin(2 * Math.PI * freq * dt + phi);
  }
  if (wave.kind === 'pulse') {
    const v1 = a[0] ?? 0, v2 = a[1] ?? 0, td = a[2] ?? 0;
    const tr = Math.max(1e-15, (a[3] ?? 0) > 0 ? a[3] : 1e-12);
    const tf = Math.max(1e-15, (a[4] ?? 0) > 0 ? a[4] : 1e-12);
    const pw = a[5] ?? 1e9;
    const per = (a[6] ?? 0) > 0 ? a[6] : pw + tr + tf + 1e9;
    if (t < td) return v1;
    const tau = (t - td) % per;
    if (tau < tr) return v1 + (v2 - v1) * (tau / tr);
    if (tau < tr + pw) return v2;
    if (tau < tr + pw + tf) return v2 + (v1 - v2) * ((tau - tr - pw) / tf);
    return v1;
  }
  if (wave.kind === 'exp') {
    const [v1, v2, td1 = Infinity, tau1 = 1, td2 = Infinity, tau2 = 1] = a;
    return v1 + (v2 - v1) * (Math.expm1(-Math.max(0, t - td2) / tau2) - Math.expm1(-Math.max(0, t - td1) / tau1));
  }
  if (wave.kind === 'sffm') {
    const [vo, va, fc, mdi, fs, td = 0, phaseM = 0, phaseC = 0] = a, w = 2 * Math.PI * (t - td), rad = Math.PI / 180;
    return t <= td ? 0 : vo + va * Math.sin(w * fc + phaseC * rad + Math.min(mdi, fc / fs) * Math.sin(w * fs + phaseM * rad));       // as in ngspice: before TD nothing, VO included
  }
  if (wave.kind === 'pwl') {
    if (t <= a[0]) return a[1];
    if (t >= a[a.length - 2]) return a[a.length - 1];
    for (let i = 0; i < a.length - 2; i += 2) {
      if (t >= a[i] && t <= a[i + 2]) {
        return a[i + 2] === a[i] ? a[i + 1] : a[i + 1] + (a[i + 3] - a[i + 1]) * ((t - a[i]) / (a[i + 2] - a[i]));
      }
    }
  }
  return 0;
}

// A waveform with the values that a missing or zero one stands for, which SPICE takes from the .tran line.
function complete({kind, args}, tstep, tstop) {
  const a = [...args], fill = n => { while (a.length < n) a.push(0); };
  if (kind === 'sin') { fill(3); a[2] ||= 1 / tstop; }
  else if (kind === 'pulse') {
    if (a.length === 5) a.push(0);                         // as in ngspice 47: with TF but no PW, down again at once
    fill(5); a[3] ||= tstep; a[4] ||= tstep;
  } else if (kind === 'exp') { fill(6); a[2] ||= tstep; a[3] ||= tstep; a[4] ||= a[2] + tstep; a[5] ||= tstep; }
  return {kind, args: a};
}

// The highest frequency in a waveform, of those that no corner shows.
const fastest = ({kind, args: a}) => (kind === 'sffm' ? a[2] + Math.min(a[3] * a[4], a[2]) : kind === 'sin' ? a[2] ?? 0 : 0);

// Times in (0, tstop) where a waveform's slope jumps.
function waveCorners(wave, tstop) {
  if (!wave) return [];
  const a = wave.args;
  let out = [];
  if (wave.kind === 'sin') out = a.length > 3 ? [a[3]] : [];
  else if (wave.kind === 'pwl') out = a.filter((_, i) => i % 2 === 0);
  else if (wave.kind === 'exp') out = [a[2], a[4]].filter(t => t !== undefined);
  else if (wave.kind === 'sffm') out = a.slice(5, 6);
  else if (wave.kind === 'pulse') {
    const td = a[2] ?? 0, tr = (a[3] ?? 0) > 0 ? a[3] : 1e-12, tf = (a[4] ?? 0) > 0 ? a[4] : 1e-12, pw = a[5] ?? 1e9;
    const per = (a[6] ?? 0) > 0 ? a[6] : pw + tr + tf + 1e9, n = Math.trunc(Math.max(0, tstop - td) / per) + 1;
    for (let k = 0; k < n; k++) for (const d of [0, tr, tr + pw, tr + pw + tf]) out.push(td + k * per + d);
  }
  return out.filter(t => t > 0 && t < tstop);
}

// Newton's divided differences of samples ys at times ts, highest order first element last.
function dividedDiffs(ts, ys) {
  const d = ys.slice();
  for (let o = 1; o < d.length; o++) for (let i = d.length - 1; i >= o; i--) d[i] = (d[i] - d[i - 1]) / (ts[i] - ts[i - o]);
  return d;
}

// The polynomial through (ts, ys) at t.
function newtonPoly(ts, d, t) {
  let v = d[d.length - 1];
  for (let i = d.length - 2; i >= 0; i--) v = v * (t - ts[i]) + d[i];
  return v;
}

// How many values each waveform takes.
const WAVES = {sin: [2, 6], sine: [2, 6], pulse: [2, 7], pwl: [2, Infinity], exp: [2, 6], sffm: [5, 8]};

function parseSourceSpec(rest, params) {
  let dc = null, acMag = 0, acPhase = 0, wave = null, at = 0, bare = false;
  const toks = rest.replace(/\b(dc|ac)\s*=/gi, ' $1 ').split(/[\s,()]+/).filter(Boolean);
  const number = () => { if (at < toks.length) try { const v = parseVal(toks[at], params); at++; return v; } catch {} return null; };
  while (at < toks.length) {
    const word = toks[at].toLowerCase(), plain = dc === null ? number() : null;
    if (plain !== null) { dc = plain; bare = true; continue; }
    at++;
    let v;
    if (word === 'dc' && (v = number()) !== null) dc = bare ? dc : v;       // in ngspice a plain value first wins over DC, and the last DC over the others
    else if (word === 'ac') { acMag = number() ?? 1; acPhase = number() ?? 0; }
    else if (Object.hasOwn(WAVES, word) && !wave) {
      const args = [], [low, high] = WAVES[word], pwl = word === 'pwl';
      while ((v = number()) !== null) args.push(v);
      if (args.length < low || args.length > high || (pwl && (args.length % 2 || args.some((t, i) => i % 2 === 0 && i > 0 && t < args[i - 2])))) {
        throw new Error(`Cannot parse ${word.toUpperCase()}: it needs ${pwl ? 'pairs of a time and a value, in order' : `${low} to ${high} numbers`}`);
      }
      if (word === 'sffm' && !(args[2] > 0 && args[4] > 0)) throw new Error('SFFM needs frequencies above zero');
      wave = {kind: word === 'sine' ? 'sin' : word, args};
    } else throw new Error(`Unsupported in a source: ${toks[at - 1]}`);
  }
  return {dc: dc ?? (wave ? evalWave(wave, 0) : 0), acMag, acPhase, wave};
}

// .digital, .a2d and .d2a: a Verilog design between .verilog and .endverilog, and its ports (digital.mjs runs it).
let openDigital = null;
export const useDigital = open => { openDigital = open; };                      // the page loads the kernel only when a deck needs it

function parsePort(line, params) {
  const m = line.match(/^\.\w+\s+(\w+)(?:\[(\d+)\])?\s+v\s*\(\s*([^\s,)]+)\s*(?:,\s*([^\s)]+)\s*)?\)(.*)$/i);
  if (!m) throw new Error(`Expected a port and a node, as in ${line.split(/\s+/)[0]} gate[0] v(g): ${line}`);
  const more = {};
  for (const kv of m[5].matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s]+)/g)) more[kv[1].toLowerCase()] = kv[2];
  const num = (k, d) => (k in more ? parseVal(more[k], params) : d), on = more.on?.match(/^(\w+)(?:\[(\d+)\])?$/);
  return {port: {name: m[1], bit: m[2] === undefined ? null : Number(m[2])}, node: normNode(m[3]), minus: m[4] ? normNode(m[4]) : '0', num, on: on ? {name: on[1], bit: on[2] === undefined ? null : Number(on[2])} : null, given: more};
}

function parseDigital(lines, verilog, params) {
  const out = {a2d: [], d2a: [], verilog};
  for (const line of lines) {
    const cmd = line.split(/\s+/)[0].toLowerCase();
    if (cmd === '.digital') {
      const opt = Object.fromEntries([...line.matchAll(/(\w+)\s*=\s*([^\s]+)/g)].map(m => [m[1].toLowerCase(), m[2]]));
      Object.assign(out, {top: line.split(/\s+/)[1], clk: opt.clk ? parseVal(opt.clk, params) : NaN, reset: opt.reset ? parseVal(opt.reset, params) : 2, map: opt.map?.toLowerCase() ?? 'rtl'});
      if (!(out.clk > 0)) throw new Error('.digital needs clk=<frequency>');
      if (!['rtl', 'lut4'].includes(out.map)) throw new Error(`.digital map=${out.map}: use rtl or lut4`);
      continue;
    }
    const {num, given, ...p} = parsePort(line, params);
    if (cmd === '.d2a') {
      const lo = num('lo', 0), hi = num('hi', 5), rout = num('rout', 50), tr = num('tr', 10e-9), x = num('x', (lo + hi) / 2);
      if (!(rout > 0 && tr >= 0)) throw new Error(`.d2a needs rout > 0 and tr >= 0: ${line}`);
      out.d2a.push({...p, lo, hi, rout, tr, x, source: `v#${p.node}`, series: `r#${p.node}`});
    } else if (p.on) {
      const bits = num('bits', 10), lo = num('lo', 0), hi = num('hi', 5), shift = num('shift', 0);
      if (!(bits >= 1 && bits + shift <= 32 && hi > lo)) throw new Error(`.a2d with on= needs hi > lo and at most 32 bits: ${line}`);
      out.a2d.push({...p, bits, lo, hi, shift});
    } else {
      const vth = num('vth', 2.5), vih = num('vih', vth), vil = num('vil', vth);
      if (vil > vih) throw new Error(`.a2d needs vil <= vih: ${line}`);
      if ('bits' in given) throw new Error(`.a2d with bits= is a converter, and needs on=<signal> to say when it samples: ${line}`);
      out.a2d.push({...p, vih, vil});
    }
  }
  if (!out.top) throw new Error('.a2d and .d2a need a .digital line');
  if (!verilog.trim()) throw new Error('.digital needs its design between .verilog and .endverilog');
  return out;
}

const normNode = n => (n.toLowerCase() === '0' || n.toLowerCase() === 'gnd' ? '0' : n.toLowerCase());

// The fewest words on each kind of element line.
const LEAST = {R: 4, C: 4, L: 4, K: 4, V: 3, I: 3, D: 3, J: 4, M: 5, Q: 4, E: 6, G: 6, F: 5, H: 5, B: 4, S: 6, W: 5, X: 2};

// A card, with the number of its first line in the deck, which complaints about it start with, and the parameters it sees if it came from a subcircuit.
class Line extends String {
  constructor(text, at, params = null) { super(text); this.at = at; this.params = params; }
}
const TAIL = /\s(?:params\s*:|[A-Za-z_]\w*\s*=)/i;

// The settings in "a=1 b = a*2 c={a + b}".
function givenIn(text, line) {
  text = text.replace(/^\s*params\s*:/i, '');
  const found = [...text.matchAll(/([A-Za-z_]\w*)\s*=(?!=)/g)].filter(m => m.index === 0 || ' \t,'.includes(text[m.index - 1])), trim = t => t.replace(/^[ \t,]+|[ \t,]+$/g, '');
  const out = Object.fromEntries(found.map((m, i) => [m[1].toLowerCase(), trim(text.slice(m.index + m[0].length, found[i + 1]?.index))]));
  if (trim(text.slice(0, found[0]?.index)) || Object.values(out).includes('')) throw new Error(`Cannot parse the parameters: ${line}`);
  for (const [k, v] of Object.entries(out)) if (/\s/.test(v.replace(/\{.*\}|'[^']*'/g, ''))) throw new Error(`Cannot parse ${k}=${v}: an expression with spaces needs {brackets}`);       // ngspice would stop at the space and drop the rest
  return out;
}

// Parameters worked out from each other, in whatever order they stand, and from those outside.
function resolve(given, outer) {
  const done = {}, busy = [];
  const names = k => {
    if (Object.hasOwn(done, k)) return done[k];
    if (!Object.hasOwn(given, k)) return Object.hasOwn(outer, k) ? outer[k] : undefined;
    if (busy.includes(k)) throw new Error(`Cannot parse .param ${k}: it depends on itself`);
    busy.push(k);
    const v = expr.number(given[k], names);
    busy.pop();
    return done[k] = v;
  };
  Object.keys(given).forEach(names);
  return {...outer, ...done};
}

// The line with a number in place of each {expression} and 'expression'. What a B source computes is left to it.
function fill(line, params) {
  if (/^[BEGFH]\S*\s+\S+\s+\S+\s+(?:[vi]|value)\s*=/i.test(line)) return line;
  let out = '', at = 0;
  for (let m; (m = line.slice(at).match(/[{']/));) {
    const start = at + m.index;
    let end = start;
    if (line[start] === "'") end = line.indexOf("'", start + 1);
    else for (let depth = 0; end < line.length; end++) { depth += {'{': 1, '}': -1}[line[end]] ?? 0; if (!depth) break; }
    if (end <= start || end >= line.length) throw new Error(`Cannot parse an expression that does not close: ${line}`);
    out += line.slice(at, start) + expr.number(line.slice(start + 1, end), params);
    at = end + 1;
    if (/[\w{']/.test(line[at] ?? '')) throw new Error(`Cannot parse '${line.slice(start, end + 2)}': ${line}`);       // {r}k is no number
  }
  return out + line.slice(at);
}
function located(line, does) {
  try { return does(); } catch (e) {
    if (e.at || !line.at) throw e;
    const more = e.message.toLowerCase().includes(line.toLowerCase()) ? '' : `, in ${line}`;
    throw Object.assign(new Error(`line ${line.at}: ${e.message}${more}`), {at: line.at});
  }
}

// An E, G, F or H line with VALUE= or POLY as V=<expression> or I=<expression>, and any other line as it is.
function behavioural(line) {
  const lead = line[0].toUpperCase();
  if (!'EGFH'.includes(lead)) return line;
  const [head, rest] = [line.split(/\s+/).slice(0, 3).join(' '), after(line, 3)], gives = 'EH'.includes(lead) ? 'V' : 'I';
  let m = rest.match(/^value\s*=\s*(.*)$/i);
  if (m && !m[1]) throw new Error(`Cannot parse VALUE= without an expression: ${line}`);
  if (m) return `${head} ${gives}=${m[1]}`;
  m = rest.match(/^poly\s*\(\s*(\d+)\s*\)(.*)$/i);
  if (!m) return line;
  const n = Number(m[1]), toks = m[2].replace(/^[\s,()]+|[\s,()]+$/g, '').split(/[\s,()]+/), each = 'EG'.includes(lead) ? 2 : 1, coefs = toks.slice(each * n);
  if (n < 1 || coefs.length < 2) throw new Error(`Cannot parse POLY(${n}): it needs ${n * each} names, then two coefficients or more`);       // SPICE2 took a lone one as a gain; ngspice does not
  const read = Array.from({length: n}, (_, i) => (each === 2 ? `v(${toks[2 * i]},${toks[2 * i + 1]})` : `i(${toks[i]})`));
  // The products of each degree in SPICE's order, as lists of the variables in them.
  let terms = [[]];
  for (let of = terms; terms.length < coefs.length; terms = terms.concat(of)) of = of.flatMap(t => read.map((_, i) => [...t, i]).slice(t.at(-1) ?? 0));
  return `${head} ${gives}=${coefs.map((c, k) => [`(${c})`, ...terms[k].map(i => read[i])].join('*')).join('+')}`;
}

// The tokens of a line, with name = value joined.
const split = line => line.replace(/\s*=\s*/g, '=').split(/\s+/);
const FLAGS = ['off', 'on'];
const after = (line, n) => line.replace(new RegExp(`^(?:\\S+\\s+){${n - 1}}\\S+\\s*`), '');       // the text past n tokens

// What follows an element's value or model: an area, then name=value settings. Anything ospice would have to ignore is refused.
function tail(lead, toks, params, line) {
  const extra = {};
  for (const tok of toks) {
    const at = tok.indexOf('='), k = (at < 0 ? tok : tok.slice(0, at)).toLowerCase(), v = tok.slice(at + 1);
    if (at < 0 && FLAGS.includes(k) && 'DQJMS'.includes(lead)) continue;       // nothing depends on these but where Newton starts
    if (at >= 0 && k === 'ic' && 'DQJM'.includes(lead)) throw new Error(`Unsupported IC on a device: ${line}`);
    if (at >= 0 ? !(cards.INSTANCE[lead] ?? []).includes(k) : !'DQJ'.includes(lead) || 'area' in extra) throw new Error(`Unsupported setting '${tok}': ${line}`);
    extra[at >= 0 ? k : 'area'] = parseVal(at >= 0 ? v : tok, params);
  }
  return extra;
}

// Where the model's name stands on a Q or M line: a fourth node may come before it.
function modelAt(toks, lead, models) {
  const fourth = toks.length > 5 && !toks[5].includes('=');
  if (lead === 'M') return fourth ? 5 : 4;
  return fourth && !(toks[4].toLowerCase() in models) && toks[5].toLowerCase() in models ? 5 : 4;
}

// Element lines without subcircuits. In one, scope is its parameters and local its own models by their name in the deck.
function expandSubckts(lines, subckts, models, everywhere, addModel, scope, prefix = '', nodeMap = {}, local = {}) {
  const out = [], isModel = line => /^\.model\b/i.test(line), own = tok => local[tok?.toLowerCase()] ?? tok;
  local = {...local};
  for (const line of lines) if (isModel(line)) located(line, () => { const [name, as] = addModel(line, scope, prefix); local[name] = as; });
  const known = {...models, ...local};
  const mapN = raw => {
    const nn = normNode(raw);
    if (nn === '0') return '0';
    return nodeMap[nn] ?? (prefix && !everywhere.has(nn) ? `${prefix}${nn}` : nn);       // .global nodes have one name throughout
  };
  const mapEl = raw => (prefix ? `${raw[0]}${prefix}${raw.slice(1).toLowerCase()}` : raw.toLowerCase());

  for (const whole of lines) if (!isModel(whole)) located(whole, () => {
    const isX = /^x/i.test(whole), filled = isX ? String(whole) : fill(String(whole), scope), line = behavioural(filled), lead = line === filled ? line[0].toUpperCase() : 'B', toks = split(line);
    const push = text => out.push(new Line(text.trimEnd(), whole.at, prefix ? scope : null));       // a line with nothing after its nodes or model would end in an empty token
    if (toks.length < (LEAST[lead] ?? 0)) throw new Error(`Cannot parse an incomplete element line: ${whole}`);
    if (lead === 'X') {
      const inst = toks[0].slice(1).toLowerCase();
      const tail = line.search(TAIL), pos = (tail < 0 ? line : line.slice(0, tail)).trim().split(/\s+/).slice(1);
      if (!pos.length) throw new Error(`Cannot parse an incomplete element line: ${whole}`);
      const subName = pos[pos.length - 1].toLowerCase();
      const actual = pos.slice(0, -1);
      const sub = subckts[subName];
      if (!sub) throw new Error(`Unknown .subckt '${subName}'`);
      if (actual.length !== sub.ports.length) throw new Error(`.subckt ${subName} expects ${sub.ports.length} ports`);
      const childMap = {};
      sub.ports.forEach((p, idx) => { childMap[p] = mapN(actual[idx]); });
      const gives = Object.entries(tail < 0 ? {} : givenIn(line.slice(tail), line)).map(([k, v]) => [k, String(expr.number(v, scope))]);
      for (const [k] of gives) if (!Object.hasOwn(sub.has, k)) throw new Error(`Unknown parameter ${k}: .subckt ${subName} has none of that name`);
      const isParam = b => /^\.param\b/i.test(b), within = sub.body.filter(isParam).map(b => givenIn(b.slice(6), b));
      const inner = resolve(Object.assign({}, sub.has, ...within, Object.fromEntries(gives)), scope);
      out.push(...expandSubckts(sub.body.filter(b => !isParam(b)), sub.inside, models, everywhere, addModel, inner, `${prefix}${inst}_`, childMap, local));
    } else {
      const en = mapEl(toks[0]);
      if (lead === 'D') toks[3] = own(toks[3]) ?? '';
      if ('RCLD'.includes(lead)) push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${toks.slice(3).join(' ')}`);
      else if (lead === 'V' || lead === 'I') {
        const rest = line.replace(/^\S+\s+\S+\s+\S+\s*/, '');
        push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${rest}`);
      } else if ('QJM'.includes(lead)) {
        const n = lead !== 'J' && toks.length > 4 ? modelAt(toks, lead, known) : 4;
        push([en, ...toks.slice(1, n).map(mapN), ...toks.slice(n, n + 1).map(own), ...toks.slice(n + 1)].join(' '));
      } else if (lead === 'S') push([en, ...toks.slice(1, 5).map(mapN), own(toks[5]), ...toks.slice(6)].join(' '));
      else if (lead === 'W') push([en, ...toks.slice(1, 3).map(mapN), mapEl(toks[3] ?? ''), own(toks[4]), ...toks.slice(5)].join(' '));
      else if (lead === 'B') {
        const own = (_, kind, ...names) => ` ${kind}(${names.slice(0, 2).filter(Boolean).map(/v/i.test(kind) ? mapN : mapEl).join(',')})`;
        push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${after(line, 3).replace(new RegExp(`(?<![A-Za-z0-9_])${expr.PROBE}`, 'gi'), own)}`);
      } else if (lead === 'E' || lead === 'G') {
        push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${mapN(toks[3])} ${mapN(toks[4])} ${toks.slice(5).join(' ')}`);
      } else if (lead === 'F' || lead === 'H') {
        push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${mapEl(toks[3])} ${toks.slice(4).join(' ')}`);
      } else if (lead === 'K') {
        push(`${en} ${mapEl(toks[1])} ${mapEl(toks[2])} ${toks.slice(3).join(' ')}`);
      } else throw new Error(`Unsupported element: ${line}`);
    }
  });
  return out;
}

// Requests for output. Every node voltage and source current comes back anyway.
const OUTPUT = ['.print', '.plot', '.save', '.probe', '.width', '.title', '.backanno'];
// How many words may follow each analysis.
const TAKES = {'.op': [0], '.dc': [4, 8], '.ac': [4], '.tran': [2, 3, 4], '.noise': [6, 7], '.sens': [1]};
// ngspice's name of a node in a subcircuit, x1.x2.n, as it is here: 1_2_n.
const inside = node => {
  const parts = node.trim().toLowerCase().split('.'), last = parts.pop();
  return parts.length && parts.every(x => x[0] === 'x') ? parts.map(x => `${x.slice(1)}_`).join('') + last : normNode(node.trim());
};
const probed = tok => inside(tok.match(/^v\s*\(\s*([^)]+?)\s*\)$/i)?.[1] ?? tok);

export function parseDeck(text) {
  let verilog = '';
  const raw = text.replace(/^[ \t]*\.verilog[ \t]*\r?\n([\s\S]*?)^[ \t]*\.endverilog[ \t]*$/gim, (all, body) => { verilog += body; return all.replace(/[^\n]/g, ''); }).split(/\r?\n/), digitalLines = [];
  const title = (raw[0] || 'untitled').trim();
  const joined = [];
  for (let idx = 1; idx < raw.length; idx++) {             // the first line is the title, whatever it says
    const line = raw[idx].split(/[;$]/)[0].trim();
    if (!line || line.startsWith('*')) continue;
    const last = joined.at(-1), more = last && /^\.model\b/i.test(last) && last.split('(').length > last.split(')').length && /^(\)|[A-Za-z_]\w*\s*=)/.test(line);       // brackets that are still open go on without a +
    if (more) joined.push(new Line(`${joined.at(-1)} ${line}`, joined.pop().at));
    else if (line.startsWith('+') && joined.length) joined.push(new Line(`${joined.at(-1)} ${line.slice(1).trim()}`, joined.pop().at));
    else joined.push(new Line(line, idx + 1));
  }
  const models = {}, analyses = [], ic = {}, options = {}, subckts = Object.create(null), topLines = [];
  const nodeset = {}, temps = {}, tempCard = {}, everywhere = new Set();
  let tran = {};
  let optimize = null, mc = null;
  // A model's name in the deck and its own: a subcircuit's has the instance before it if there is another of that name.
  const addModel = (given, scope, prefix = '') => {
    const line = fill(String(given), scope);
    const m = line.match(/\.model\s+(\S+)\s+([A-Za-z0-9_]+)(.*)$/i);
    if (!m) throw new Error(`Cannot parse the model: ${line}`);
    const name = m[1].toLowerCase(), made = {type: m[2].toLowerCase(), params: {}}, text = o => JSON.stringify([o.type, Object.entries(o.params).sort()]);
    const pair = /([A-Za-z_]\w*)\s*=\s*([^\s,()]+)/g, left = m[3].replace(pair, ' ').split(/[\s,()]+/).filter(Boolean);
    if (left.length && cards.known(made.type)) throw new Error(`Cannot parse '${left[0]}' in the model: ${line}`);
    made.params = cards.card(made.type, [...m[3].matchAll(pair)].map(kv => [kv[1].toLowerCase(), kv[2]]), v => parseVal(v, scope));
    const as = models[name] && text(models[name]) !== text(made) ? prefix + name : name;
    if (models[as] && text(models[as]) !== text(made)) throw new Error(`Unsupported: .model ${name} is given twice, differently`);
    models[as] = made;
    return [name, as];
  };
  const named = [];                                        // [line, node] of each node that a card names, to look for once the parts are read
  const opened = [], outside = [], same = (a, b) => JSON.stringify([a.ports, a.has, a.lines]) === JSON.stringify([b.ports, b.has, b.lines]);
  const around = () => opened.at(-1)?.inside ?? subckts;    // what a body sees: its own subcircuits, then those around its definition
  let ended = false;
  for (const line of joined) {
    const word = line.split(/\s+/)[0].toLowerCase();
    if (ended) located(line, () => { throw new Error(`Unsupported after .end: ${line}`); });
    if (word === '.end' && !opened.length) { ended = true; continue; }
    for (const o of opened) o.lines.push(String(line));
    located(line, () => {
      if (word === '.subckt') {
        const tail = line.search(TAIL), toks = (tail < 0 ? line : line.slice(0, tail)).trim().split(/\s+/).slice(1);
        if (!toks.length) throw new Error(`Cannot parse .subckt without a name: ${line}`);
        opened.push({name: toks[0].toLowerCase(), ports: toks.slice(1).map(normNode), has: tail < 0 ? {} : givenIn(line.slice(tail), line), body: [], inside: Object.create(around()), lines: []});       // one may stand in another
      } else if (word === '.ends') {
        const made = opened.pop();
        if (!made) throw new Error('Cannot parse .ends: no .subckt is open');
        const here = around();
        if (Object.hasOwn(here, made.name) && !same(here[made.name], made)) throw new Error(`Unsupported: .subckt ${made.name} is given twice, differently`);
        here[made.name] = made;
      } else (opened.at(-1)?.body ?? outside).push(line);
    });
  }
  if (opened.length) throw new Error(`Cannot parse .subckt ${opened.at(-1).name}: it needs an .ends`);
  const isParam = line => /^\.param(\s|$)/i.test(line);
  const params = resolve(Object.assign({}, ...outside.filter(isParam).map(line => located(line, () => givenIn(line.slice(6), line)))), {});
  for (const given of outside) located(given, () => {
    if (isParam(given)) return;
    if (/^\.model\b/i.test(given)) { addModel(given, params); return; }
    const line = given[0] === '.' ? new Line(fill(String(given), params), given.at) : given;
    if (line.startsWith('.')) {
      const toks = line.split(/\s+/), cmd = toks[0].toLowerCase();
      if (cmd in TAKES) {
        const n = toks.slice(1).filter(t => cmd !== '.tran' || t.toLowerCase() !== 'uic').length;
        if (!TAKES[cmd].includes(n)) throw new Error(`Cannot parse ${cmd} with ${n} values: ${line}`);
        if (cmd !== '.op' && analyses.some(a => a.kind === cmd.slice(1))) throw new Error(`Unsupported: a second ${cmd}: ${line}`);
      }
      if (cmd === '.option' || cmd === '.options') {
        for (const m of after(line, 1).matchAll(/([^\s=,]+)(?:\s*=\s*([^\s,]+))?/g)) {
          const k = m[1].toLowerCase(), v = (m[2] ?? '').toLowerCase();
          if (['temp', 'tnom', 'gmin'].includes(k)) temps[k] = parseVal(v, params);
          else if (k === 'method' ? !['trap', 'gear'].includes(v.slice(0, 4)) : k !== 'step' && !cards.OPTIONS.includes(k)) throw new Error(`Unsupported option ${k}${v && '='}${v}: ${line}`);
          options[k] = k === 'method' ? v.slice(0, 4) : v;
        }
      } else if (cmd === '.ic' || cmd === '.nodeset') {
        const pair = /v\s*\(\s*([^)]+?)\s*\)\s*=\s*([^\s,]+)/gi, left = after(line, 1).replace(pair, '').split(/[\s,]+/).filter(Boolean);
        if (left.length) throw new Error(`Unsupported in ${cmd}: ${left.join(' ')}`);
        for (const m of line.matchAll(pair)) { (cmd === '.ic' ? ic : nodeset)[inside(m[1])] = parseVal(m[2], params); named.push([line, inside(m[1])]); }
      } else if (cmd === '.temp') {
        if (toks.length !== 2) throw new Error(`Unsupported .temp with several temperatures: ${line}`);
        tempCard.temp = parseVal(toks[1], params);         // it beats .options temp, in either order
      } else if (cmd === '.global') toks.slice(1).forEach(n => everywhere.add(normNode(n)));
      else if (cmd === '.optimize' || cmd === '.optimise') {
        const more = parseOptimize(line, tok => parseVal(tok, params), normNode);
        optimize = {parts: [...(optimize?.parts ?? []), ...more.parts], targets: [...(optimize?.targets ?? []), ...more.targets]};
      } else if (cmd === '.mc') mc = parseMc(line, tok => parseVal(tok, params), (card, text) => parseTargets(card, text, tok => parseVal(tok, params), normNode));
      else if (['.digital', '.a2d', '.d2a'].includes(cmd)) digitalLines.push(line);
      else if (cmd === '.op') analyses.push({kind: 'op', args: []});
      else if (cmd === '.dc') {
        const a1 = [toks[1].toLowerCase(), parseVal(toks[2], params), parseVal(toks[3], params), parseVal(toks[4], params)];
        if (toks.length >= 9) a1.push(toks[5].toLowerCase(), parseVal(toks[6], params), parseVal(toks[7], params), parseVal(toks[8], params));
        analyses.push({kind: 'dc', args: a1, line});
      } else if (cmd === '.ac') analyses.push({kind: 'ac', args: [toks[1].toLowerCase(), Math.round(parseVal(toks[2], params)), parseVal(toks[3], params), parseVal(toks[4], params)]});
      else if (cmd === '.tran') {
        const more = toks.slice(3).filter(t => t.toLowerCase() !== 'uic').map(t => parseVal(t, params));
        tran = {start: more[0] ?? 0, max: more[1] ?? 0, uic: more.length < toks.length - 3};
        analyses.push({kind: 'tran', args: [parseVal(toks[1], params), parseVal(toks[2], params)]});
      } else if (cmd === '.noise') {
        analyses.push({kind: 'noise', line, args: [probed(toks[1]), toks[2].toLowerCase(), toks[3].toLowerCase(), Math.round(parseVal(toks[4], params)), parseVal(toks[5], params), parseVal(toks[6], params)]});
      } else if (cmd === '.sens') analyses.push({kind: 'sens', args: [probed(toks[1])]});
      else if (!OUTPUT.includes(cmd)) throw new Error(`Unsupported ${cmd}: ${line}`);
      if (cmd === '.noise' || cmd === '.sens') named.push([line, probed(toks[1])]);
      if (cmd === '.ac' || cmd === '.noise') {
        const [how, points, from, to] = analyses.at(-1).args.slice(-4);
        if (!['dec', 'oct', 'lin'].includes(how.slice(0, 3))) throw new Error(`Unsupported kind of sweep '${how}': ${line}`);
        if (!(points >= 1 && from > 0 && from <= to)) throw new Error(`${cmd} needs a point or more, and frequencies above zero that rise: ${line}`);
      }
    } else topLines.push(line);
  });

  const top = params, parseLine = given => located(given, () => {
    const params = given.params ?? top, line = String(given), toks = split(line), lead = 'EGFH'.includes(line[0].toUpperCase()) && /^[vi]=/i.test(toks[3] ?? '') ? 'B' : line[0].toUpperCase(), name = toks[0].toLowerCase(), nodes = n => toks.slice(1, 1 + n).map(normNode);
    if ('RCL'.includes(lead)) return {kind: lead, name, nodes: nodes(2), val: parseVal(toks[3], params), extra: tail(lead, toks.slice(4), params, line)};
    if (lead === 'K' && (toks.length > 4 || Math.abs(parseVal(toks[3], params)) > 1)) throw new Error(`Unsupported: K takes two inductors and a coupling of at most 1: ${line}`);
    if (lead === 'K') return {kind: 'K', name, nodes: [], ref: toks[1].toLowerCase(), ref2: toks[2].toLowerCase(), val: parseVal(toks[3], params)};
    if (lead === 'V' || lead === 'I') {
      const sp = parseSourceSpec(after(line, 3) || '0', params);
      return {kind: lead, name, nodes: nodes(2), val: sp.dc, ...sp};
    }
    if (lead === 'D') return {kind: 'D', name, nodes: nodes(2), model: (toks[3] || 'd_default').toLowerCase(), extra: tail('D', toks.slice(4), params, line)};
    if (lead === 'J') return {kind: 'J', name, nodes: nodes(3), model: (toks[4] || 'njf_default').toLowerCase(), extra: tail('J', toks.slice(5), params, line)};
    if (lead === 'M') {
      const at = modelAt(toks, lead, models), [nd, ng, ns] = nodes(3);
      return {kind: 'M', name, nodes: [nd, ng, ns, at === 5 ? normNode(toks[4]) : ns], model: toks[at].toLowerCase(), extra: tail('M', toks.slice(at + 1), params, line)};
    }
    if (lead === 'Q') {
      if (toks.length < 5) return {kind: 'Q', name, nodes: nodes(3), model: 'npn_default', extra: {}};
      const at = modelAt(toks, lead, models);
      return {kind: 'Q', name, nodes: nodes(at - 1), model: toks[at].toLowerCase(), extra: tail('Q', toks.slice(at + 1), params, line)};
    }
    if (lead === 'B') {
      const m = after(line, 3).trim().match(/^([vi])\s*=\s*(.+)$/i);
      if (!m) throw new Error(`A B source needs v=<expression> or i=<expression>: ${line}`);
      return {kind: 'B', name, nodes: nodes(2), ref: m[1].toLowerCase(), expr: expr.parse(m[2], params)};
    }
    if (lead === 'S' || lead === 'W') {
      const at = lead === 'S' ? 5 : 4, state = (toks[at + 1] ?? 'off').toLowerCase();
      if (!FLAGS.includes(state) || toks.length > at + 2) throw new Error(`Unsupported: a switch takes a model and ON or OFF: ${line}`);
      return {kind: 'S', name, nodes: nodes(at === 5 ? 4 : 2), model: toks[at].toLowerCase(), ref: at === 4 ? toks[3].toLowerCase() : '', extra: {on: state === 'on' ? 1 : 0}};
    }
    if (toks.length > ({E: 6, G: 6, F: 5, H: 5}[lead] ?? Infinity)) throw new Error(`Unsupported setting '${toks.at(-1)}': ${line}`);
    if (lead === 'E' || lead === 'G') return {kind: lead, name, nodes: [normNode(toks[1]), normNode(toks[2]), normNode(toks[3]), normNode(toks[4])], val: parseVal(toks[5], params)};
    if (lead === 'F' || lead === 'H') return {kind: lead, name, nodes: [normNode(toks[1]), normNode(toks[2])], ref: toks[3].toLowerCase(), val: parseVal(toks[4], params)};
    throw new Error(`Unsupported element: ${line}`);
  });

  // topElements keeps the lines as they stand, X blocks and all, for viewer/schematic.mjs.
  const topElements = [], elements = [], kinds = new Map();
  for (const line of topLines) {
    const block = line[0].toUpperCase() === 'X';
    const made = expandSubckts([line], subckts, models, everywhere, addModel, params).map(parseLine);
    located(line, () => { for (const el of made) { if (kinds.has(el.name)) throw new Error(`Unsupported: a second part is named ${el.name}`); kinds.set(el.name, el.kind); } });
    elements.push(...made);
    if (block) {
      const tail = line.search(TAIL), toks = (tail < 0 ? line : line.slice(0, tail)).trim().split(/\s+/), pos = toks.slice(1);
      topElements.push({kind: 'X', name: toks[0].toLowerCase(), nodes: pos.slice(0, -1).map(normNode), model: pos[pos.length - 1].toLowerCase()});
    } else topElements.push(...made.map(el => ({...el})));
  }

  for (const name of new Set(elements.map(e => e.model).filter(Boolean))) {
    if (name in models) cards.check(name, models[name]);
    else if (!name.endsWith('_default')) throw new Error(`Unknown .model '${name}'`);
  }
  for (const el of elements) if (el.kind === 'K') for (const ref of [el.ref, el.ref2]) if (kinds.get(ref) !== 'L') throw new Error(`Unknown inductor ${ref}, which ${el.name} couples`);
  const nodes = new Set(['0', ...elements.flatMap(e => e.nodes)]);
  for (const [line, node] of named) located(line, () => {
    if (!nodes.has(node)) throw new Error(`Unknown node ${node}: it is not in the circuit`);
    if (node === '0' && /^\.(sens|noise)\b/i.test(line)) throw new Error('Unsupported output v(0): ground has no noise and depends on nothing');
  });
  for (const {kind, args, line} of analyses) {
    if (kind === 'dc' || kind === 'noise') located(line, () => {
      const dc = kind === 'dc', swept = dc ? [[args[0], args[3]], ...(args.length > 4 ? [[args[4], args[7]]] : [])] : [[args[1], 1]];
      for (const [src, step] of swept) {
        if (!(dc ? ['V', 'I', 'R'] : ['V', 'I']).includes(kinds.get(src)) && !(dc && src === 'temp')) throw new Error(`Unknown source ${src} in .${kind}: it is not in the circuit`);
        if (step === 0) throw new Error('Cannot parse .dc: its step is zero');
      }
    });
    if (kind === 'tran') for (const el of elements) if (el.wave) el.wave = complete(el.wave, ...args);
  }
  const digital = digitalLines.length ? parseDigital(digitalLines, verilog, params) : null;
  // A driver is a source behind its output resistance.
  for (const {node, source, series, x, rout} of digital?.d2a ?? []) elements.push({kind: 'V', name: source, nodes: [`${node}#drive`, '0'], val: x, dc: x, acMag: 0, acPhase: 0, wave: null}, {kind: 'R', name: series, nodes: [`${node}#drive`, node], val: rout});
  if (digital && (optimize || mc)) throw new Error('.optimize and .mc do not run with .digital');
  if (!analyses.length) analyses.push({kind: 'op', args: []});
  Object.assign(temps, tempCard);
  const [temp, tnom] = ['temp', 'tnom'].map(k => (k in temps ? temps[k] + cards.ZERO_C : TEMP_K));
  return {title, nodeset, temp, tnom, gmin: temps.gmin ?? GMIN_DEFAULT, tran, elements, topElements, subckts, models, analyses, params, ic, options, optimize, mc, digital};
}

function pnjlim(vnew, vold, vt, vcrit) {
  if (vnew > vcrit && Math.abs(vnew - vold) > 2 * vt) {
    if (vold > 0) {
      const arg = 1 + (vnew - vold) / vt;
      return arg > 0 ? vold + vt * Math.log(arg) : vcrit;
    }
    return vt * Math.log(vnew / vt);
  }
  return vnew;
}

export function computeFFT(time, values) {
  // Resample onto uniform power-of-2 Hann-windowed grid (N <= 1024) and run Cooley-Tukey radix-2 FFT
  const nRaw = time.length;
  if (nRaw < 8) return {freq: new Float64Array(0), magDb: new Float64Array(0), thdPct: 0, f0: 0};
  let N = 512;
  if (nRaw >= 1024) N = 1024;
  else if (nRaw < 256) N = 128;
  const t0 = time[Math.floor(nRaw * 0.15)], t1 = time[nRaw - 1], span = Math.max(1e-18, t1 - t0), dt = span / N;
  const re = new Float64Array(N), im = new Float64Array(N);
  let mean = 0;
  const samples = new Float64Array(N);
  let j = 0;
  for (let i = 0; i < N; i++) {
    const t = t0 + i * dt;
    while (j < nRaw - 2 && time[j + 1] < t) j++;
    const denom = time[j + 1] - time[j] || 1;
    const y = values[j] + (values[j + 1] - values[j]) * ((t - time[j]) / denom);
    samples[i] = y; mean += y;
  }
  mean /= N;
  for (let i = 0; i < N; i++) {
    const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
    re[i] = (samples[i] - mean) * w * 2;
  }
  // Bit-reversal
  for (let i = 1, k = 0; i < N; i++) {
    let bit = N >> 1;
    for (; k & bit; bit >>= 1) k ^= bit;
    k ^= bit;
    if (i < k) { let t = re[i]; re[i] = re[k]; re[k] = t; }
  }
  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wlr = Math.cos(ang), wli = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let wr = 1, wi = 0;
      for (let k = 0; k < len / 2; k++) {
        const uR = re[i + k], uI = im[i + k];
        const vR = re[i + k + len / 2] * wr - im[i + k + len / 2] * wi;
        const vI = re[i + k + len / 2] * wi + im[i + k + len / 2] * wr;
        re[i + k] = uR + vR; im[i + k] = uI + vI;
        re[i + k + len / 2] = uR - vR; im[i + k + len / 2] = uI - vI;
        const nwr = wr * wlr - wi * wli; wi = wr * wli + wi * wlr; wr = nwr;
      }
    }
  }
  const half = N >> 1;
  const freq = new Float64Array(half), mag = new Float64Array(half), magDb = new Float64Array(half);
  let kFund = 1, maxMag = 0;
  for (let k = 0; k < half; k++) {
    freq[k] = k / span;
    mag[k] = Math.hypot(re[k], im[k]) / N;
    magDb[k] = 20 * Math.log10(Math.max(1e-12, mag[k]));
    if (k >= 1 && mag[k] > maxMag) { maxMag = mag[k]; kFund = k; }
  }
  let harmSq = 0;
  for (let h = 2; h <= 9; h++) {
    const kh = h * kFund;
    if (kh + 1 < half) {
      const mh = Math.max(mag[kh - 1], mag[kh], mag[kh + 1]);
      harmSq += mh * mh;
    }
  }
  const thdPct = maxMag > 1e-9 ? (100 * Math.sqrt(harmSq)) / maxMag : 0;
  return {freq, magDb, thdPct, f0: freq[kFund], fundV: maxMag};
}

// ngspice's .ac/.noise grid: DEC is respaced to land on fstop, OCT steps by exactly 2^(1/pts), LIN is even.
function freqGrid(kind, pts, fstart, fstop) {
  if (fstart === fstop || (kind.startsWith('lin') && pts < 2)) return Float64Array.of(fstart);
  const ratio = fstop / fstart;
  if (kind.startsWith('dec')) {
    const n = Math.max(1, Math.floor(pts * Math.log10(ratio) + 1e-9));
    return Float64Array.from({length: n + 1}, (_, i) => fstart * ratio ** (i / n));
  }
  if (kind.startsWith('oct')) {
    const n = Math.max(1, Math.floor(pts * Math.log2(ratio) + 1e-9));
    return Float64Array.from({length: n + 1}, (_, i) => fstart * 2 ** (i / pts));
  }
  return Float64Array.from({length: pts}, (_, i) => fstart + (i / (pts - 1)) * (fstop - fstart));
}

// The series resistances of each device as resistors to internal nodes, which are named name#terminal.
function withTerminalResistors(deck) {
  const elements = deck.elements.flatMap(el => {
    const mp = deck.models[el.model]?.params || {}, added = [];
    let nodes = [...el.nodes];
    for (const [param, i, terminal] of cards.SERIES[el.kind] ?? []) {
      const r = cards.series(el.kind, param, mp, el.extra);
      if (!(r > 0)) continue;
      nodes[i] = `${el.name}#${terminal}`;
      added.push({kind: 'R', name: `${el.name}#${param}`, nodes: [el.nodes[i], nodes[i]], val: r});
    }
    const split = el.kind === 'Q' && (mp.xcjc ?? 1) < 1;
    if (split) nodes = [...nodes.slice(0, 3), nodes[3] ?? '0', el.nodes[1]];       // the outer part of CJC starts at the base terminal
    return added.length || split ? [...added, {...el, nodes}] : [el];
  });
  return {...deck, elements};
}

// Nodes with no DC path to ground. Nothing would fix their potential, so they get GMIN to ground.
function afloat(elements) {
  const parent = new Map(), root = n => { while (parent.has(n)) n = parent.get(n); return n; }, all = new Set();
  for (const {kind, nodes: n, ref} of elements) {
    n.forEach(m => all.add(m));
    const joined = kind === 'M' ? [n[0], n[2], n[3]] : 'CIGFK'.includes(kind) || (kind === 'B' && ref !== 'v') ? [] : 'ESB'.includes(kind) ? n.slice(0, 2) : kind === 'Q' ? n.slice(0, 3) : n;
    for (const m of joined.slice(1)) { const a = root(m), b = root(joined[0]); if (a !== b) parent.set(a, b); }
  }
  return [...all].filter(n => root(n) !== root('0'));
}

// Run a deck. A .optimize line sizes its parts first; {sized: true} says that has been done already.
export function simulate(deckOrText, gmin = undefined, {sized = false} = {}) {
  let deck = typeof deckOrText === 'string' ? parseDeck(deckOrText) : deckOrText, found = null;
  if (deck.optimize && !sized) ({deck, result: found} = optimize(deck));
  const results = circuit(deck, gmin).analyse();
  if (found) results.optimize = found;
  return results;
}

// One deck's equations. Element values may be changed between calls if reset() follows.
// With only (a string of element letters), evalFJ and buildAcReactive stamp just those; the unknowns stay the same.
export function circuit(deck, gmin = deck.gmin ?? GMIN_DEFAULT, {only = null} = {}) {
  deck = withTerminalResistors(deck);
  const stamped = only ? deck.elements.filter(e => only.includes(e.kind)) : deck.elements;
  const allNodes = [...new Set(deck.elements.flatMap(el => el.nodes))].filter(n => n !== '0');
  const nodes = allNodes.filter(n => !n.includes('#')), internal = allNodes.filter(n => n.includes('#')); // internal nodes follow the deck's own
  const nodeIdx = Object.fromEntries([...nodes, ...internal].map((n, i) => [n, i]));
  const nNodes = allNodes.length;
  const branchElems = deck.elements.filter(e => 'VLEH'.includes(e.kind) || (e.kind === 'B' && e.ref === 'v'));
  const branchIdx = Object.fromEntries(branchElems.map((e, k) => [e.name, nNodes + k]));
  const elemByName = Object.fromEntries(deck.elements.map(e => [e.name, e]));
  const couplings = deck.elements.filter(e => e.kind === 'K');
  const dim = nNodes + branchElems.length;
  let {temp = TEMP_K} = deck;                              // only a sweep of it changes it
  const {tnom = TEMP_K, nodeset = {}, tran: tranSet = {}} = deck, leaky = afloat(deck.elements).map(n => nodeIdx[n]);
  const linear = !deck.elements.some(e => 'DQJMB'.includes(e.kind)), switches = deck.elements.filter(e => e.kind === 'S');
  let closed = {}, shunt = 0;                             // the switches' states, and a conductance from every node to ground while solveNR feels its way
  const restSwitches = () => { closed = Object.fromEntries(switches.map(e => [e.name, e.extra.on > 0])); };
  restSwitches();
  for (const el of deck.elements) {
    for (const {kind, a, b} of el.expr ? expr.probes(el.expr) : []) for (const n of [a, b]) {
      if (n && normNode(n) !== '0' && !(n in (kind === 'i' ? branchIdx : nodeIdx))) throw new Error(`Unknown ${kind}(${n}), which ${el.name} reads: it is not in the circuit`);
    }
    if ('FHS'.includes(el.kind) && el.ref && !(el.ref in branchIdx)) throw new Error(`Unknown source ${el.ref}, whose current ${el.name} senses: it is not in the circuit`);
  }

  // Every matrix here shares one sparsity pattern, so one pivot order serves every solve until a pivot gets too small.
  const pattern = new Pattern(dim), jac = new Accumulator(pattern), lu = new SparseLU(pattern);
  const memos = [], reset = () => memos.forEach(m => m.clear());
  const memo = fn => { const seen = new Map(); memos.push(seen); return key => { let v = seen.get(key); if (!v) seen.set(key, v = fn(key)); return v; }; };
  // From here on a node is its index, looked up once per circuit; ground is -1.
  const places = new Map(deck.elements.map(el => [el, el.nodes.map(n => nodeIdx[n] ?? -1)])), at = el => places.get(el), stampedAt = stamped.map(at);
  const vNode = (x, i) => (i < 0 ? 0 : x[i]);
  const modelOf = (el, type) => deck.models[el.model] ?? {type, params: {}}, tempOf = el => cards.temperature(el.extra, temp);
  const diodeParams = memo(el => cards.diode(modelOf(el, 'd').params, el.extra, temp, tnom));
  const mosSize = el => cards.mosSize(modelOf(el, 'nmos').params, el.extra);
  const mosParams = memo(el => cards.mos(modelOf(el, 'nmos'), el.extra, temp, tnom));
  const jfetParams = memo(el => cards.jfet(modelOf(el, 'njf'), el.extra, temp, tnom));
  const bjtParams = memo(el => cards.bjt(modelOf(el, 'npn'), el.extra, temp, tnom));
  // A resistor's, capacitor's or inductor's value at the circuit's temperature.
  const valueScale = memo(el => { const m = el.extra.m ?? 1; return [cards.passive(el.extra, temp, tnom), el.kind === 'C' ? m : 1 / m]; });
  const valueOf = el => { if (!el.extra) return el.val; const s = valueScale(el); return el.val * s[0] * s[1]; };
  // Current, conductance, charge and capacitance.
  const diodeAt = (el, x) => { const p = diodeParams(el); return SEL.diode_all(vNode(x, at(el)[0]) - vNode(x, at(el)[1]), ...p.junction, gmin, ...p.rest); };
  // The bulk-drain and bulk-source junctions as [tag, node, forward voltage, parameters]. One with both ends on the same node carries nothing.
  const bulkJunctions = (el, x) => {
    const {pol, bulk} = mosParams(el), [nd, , ns, nb] = at(el); const out = [];
    if (nd !== nb) out.push(['bd', nd, pol * (vNode(x, nb) - vNode(x, nd)), bulk[0]]);
    if (ns !== nb) out.push(['bs', ns, pol * (vNode(x, nb) - vNode(x, ns)), bulk[1]]);
    return out;
  };
  // Charge and capacitance of a bulk junction: bottom and sidewall.
  const bulkCharge = (v, [, , bottom, pb, mj, side, mjsw]) => {
    let q = 0, c = 0;
    for (const [cj, m] of [[bottom, mj], [side, mjsw]]) if (cj > 0) { q += SEL.diode_q(v, 0, 1, 0, cj, pb, m); c += SEL.diode_c(v, 0, 1, 0, cj, pb, m); }
    return [q, c];
  };
  // The gate capacitances that follow from TOX, as [tag, node, capacitance].
  const meyer = (el, x) => {
    const m = mosParams(el);
    if (m.ekv || !m.charge) return [];
    const [nd, , ns, nb] = at(el), [vg, vd, vs, vb] = mosBias(el, x, m.pol), c = SEL.mos_meyer(vg - vs, vd - vs, vb - vs, ...m.charge);
    return [['mgs', ns, c[0]], ['mgd', nd, c[1]], ['mgb', nb, c[2]]];
  };
  // Whether a switch wants to be closed, its distance past the level that decides, and the size of that level.
  const switchAt = (el, x) => {
    const mp = modelOf(el, 'sw').params, [level, width] = el.ref ? [mp.it ?? 0, mp.ih ?? 0] : [mp.vt ?? 0, mp.vh ?? 0];
    const now = el.ref ? x[branchIdx[el.ref]] : vNode(x, at(el)[2]) - vNode(x, at(el)[3]), edge = closed[el.name] ? level - width : level + width;
    return [now > edge || (closed[el.name] && now === edge), now - edge, Math.max(Math.abs(now), Math.abs(edge))];
  };
  const switchG = el => { const mp = modelOf(el, 'sw').params; return 1 / (closed[el.name] ? mp.ron ?? 1 : mp.roff ?? 1 / gmin); };
  // A B source's value and its derivatives as [unknown, slope].
  const exprAt = (el, x, t) => {
    const place = (kind, n) => (kind === 'i' ? branchIdx[n] : nodeIdx[normNode(n)] ?? -1), read = (kind, n) => { const i = place(kind, n); return i < 0 ? 0 : x[i]; };
    const [val, slopes] = expr.evaluate(el.expr, read, t ?? 0);
    return [val, [...slopes].map(([k, g]) => [place(k[0], k.slice(2)), g]).filter(([i]) => i >= 0)];
  };
  // pol * [Vg, Vd, Vs, Vb], and the nodes in the same order.
  const mosNodes = el => [at(el)[1], at(el)[0], at(el)[2], at(el)[3]];
  const mosBias = (el, x, pol) => mosNodes(el).map(n => pol * vNode(x, n));
  // Drain current and its derivatives by the gate, drain, source and bulk voltages.
  const mosChannel = (el, x) => {
    const m = mosParams(el), v = mosBias(el, x, m.pol);
    if (m.ekv) {
      const [ids, ...g] = SEL.ekv_channel(...v, ...m.channel);
      return [m.pol * ids, g];
    }
    const c = m.channel, [ids, gm, gds, gmb] = SEL.mos_channel(v[0] - v[2], v[1] - v[2], v[3] - v[2], c[0], c[1], c[2], c[3], c[4]);
    return [m.pol * ids, [gm, gds, -(gm + gds + gmb), gmb]];
  };
  // Flicker noise as [a, b]: density a / f^b in A^2/Hz, from the model's KF and AF.
  const flicker = (el, current) => {
    const mp = deck.models[el.model]?.params || {};
    return [(mp.kf ?? 0) * Math.abs(current) ** (mp.af ?? 1), 1];
  };
  // Channel noise: thermal density in A^2/Hz, then flicker as above.
  const mosNoise = (el, x) => {
    const m = mosParams(el), [ids, [gm]] = mosChannel(el, x), mp = deck.models[el.model]?.params || {}, nlev = mp.nlev ?? 2;
    let thermal = (8 / 3) * BOLTZMANN_K * tempOf(el) * Math.abs(gm);
    if (m.ekv) {
      const [vt, phi, gam, beta, , eta, , ut] = m.channel;
      thermal = 4 * BOLTZMANN_K * tempOf(el) * SEL.ekv_gn(...mosBias(el, x, m.pol), vt, phi, gam, beta, eta, ut);
    } else if (nlev === 3) {
      const [vg, vd, vs, vb] = mosBias(el, x, m.pol), [vt, kp, , gam, phi] = m.channel;
      thermal = (8 / 3) * BOLTZMANN_K * tempOf(el) * SEL.mos_gn(vg - vs, vd - vs, vb - vs, vt, kp, gam, phi);
    }
    const [w, l, coxArea] = mosSize(el), cox = coxArea || EPS_OX / 1e-7; // SPICE assumes 100 nm of oxide if not told
    if (nlev >= 2) return [thermal, ((mp.kf ?? 0) * gm * gm) / (cox * w * l), mp.af ?? 1];
    const [a, b] = flicker(el, ids);
    return [thermal, a / (cox * l * (nlev === 1 ? w : l)), b];
  };
  // The two gate junctions as [gate, other terminal, IS, kT/q, zero-bias capacitance, PB].
  const jfetGate = el => { const [nd, ng, ns] = at(el), [Is, ut, cgs, cgd, pb] = jfetParams(el).gate; return [[ng, ns, Is, ut, cgs, pb], [ng, nd, Is, ut, cgd, pb]]; };
  // The nodes of a BJT's substrate junction: the substrate, and the collector or (in a lateral device) the base.
  const substrate = el => [at(el)[3] ?? -1, at(el)[bjtParams(el).lateral ? 1 : 0]];
  // Every charge of a BJT as [tag, from, to, charge, [[c1, c2, dq/dv(c1, c2)], ...]].
  const bjtCharges = (el, x) => {
    const p = bjtParams(el), [nc, nb, ne, , outer = nb] = at(el), out = [];
    if (p.be) { const [q, cBe, cBc] = SEL.bjt_base_charge(...bjtBias(el, x, p.pol), ...p.be); out.push(['be', nb, ne, p.pol * q, [[nb, ne, cBe], [nb, nc, cBc]]]); }
    for (const [tag, n1, n2, a] of [['bc', nb, nc, p.bc], ['bx', outer, nc, p.outer], ['cs', ...substrate(el), p.substrate]]) {
      if (!a) continue;
      const pol = tag === 'cs' && p.lateral ? -p.pol : p.pol, u = pol * (vNode(x, n1) - vNode(x, n2)), plain = tag === 'cs' && a[5] === 0;       // MJS = 0: a plain capacitor
      out.push([tag, n1, n2, plain ? a[3] * pol * u : pol * SEL.diode_q(u, ...a), [[n1, n2, plain ? a[3] : SEL.diode_c(u, ...a)]]]);
    }
    return out;
  };
  // pol * [Vbe, Vbc]
  const bjtBias = (el, x, pol) => {
    const vc = vNode(x, at(el)[0]), vb = vNode(x, at(el)[1]), ve = vNode(x, at(el)[2]);
    return [pol * (vb - ve), pol * (vb - vc)];
  };

  // Current g * (v(c1) - v(c2)) flowing from n1 to n2.
  let flows = null;                                       // a list to note each stamp in, five numbers each, for singular()
  const stampGm = (J, i1, i2, j1, j2, g) => {
    flows?.push(i1, i2, j1, j2, g);
    if (i1 >= 0) { if (j1 >= 0) J.add(i1, j1, g); if (j2 >= 0) J.add(i1, j2, -g); }
    if (i2 >= 0) { if (j1 >= 0) J.add(i2, j1, -g); if (j2 >= 0) J.add(i2, j2, g); }
  };

  // Notes a current from i1 to i2 with a slope g[k] by each unknown to[k]. Slopes by voltages that add up to about nothing are noted as slopes by the
  // voltages between those nodes: a sum would forget the GMIN that may be all that holds them.
  const noteSlopes = (i1, i2, to, g) => {
    const last = to[to.length - 1], between = to.length > 1 && to.every(j => j < nNodes);
    to.forEach((j, k) => flows.push(i1, i2, j, between ? last : -1, g[k]));
    if (between) flows.push(i1, i2, last, -1, g.reduce((a, b) => a + b, 0));
  };

  function evalFJ(x, t = null, dcOverrides = null, tranCtx = null, held = null) {
    const f = new Float64Array(dim), J = jac.clear(), state = {}, timed = t !== null || !!tranCtx; // only .tran reads the charges
    for (const i of leaky) { f[i] += gmin * x[i]; stampGm(J, i, -1, i, -1, gmin); }
    if (shunt) for (let i = 0; i < nNodes; i++) { f[i] += shunt * x[i]; J.add(i, i, shunt); }
    for (const [n, v] of Object.entries(held ?? {})) if (n in nodeIdx) { const i = nodeIdx[n]; f[i] += 1e6 * (x[i] - v); stampGm(J, i, -1, i, -1, 1e6); }
    const stampG = (i1, i2, g) => {
      flows?.push(i1, i2, i1, i2, g);
      if (i1 >= 0) J.add(i1, i1, g);
      if (i2 >= 0) J.add(i2, i2, g);
      if (i1 >= 0 && i2 >= 0) { J.add(i1, i2, -g); J.add(i2, i1, -g); }
    };
    const stampBranch = (i1, i2, bi) => {                 // its current, and the voltage across it in its own row
      flows?.push(i1, i2, bi, -1, 1, bi, -1, i1, i2, 1);
      if (i1 >= 0) { J.add(i1, bi, 1); J.add(bi, i1, 1); }
      if (i2 >= 0) { J.add(i2, bi, -1); J.add(bi, i2, -1); }
    };
    const addI = (i1, i2, cur) => {
      if (i1 >= 0) f[i1] += cur;
      if (i2 >= 0) f[i2] -= cur;
    };
    const stampLinCap = (key, n1, n2, cval) => {
      if (cval <= 0 || !timed) return;
      const dv = vNode(x, n1) - vNode(x, n2), qNow = cval * dv;
      state[`q:${key}`] = qNow;
      if (tranCtx) {
        const ag0 = tranCtx.ag0, icNow = ag0 * qNow + tranCtx.hist[`q:${key}`];
        state[`i:${key}`] = icNow; addI(n1, n2, icNow); stampG(n1, n2, ag0 * cval);
      } else state[`i:${key}`] = 0;
    };

    // Nonlinear charge qNow from n1 to n2; caps lists [c1, c2, dq/dv(c1, c2)].
    const stampCharge = (key, n1, n2, qNow, caps) => {
      if (!timed) return;
      state[`q:${key}`] = qNow; state[`i:${key}`] = 0;
      state[`s:${key}`] = caps.reduce((a, [, , c]) => a + Math.abs(c), 0); state[`u:${key}`] = Math.abs(vNode(x, n1) - vNode(x, n2));
      if (!tranCtx) return;
      const ag0 = tranCtx.ag0, iNow = ag0 * qNow + tranCtx.hist[`q:${key}`];
      state[`i:${key}`] = iNow; addI(n1, n2, iNow);
      for (const [c1, c2, cap] of caps) stampGm(J, n1, n2, c1, c2, ag0 * cap);
    };

    const indFlux = {};
    for (const el of inductors) indFlux[el.name] = valueOf(el) * x[branchIdx[el.name]];
    for (const kel of couplings) {
      const l1 = elemByName[kel.ref], l2 = elemByName[kel.ref2];
      const mv = kel.val * Math.sqrt(Math.max(0, valueOf(l1) * valueOf(l2)));
      indFlux[l1.name] += mv * x[branchIdx[l2.name]];
      indFlux[l2.name] += mv * x[branchIdx[l1.name]];
    }

    for (let e = 0; e < stamped.length; e++) {
      const el = stamped[e], k = el.kind, p = stampedAt[e], i1 = p[0], i2 = p[1];
      if (k === 'R') {
        const g = 1 / ohms(valueOf(el));
        addI(i1, i2, g * (vNode(x, i1) - vNode(x, i2)));
        stampG(i1, i2, g);
      } else if (k === 'I') {
        const iv = dcOverrides && el.name in dcOverrides ? dcOverrides[el.name] : t !== null && el.wave ? evalWave(el.wave, t) : el.dc;
        addI(i1, i2, iv);
      } else if (k === 'V') {
        const bi = branchIdx[el.name];
        const vv = dcOverrides && el.name in dcOverrides ? dcOverrides[el.name] : t !== null && el.wave ? evalWave(el.wave, t) : el.dc;
        const ib = x[bi];
        addI(i1, i2, ib); stampBranch(i1, i2, bi);
        f[bi] += vNode(x, i1) - vNode(x, i2) - vv;
      } else if (k === 'E') {
        const bi = branchIdx[el.name];
        const ic1 = p[2], ic2 = p[3], ib = x[bi];
        addI(i1, i2, ib); stampBranch(i1, i2, bi);
        stampGm(J, bi, -1, ic1, ic2, -el.val);
        f[bi] += (vNode(x, i1) - vNode(x, i2)) - el.val * (vNode(x, p[2]) - vNode(x, p[3]));
      } else if (k === 'G') {
        const gm = el.val;
        addI(i1, i2, gm * (vNode(x, p[2]) - vNode(x, p[3])));
        stampGm(J, i1, i2, p[2], p[3], gm);
      } else if (k === 'F') {
        const bs = branchIdx[el.ref], gain = el.val;
        addI(i1, i2, gain * x[bs]);
        stampGm(J, i1, i2, bs, -1, gain);
      } else if (k === 'H') {
        const bi = branchIdx[el.name], bs = branchIdx[el.ref], ib = x[bi];
        addI(i1, i2, ib); stampBranch(i1, i2, bi);
        stampGm(J, bi, -1, bs, -1, -el.val);
        f[bi] += (vNode(x, i1) - vNode(x, i2)) - el.val * x[bs];
      } else if (k === 'C') {
        stampLinCap(el.name, i1, i2, valueOf(el));
      } else if (k === 'L') {
        const bi = branchIdx[el.name];
        const il = x[bi], dv = vNode(x, i1) - vNode(x, i2), phiNow = indFlux[el.name];
        state[`phi:${el.name}`] = phiNow; state[`v:${el.name}`] = dv;
        addI(i1, i2, il); stampBranch(i1, i2, bi);
        if (tranCtx) {
          f[bi] += dv - (tranCtx.ag0 * phiNow + tranCtx.hist[`phi:${el.name}`]);
          stampGm(J, bi, -1, bi, -1, -(tranCtx.ag0 * valueOf(el)));
        } else f[bi] += dv;
      } else if (k === 'D') {
        const [id, gd, q, c] = diodeAt(el, x);
        addI(i1, i2, id); stampG(i1, i2, gd);
        if (diodeParams(el).charged) stampCharge(el.name, i1, i2, q, [[i1, i2, c]]);
      } else if (k === 'S') {
        const g = switchG(el);
        addI(i1, i2, g * (vNode(x, i1) - vNode(x, i2))); stampG(i1, i2, g);
      } else if (k === 'B') {
        const [val, slopes] = exprAt(el, x, t), ends = [[i1, 1], [i2, -1]], note = (r1, r2, sign) => flows && noteSlopes(r1, r2, [...slopes].map(([col]) => col), [...slopes].map(([, g]) => sign * g));
        let rows = ends;
        if (el.ref === 'i') { addI(i1, i2, val); note(i1, i2, 1); }
        else {
          const bi = branchIdx[el.name];
          addI(i1, i2, x[bi]);
          f[bi] += vNode(x, i1) - vNode(x, i2) - val;
          stampBranch(i1, i2, bi); note(bi, -1, -1);
          rows = [[bi, -1]];
        }
        for (const [row, sign] of rows) if (row >= 0) for (const [col, g] of slopes) J.add(row, col, sign * g);
      } else if (k === 'M') {
        const [nd, ng, ns, nb] = p, {pol, ekv, charge, cgs, cgd, cgb} = mosParams(el), gdsb = mosNodes(el);
        const [ids, g] = mosChannel(el, x);
        addI(nd, ns, ids);
        for (const [tag, n, v, a] of bulkJunctions(el, x)) {        // as in SPICE, with gmin across each
          const [ij, gj] = SEL.diode_iv(v, a[0], a[1], ...NO_BREAKDOWN, gmin);
          addI(nb, n, pol * ij); stampG(nb, n, gj);
          if (timed && (a[2] > 0 || a[5] > 0)) { const [q, c] = bulkCharge(v, a); stampCharge(`${el.name}:${tag}`, nb, n, pol * q, [[nb, n, c]]); }
        }
        for (let i = 0; i < 4; i++) for (const [n, sign] of [[nd, 1], [ns, -1]]) if (n >= 0 && gdsb[i] >= 0) J.add(n, gdsb[i], sign * g[i]);
        if (flows) noteSlopes(nd, ns, gdsb, g);
        if (ekv && charge) {
          const qc = SEL.ekv_charge(...mosBias(el, x, pol), ...charge); // four charges, then dQ_i / dV_j by rows
          for (let i = 0; i < 4; i++) stampCharge(`${el.name}:q${'gdsb'[i]}`, gdsb[i], -1, pol * qc[i], gdsb.map((n, j) => [n, -1, qc[4 + 4 * i + j]]));
        }
        if (timed) for (const [tag, n, c] of meyer(el, x)) {
          // Not a charge of the voltages: as in SPICE, each step adds the mean capacitance times the change in voltage.
          const key = `${el.name}:${tag}`, v = vNode(x, ng) - vNode(x, n), was = tranCtx?.state ?? {[`m:${key}`]: v, [`c:${key}`]: c, [`q:${key}`]: c * v}, mean = 0.5 * (c + was[`c:${key}`]);
          stampCharge(key, ng, n, was[`q:${key}`] + mean * (v - was[`m:${key}`]), [[ng, n, mean]]);
          state[`m:${key}`] = v; state[`c:${key}`] = c;
        }
        stampLinCap(`${el.name}:gs`, ng, ns, cgs);
        stampLinCap(`${el.name}:gd`, ng, nd, cgd);
        stampLinCap(`${el.name}:gb`, ng, nb, cgb);
      } else if (k === 'J') {
        const [nd, ng, ns] = p, {pol, channel: [vto, beta, lam]} = jfetParams(el);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const ids = pol * SEL.jfet_ids(vgs, vds, vto, beta, lam, 0);
        const gm = SEL.jfet_gm(vgs, vds, vto, beta, lam, 0), gds = SEL.jfet_gds(vgs, vds, vto, beta, lam, 0);
        addI(nd, ns, ids);
        flows?.push(nd, ns, ng, ns, gm, nd, ns, nd, ns, gds);
        if (nd >= 0) { J.add(nd, nd, gds); if (ng >= 0) J.add(nd, ng, gm); if (ns >= 0) J.add(nd, ns, -(gm + gds)); }
        if (ns >= 0) { J.add(ns, ns, gm + gds); if (nd >= 0) J.add(ns, nd, -gds); if (ng >= 0) J.add(ns, ng, -gm); }
        jfetGate(el).forEach(([n1, n2, Is, ut, cj0, pb], g) => {
          const vj = pol * (vNode(x, n1) - vNode(x, n2)), [ij, gj] = SEL.diode_iv(vj, Is, ut, ...NO_BREAKDOWN, gmin);
          addI(n1, n2, pol * ij); stampG(n1, n2, gj);
          if (cj0 > 0) stampCharge(`${el.name}:${g ? 'gd' : 'gs'}`, n1, n2, pol * SEL.diode_q(vj, Is, ut, 0, cj0, pb, 0.5), [[n1, n2, SEL.diode_c(vj, Is, ut, 0, cj0, pb, 0.5)]]);
        });
      } else if (k === 'Q') {
        const [nc, nb, ne] = p, {pol, currents} = bjtParams(el), [sub, body] = substrate(el);
        const [ic, ib, icBe, icBc, ibBe, ibBc] = SEL.bjt_currents(...bjtBias(el, x, pol), ...currents, gmin);
        for (const [n, cur, gBe, gBc] of [[nc, ic, icBe, icBc], [nb, ib, ibBe, ibBc]]) {
          addI(n, ne, pol * cur); stampGm(J, n, ne, nb, ne, gBe); stampGm(J, n, ne, nb, nc, gBc);
        }
        addI(sub, body, gmin * (vNode(x, sub) - vNode(x, body))); stampG(sub, body, gmin);
        if (timed) for (const [tag, n1, n2, q, caps] of bjtCharges(el, x)) stampCharge(`${el.name}:${tag}`, n1, n2, q, caps);
      }
    }
    if (tranCtx) {
      for (const kel of couplings) {
        const l1 = elemByName[kel.ref], l2 = elemByName[kel.ref2];
        const mv = kel.val * Math.sqrt(Math.max(0, valueOf(l1) * valueOf(l2)));
        const b1 = branchIdx[l1.name], b2 = branchIdx[l2.name];
        stampGm(J, b1, -1, b2, -1, -(tranCtx.ag0 * mv));
        stampGm(J, b2, -1, b1, -1, -(tranCtx.ag0 * mv));
      }
    }
    return {f, J, state};
  }

  const junctioned = deck.elements.filter(el => 'DQJM'.includes(el.kind)), inductors = deck.elements.filter(el => el.kind === 'L');
  function limitStep(xOld, dx) {
    const xTry = xOld.map((v, i) => v + dx[i]);
    let scale = 1;
    // Junction from n1 to n2 (pol -1: from n2 to n1), as SPICE's pnjlim has it, with breakdown past bv.
    const junction = (n1, n2, pol, Is, nVt, bv = 0, ibv = 0) => {
      const crit = I => nVt * Math.log(nVt / (Math.SQRT2 * Math.max(1e-30, I)));
      const vold = pol * (vNode(xOld, n1) - vNode(xOld, n2)), vnew = pol * (vNode(xTry, n1) - vNode(xTry, n2));
      let vlim = pnjlim(vnew, vold, nVt, crit(Is));
      if (bv > 0 && -vnew - bv > 0) vlim = -(pnjlim(-vnew - bv, -vold - bv, nVt, crit(ibv)) + bv);
      if (Math.abs(vnew - vold) > 1e-12) scale = Math.min(scale, Math.abs(vlim - vold) / Math.abs(vnew - vold));
    };
    for (const el of junctioned) {
      const [a, b, c, d] = at(el);
      if (el.kind === 'D') { const [Is, nVt, bv, ibv, has] = diodeParams(el).junction; junction(a, b, 1, Is, nVt, has ? bv : 0, ibv); }
      else if (el.kind === 'Q') { const {pol, currents: [Is, nf, nr]} = bjtParams(el); junction(b, c, pol, Is, nf); junction(b, a, pol, Is, nr); }
      else if (el.kind === 'J') { const {pol, gate: [Is, ut]} = jfetParams(el); junction(b, c, pol, Is, ut); junction(b, a, pol, Is, ut); }
      else if (el.kind === 'M') { const {pol, bulk} = mosParams(el); [a, c].forEach((n, i) => { if (n !== d && bulk[i][0] > 0) junction(d, n, pol, bulk[i][0], bulk[i][1]); }); }
    }
    const s = Math.max(1e-9, scale);
    return xOld.map((v, i) => v + s * dx[i]);
  }

  // The circuit's solution. In .tran the switches stay as they are; otherwise they settle here.
  function solveNR(xInit = null, t = null, dcOverrides = null, tranCtx = null, applyIc = false, maxIter = 130) {
    const held = applyIc ? deck.ic : null;
    if (!xInit) {
      restSwitches();
      if (Object.keys(nodeset).length && !held) xInit = solveHeld(null, t, dcOverrides, null, nodeset, maxIter).x;       // start from the solution with those nodes held, then let go
    }
    for (let k = 0; k <= 2 * switches.length; k++) {
      const out = solveHeld(xInit, t, dcOverrides, tranCtx, held, maxIter);
      if (tranCtx) return out;
      const wants = Object.fromEntries(switches.map(el => [el.name, switchAt(el, out.x)[0]]));
      if (switches.every(el => wants[el.name] === closed[el.name])) { refuseSingular(out.x, t, null, held); return out; }
      closed = wants; xInit = out.x;
    }
    throw new Error('KCL failed to converge: the switches find no state to rest in');
  }

  function stampsAt(x, t, tranCtx, held) {
    const noted = flows = [];
    try { return [evalFJ(x, t, null, tranCtx, held), noted]; } finally { flows = null; }
  }

  // Rounding makes up a solution to singular equations.
  function refuseSingular(x, t = null, tranCtx = null, held = null) {
    const [r, noted] = stampsAt(x, t, tranCtx, held);
    lu.factor(r.J.v);
    if (singular(x, nNodes, noted, lu)) throw new Error(SINGULAR);
  }

  function solveHeld(xInit, t, dcOverrides, tranCtx, held, maxIter) {
    let least, stale;                                     // the smallest Newton step yet, and how many since were no smaller
    const largest = v => { let m = 0; for (let i = 0; i < dim; i++) m = Math.max(m, Math.abs(v[i])); return m; };
    let why = '', at = -1, sound = false;                 // at: the unknown where it went wrong; sound: a pivot of zero was only rounding
    const newton = (x, iters, overrides) => {
      let state = {}, kclErr = 0, size = Infinity, f, dx;
      const most = v => v.reduce((k, a, i) => (Math.abs(a) > Math.abs(v[k]) ? i : k), 0);
      for (let it = 1; it <= iters; it++) {
        let r;
        try { r = evalFJ(x, t, overrides, tranCtx, held); } catch (e) { if (!(e instanceof RangeError)) throw e; why = e.message; at = -1; return {x, state, kclErr: Infinity, it, ok: false}; }
        f = r.f; state = r.state; kclErr = largest(r.f);
        if (kclErr < 1e-15 && linear) return {x, state, kclErr, it, ok: true};       // else a node that only GMIN holds could still be off
        dx = lu.factor(r.J.v).solve(r.f.map(v => -v));
        const step = largest(dx);
        if (lu.singular >= 0 && !sound) sound = !oneRoundingAway(dim, nNodes, stampsAt(x, t, tranCtx, held)[1], 0);
        if (lu.singular >= 0 && !sound || !(step < 1e20)) { why = 'singular matrix'; at = lu.singular >= 0 ? lu.singular : most(dx); return {x, state, kclErr: Infinity, it, ok: false}; }
        // A small residual alone is not enough: 1e-11 A into 100 kohm is still 1 uV.
        if ((kclErr < 1e-11 && step < 1e-10) || (kclErr < 1e-9 && step < 1e-12)) return {x, state, kclErr, it, ok: true};
        size = largest(dx.map((d, i) => d / Math.max(1, Math.abs(x[i]))));       // each unknown by its own size: a large one must not excuse the others
        if (it === 1 || size < least) [least, stale] = [size, 0]; else stale++;
        if (stale >= STALE && kclErr < DRIFT && size < 1e-9) return {x, state, kclErr, it, ok: true};       // as at the end: more steps would only move the rounding about
        x = limitStep(x, dx);
      }
      why = `max residual = ${kclErr.toExponential(2)} A`; at = most(kclErr >= DRIFT ? f : dx.map((d, i) => d / Math.max(1, Math.abs(x[i]))));
      // Rounding can hold a circuit with large currents above those limits: then the steps have to be of its size.
      return {x, state, kclErr, it: iters, ok: kclErr < DRIFT && size < 1e-9};
    };
    let found = newton(xInit ? Float64Array.from(xInit) : new Float64Array(dim), maxIter, dcOverrides);
    if (!found.ok && !tranCtx) {
      let x = new Float64Array(dim);
      for (let k = 1; k <= 10; k++) {                     // raise the sources from zero
        const scaled = {};
        for (const el of deck.elements) if (el.kind === 'V' || el.kind === 'I') scaled[el.name] = (k / 10) * (dcOverrides?.[el.name] ?? (t !== null && el.wave ? evalWave(el.wave, t) : el.dc));
        found = newton(x, 80, scaled); x = found.x;
      }
      if (!found.ok) {                                    // lower a conductance from every node to ground
        x = new Float64Array(dim);
        try {
          for (let g = 1, by = 10, last = 1; ; g = last / by) {
            shunt = g > 1e-13 ? g : 0;
            found = newton(x, 80, dcOverrides);
            if (found.ok) { x = found.x; if (!shunt) break; last = g; by = Math.min(10, by * by); }
            else if (g === 1 || by < 1.01) break;
            else by = Math.sqrt(by);                      // too far down at once
          }
        } finally { shunt = 0; }
      }
    }
    if (!found.ok && linear) refuseSingular(new Float64Array(dim).fill(1), t, tranCtx, held);       // its Jacobian is the same everywhere
    if (!found.ok) throw new Error(`KCL failed to converge${at < 0 ? '' : ` at ${[...[...nodes, ...internal].map(n => `v(${n})`), ...branchElems.map(e => `i(${e.name})`)][at]}`}: ${why}`);
    return found;
  }

  // The start of .tran ... uic: no operating point, only what .ic and the IC of capacitors and inductors say.
  function startUic() {
    const x = new Float64Array(dim);
    for (const [n, v] of Object.entries(deck.ic ?? {})) if (n in nodeIdx) x[nodeIdx[n]] = v;
    for (const el of deck.elements) if (el.kind === 'L') x[branchIdx[el.name]] = el.extra?.ic ?? 0;
    restSwitches();
    for (let k = 0; k < 2; k++) closed = Object.fromEntries(switches.map(el => [el.name, switchAt(el, x)[0]]));
    const {state} = evalFJ(x, 0);
    for (const el of deck.elements) if (el.kind === 'C' && el.extra?.ic !== undefined) state[`q:${el.name}`] = valueOf(el) * el.extra.ic;
    return {x, state, kclErr: 0, it: 0};
  }

  // .tran with step control by local truncation error; see run_tran in ospice.py.
  // record, a list, receives every accepted step; stops are further times to land on.
  function runTran(tstep, tstop, {record = null, stops = [], bridge = null} = {}) {
    const n = Math.max(1, Math.ceil(tstop / tstep - 1e-9)), dt = tstop / n, tiny = 1e-9 * dt, hMin = 1e-6 * dt;
    const fixed = deck.options.step === 'fixed', gear = deck.options.method === 'gear';
    // A circuit without charges has no truncation error to say how fast its sources are.
    const hMax = Math.min(fixed ? dt : Math.max(dt, tstop / 50), tranSet.max || Infinity, ...deck.elements.filter(e => e.wave && fastest(e.wave) > 0).map(e => 1 / (32 * fastest(e.wave))));
    const labels = [...[...nodes, ...internal].map(k => `v(${k})`), ...branchElems.map(e => `i(${e.name})`)];
    const time = Float64Array.from({length: n + 1}, (_, k) => k * dt), out = labels.map(() => new Float64Array(n + 1));
    bridge?.start();
    let {x, state, kclErr: worst} = tranSet.uic ? startUic() : solveNR(null, 0, null, null, !!deck.ic && Object.keys(deck.ic).length > 0);
    x.forEach((v, i) => { out[i][0] = v; });
    const qKeys = Object.keys(state).filter(k => k.startsWith('q:') || k.startsWith('phi:'));
    const rateKeys = qKeys.map(k => k.startsWith('phi:') ? `v:${k.slice(4)}` : `i:${k.slice(2)}`);      // dq/dt, dphi/dt
    const qMax = qKeys.map(k => Math.max(Q_FLOOR, Math.abs(state[k])));
    // A junction that has stopped conducting holds a tiny part of its largest charge, and that part sets its
    // voltage. So a charge that is not a plain capacitor's counts by what it is now, or what its voltage makes of its capacitance.
    const curved = qKeys.map(k => (`s:${k.slice(2)}` in state ? k.slice(2) : null)), uMax = curved.map(k => (k === null ? 0 : state[`u:${k}`]));
    const scale = (i, q, st) => {                         // what charge i's error is measured against
      const most = Math.max(qMax[i], Math.abs(q)), k = curved[i];
      return k === null ? most : Math.max(Q_FLOOR, Math.min(most, Math.max(Math.abs(q), st[`s:${k}`] * Math.max(uMax[i], st[`u:${k}`]))));
    };
    const xMax = labels.map((_, i) => Math.max(i < nNodes ? 1e-6 : 1e-9, Math.abs(x[i])));
    const marks = [...new Set(deck.elements.flatMap(e => waveCorners(e.wave, tstop)).concat(stops))].sort((p, q) => p - q).filter((c, i, all) => c > tiny && c < tstop - tiny && (i === 0 || c - all[i - 1] > 0));
    marks.push(tstop);
    const later = ts => { for (const c of ts) if (c < tstop - tiny) { marks.push(c); marks.sort((p, q) => p - q); } };
    if (bridge) later(bridge.begin(x));
    record?.push({t: 0, x});
    let t = 0, next = 1, steps = 0, rejected = 0;
    while (marks.length) {
      let mark = marks.shift();
      if (mark - t <= tiny && mark !== tstop) continue;
      let start = {t, x, state, next}, recorded = record?.length;
      // qs: charge history from the corner on. xs: solution history from the first step after it,
      // because currents and resistive voltages may jump at the corner itself.
      let qs = [{t, y: qKeys.map(k => state[k])}], xs = [], h = dt / 256, land = fixed, cross = null;
      while (mark - t > tiny) {
        let end = land && next <= n && next * dt < mark - tiny ? next * dt : mark;
        if (cross !== null && cross - t > tiny && cross < end) end = cross;
        const left = end - t, hNow = h >= left - tiny ? left : fixed || h <= left / 2 ? h : left / 2, tNew = hNow === left ? end : t + hNow;
        const first = qs.length === 1;
        // Every rule reads dq/dt = ag0 * q + hist.
        const q1 = qs[qs.length - 1], q2 = qs[qs.length - 2], hPrev = first ? 0 : q1.t - q2.t, hist = {};
        const ag0 = first ? 1 / hNow : gear ? (2 * hNow + hPrev) / (hNow * (hNow + hPrev)) : 2 / hNow;
        qKeys.forEach((k, i) => {
          hist[k] = first ? -ag0 * q1.y[i]
            : gear ? hNow / (hPrev * (hNow + hPrev)) * q2.y[i] - (hNow + hPrev) / (hNow * hPrev) * q1.y[i]
            : -ag0 * q1.y[i] - state[rateKeys[i]];
        });
        let r = null;
        const ctx = {ag0, hist, state};
        // Newton starts where the last points were heading, and from the last point itself if that leads nowhere.
        if (xs.length === 3 && !linear) {
          const ts = xs.map(p => p.t);
          try { r = solveNR(Float64Array.from(x, (_, i) => newtonPoly(ts, dividedDiffs(ts, xs.map(p => p.y[i])), tNew)), tNew, null, ctx, false, PREDICTED_ITERATIONS); } catch { r = null; }
        }
        try { r ??= solveNR(x, tNew, null, ctx, false); }
        catch (e) { if (fixed || hNow <= 1.001 * hMin) throw e; rejected++; h = hNow / 8; continue; }
        const qNew = qKeys.map(k => r.state[k]), xNew = r.x;
        // Largest error over its tolerance: charges by local truncation, outputs by interpolation.
        let errQ = 0, errX = 0;
        if (!fixed && qs.length >= 2) {
          const ts = [...qs.map(p => p.t), tNew], c = qs.length === 2 ? (ts[1] - ts[0]) ** 2
            : gear ? (hNow * (hNow + hPrev)) ** 2 / (2 * hNow + hPrev) : hNow ** 3 / 2;
          for (let i = 0; i < qKeys.length; i++) {
            const d = dividedDiffs(ts, [...qs.map(p => p.y[i]), qNew[i]]);
            errQ = Math.max(errQ, c * Math.abs(d[d.length - 1]) / (TRAN_RELTOL * scale(i, qNew[i], r.state)));
          }
        }
        if (!fixed && xs.length === 3) {
          const ts = [...xs.map(p => p.t), tNew], c = hNow * hNow / 4 * (tNew - ts[1]);
          for (let i = 0; i < dim; i++) {
            const d = dividedDiffs(ts, [...xs.map(p => p.y[i]), xNew[i]]);
            errX = Math.max(errX, c * Math.abs(d[3]) / (INTERP_RELTOL * Math.max(xMax[i], Math.abs(xNew[i]))));
          }
        }
        const tested = qs.length === 2 ? qs[1].t - qs[0].t : hNow;   // the step the estimate is about
        if (errQ > 1 && tested > hMin * 1.001) {
          rejected++;
          if (qs.length === 2) {            // the Backward-Euler step out of the corner was too long: redo it
            h = Math.max(hMin, tested * Math.max(0.1, 0.8 / Math.sqrt(errQ)));
            ({t, x, state, next} = start); qs = [qs[0]]; xs = [];
            if (record) record.length = recorded;
          } else h = Math.max(hMin, hNow * Math.max(0.1, 0.8 / Math.cbrt(errQ)));
          continue;
        }
        if (tranSet.uic && !steps) refuseSingular(xNew, tNew, ctx);       // no operating point has been looked at
        // Too curved to interpolate: step onto the output instead. Shrinking further would not help,
        // since a current that rings under the trapezoidal rule rings at any step.
        if (errX > 1 && !land && next <= n && next * dt < tNew - tiny) { rejected++; land = true; continue; }
        // A switch flips at the end of a step: one that would flip inside a step shortens it, and the flip is a corner like those of the sources.
        const flips = [], aims = [];
        for (const el of switches) {
          const [now, past, size] = switchAt(el, xNew);
          if (now === closed[el.name]) continue;
          flips.push(el.name);
          const tol = 1e-6 * Math.max(size, 1e-3), before = switchAt(el, x)[1];
          if (Math.abs(past) > tol && hNow > 1.001 * hMin && before * past < 0) aims.push(t + (hNow * (Math.abs(before) + 0.5 * tol)) / (Math.abs(before) + Math.abs(past)));
        }
        if (aims.length) { rejected++; cross = Math.max(t + hMin, Math.min(...aims)); continue; }
        if (bridge) {
          const near = [...(xs.length ? xs.slice(-2) : [{t, y: x}]), {t: tNew, y: xNew}], ts = near.map(p => p.t), d = [];
          const at = s => (s >= tNew ? xNew : xNew.map((_, i) => newtonPoly(ts, d[i] ??= dividedDiffs(ts, near.map(p => p.y[i])), s)));
          const stop = bridge.until(t, tNew, at);
          if (stop !== null && stop < mark - tiny) {        // the design needs the solver at stop: end the step there
            if (mark < tstop) marks.unshift(mark);
            mark = Math.max(stop, t);
            if (marks[marks.length - 1] !== tstop) marks.push(tstop);
            if (stop < tNew - tiny) { rejected++; land = false; continue; }
          }
        }
        land = fixed || errX > 1;
        steps++;
        record?.push({t: tNew, x: xNew, h: hNow, hPrev, first});
        // Outputs inside the first step waited for this one: the corner itself is on the wrong side of a jump.
        if (qs.length === 2) next = start.next;
        xs = [...xs.slice(-2), {t: tNew, y: xNew}];
        const pts = xs, ts = pts.map(p => p.t);
        if (next <= n && next * dt <= tNew + tiny) {
          const d = labels.map((_, i) => dividedDiffs(ts, pts.map(p => p.y[i])));
          for (; next <= n && next * dt <= tNew + tiny; next++) {
            const at = next * dt, exact = Math.abs(at - tNew) <= tiny;
            for (let i = 0; i < dim; i++) out[i][next] = exact ? xNew[i] : newtonPoly(ts, d[i], at);
          }
        }
        qs = [...qs.slice(-2), {t: tNew, y: qNew}];
        qNew.forEach((q, i) => { qMax[i] = Math.max(qMax[i], Math.abs(q)); if (curved[i] !== null) uMax[i] = Math.max(uMax[i], r.state[`u:${curved[i]}`]); });
        xNew.forEach((v, i) => { xMax[i] = Math.max(xMax[i], Math.abs(v)); });
        worst = Math.max(worst, r.kclErr);
        x = xNew; state = r.state; t = tNew;
        if (flips.length) {
          for (const k of flips) closed[k] = !closed[k];
          start = {t, x, state, next}; recorded = record?.length;
          qs = [{t, y: qNew}]; xs = []; h = dt / 256; land = fixed; cross = null;
          continue;
        }
        const grow = fixed || qs.length === 2 ? 2 : Math.min(2, 0.8 / Math.cbrt(Math.max(1e-9, errQ)));
        // A step cut short by a mark says nothing against the step before it.
        if (hNow === left && !first && grow >= 1) h = Math.min(hMax, Math.max(h, grow * hNow));
        else h = Math.min(hMax, Math.max(hMin, hNow * Math.max(0.5, grow)));
      }
      if (bridge) later(bridge.land(t, x));
    }
    const kept = Math.max(0, Math.ceil((tranSet.start || 0) / dt - 1e-9)), shown = time.subarray(kept);
    return {kind: 'tran', time: shown, traces: {...Object.fromEntries(labels.map((k, i) => [k, out[i].subarray(kept)]).filter(([k]) => !k.includes('#'))), ...bridge?.traces(shown)}, worstKcl: worst, steps, rejected, ...(bridge ? {digital: {changes: bridge.changes, clk: bridge.clk, mapped: bridge.mapped, warnings: bridge.warnings}} : {})};
  }

  const packPoint = x => {
    const out = {};
    for (const n of nodes) out[`v(${n})`] = x[nodeIdx[n]];
    for (const el of branchElems) out[`i(${el.name})`] = x[branchIdx[el.name]];
    return out;
  };

  function inspectDevices(x) {
    const devInfo = {};
    for (const el of deck.elements) {
      if (el.kind === 'R') {
        const dv = vNode(x, at(el)[0]) - vNode(x, at(el)[1]), cur = dv / ohms(valueOf(el));
        devInfo[el.name] = {kind: 'R', v: dv, i: cur, p: dv * cur};
      } else if (el.kind === 'D') {
        const vd = vNode(x, at(el)[0]) - vNode(x, at(el)[1]), [id, gd] = diodeAt(el, x);
        devInfo[el.name] = {kind: 'D', v: vd, i: id, gd, p: vd * id};
      } else if (el.kind === 'M') {
        const [nd, ng, ns] = at(el), vgs = vNode(x, ng) - vNode(x, ns), vds = vNode(x, nd) - vNode(x, ns);
        const [id, [gm, gds]] = mosChannel(el, x);
        devInfo[el.name] = {kind: 'M', vgs, vds, i: id, gm, gds, p: vds * id};
      } else if (el.kind === 'J') {
        const [nd, ng, ns] = at(el), {pol, channel: [vto, beta, lam]} = jfetParams(el);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const id = pol * SEL.jfet_ids(vgs, vds, vto, beta, lam, 0);
        const gm = SEL.jfet_gm(vgs, vds, vto, beta, lam, 0);
        devInfo[el.name] = {kind: 'J', vgs: pol * vgs, vds: pol * vds, i: id, gm, p: (vNode(x, nd) - vNode(x, ns)) * id};
      } else if (el.kind === 'Q') {
        const [nc, nb, ne] = at(el), {pol, currents} = bjtParams(el), [vbe, vbc] = bjtBias(el, x, pol);
        const [icn, ibn, gm] = SEL.bjt_currents(vbe, vbc, ...currents, gmin), ic = pol * icn, ib = pol * ibn;
        devInfo[el.name] = {kind: 'Q', vbe: pol * vbe, vce: vNode(x, nc) - vNode(x, ne), i: ic, ib, gm, p: (vNode(x, nc) - vNode(x, ne)) * ic + (vNode(x, nb) - vNode(x, ne)) * ib};
      } else if (el.kind === 'S' || (el.kind === 'B' && el.ref === 'i')) {
        const dv = vNode(x, at(el)[0]) - vNode(x, at(el)[1]), cur = el.kind === 'S' ? switchG(el) * dv : exprAt(el, x, null)[0];
        devInfo[el.name] = {kind: el.kind, v: dv, i: cur, p: dv * cur};
      } else if (el.name in branchIdx) {
        const dv = vNode(x, at(el)[0]) - vNode(x, at(el)[1]), cur = x[branchIdx[el.name]];
        devInfo[el.name] = {kind: el.kind, v: dv, i: cur, p: dv * cur};
      }
    }
    return devInfo;
  }

  function buildAcReactive(xOp) {
    const Cac = new Accumulator(pattern), br = new Float64Array(dim), bi = new Float64Array(dim);
    const stampC = (i1, i2, c) => {
      if (c <= 0) return;
      if (i1 >= 0) Cac.add(i1, i1, c);
      if (i2 >= 0) Cac.add(i2, i2, c);
      if (i1 >= 0 && i2 >= 0) { Cac.add(i1, i2, -c); Cac.add(i2, i1, -c); }
    };
    for (const el of stamped) {
      if (el.kind === 'C') stampC(at(el)[0], at(el)[1], valueOf(el));
      else if (el.kind === 'L') { const idx = branchIdx[el.name]; Cac.add(idx, idx, -valueOf(el)); }
      else if (el.kind === 'D') {
        if (diodeParams(el).charged) stampC(at(el)[0], at(el)[1], diodeAt(el, xOp)[3]);
      } else if (el.kind === 'M') {
        const [nd, ng, ns, nb] = at(el), {pol, ekv, charge, cgs, cgd, cgb} = mosParams(el), gdsb = mosNodes(el);
        stampC(ng, ns, cgs); stampC(ng, nd, cgd); stampC(ng, nb, cgb);
        for (const [, n, c] of meyer(el, xOp)) stampC(ng, n, c);
        if (ekv && charge) {
          const qc = SEL.ekv_charge(...mosBias(el, xOp, pol), ...charge);
          for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) stampGm(Cac, gdsb[i], -1, gdsb[j], -1, qc[4 + 4 * i + j]);
        }
        for (const [, n, v, p] of bulkJunctions(el, xOp)) stampC(nb, n, bulkCharge(v, p)[1]);
      } else if (el.kind === 'J') {
        const {pol} = jfetParams(el);
        for (const [n1, n2, Is, ut, cj0, pb] of jfetGate(el)) if (cj0 > 0) stampC(n1, n2, SEL.diode_c(pol * (vNode(xOp, n1) - vNode(xOp, n2)), Is, ut, 0, cj0, pb, 0.5));
      } else if (el.kind === 'Q') {
        for (const [, n1, n2, , caps] of bjtCharges(el, xOp)) for (const [c1, c2, c] of caps) stampGm(Cac, n1, n2, c1, c2, c);
      } else if (el.kind === 'V' && el.acMag) {
        const idx = branchIdx[el.name], ph = (el.acPhase * Math.PI) / 180;
        br[idx] += el.acMag * Math.cos(ph); bi[idx] += el.acMag * Math.sin(ph);
      } else if (el.kind === 'I' && el.acMag) {
        const ph = (el.acPhase * Math.PI) / 180, pr = el.acMag * Math.cos(ph), pi = el.acMag * Math.sin(ph);
        const i1 = at(el)[0], i2 = at(el)[1];
        if (i1 >= 0) { br[i1] -= pr; bi[i1] -= pi; }
        if (i2 >= 0) { br[i2] += pr; bi[i2] += pi; }
      }
    }
    for (const kel of couplings) {
      const l1 = elemByName[kel.ref], l2 = elemByName[kel.ref2];
      const mv = kel.val * Math.sqrt(Math.max(0, valueOf(l1) * valueOf(l2)));
      const b1 = branchIdx[l1.name], b2 = branchIdx[l2.name];
      Cac.add(b1, b2, -mv); Cac.add(b2, b1, -mv);
    }
    return {Cac: Cac.values(), br, bi};
  }

  function computeSens(xOp, Jdc, outNode) {
    if (!(outNode in nodeIdx)) return null;
    const outI = nodeIdx[outNode], eOut = new Float64Array(dim);
    eOut[outI] = 1;
    const adj = lu.factor(Jdc).solve(eOut, null, true), items = [];
    for (const el of deck.elements) {
      if (el.kind === 'R') {
        const dv = vNode(xOp, at(el)[0]) - vNode(xOp, at(el)[1]), dfDp = -dv / (valueOf(el) * el.val);
        const a1 = vNode(adj, at(el)[0]), a2 = vNode(adj, at(el)[1]);
        const dvDp = -((a1 - a2) * dfDp);
        items.push({element: el.name, param: 'R', value: el.val, dvDp, norm: dvDp * el.val});
      } else if (el.kind === 'V') {
        const dvDp = adj[branchIdx[el.name]];
        items.push({element: el.name, param: 'DC', value: el.dc, dvDp, norm: dvDp * el.dc});
      } else if (el.kind === 'I') {
        const a1 = vNode(adj, at(el)[0]), a2 = vNode(adj, at(el)[1]);
        const dvDp = -(a1 - a2);
        items.push({element: el.name, param: 'DC', value: el.dc, dvDp, norm: dvDp * el.dc});
      } else if (el.kind === 'D') {
        const [Is, nVt, bv, ibv, hasBv] = diodeParams(el).junction;
        const vd = vNode(xOp, at(el)[0]) - vNode(xOp, at(el)[1]);
        const [ikf, isr, vtr, , , vj, mj] = diodeParams(el).rest, slope = knee => SEL.diode_all(vd, Is, nVt, ...NO_BREAKDOWN, 0, knee, isr, vtr, 0, 0, vj, mj)[1];
        let dfDis = SEL.diode_i_z(vd, Is, nVt, ...NO_BREAKDOWN, 0) / Math.max(1e-30, Is);
        if (ikf > 0) dfDis *= slope(ikf) / Math.max(1e-300, slope(0));
        const a1 = vNode(adj, at(el)[0]), a2 = vNode(adj, at(el)[1]);
        const dvDis = -((a1 - a2) * dfDis);
        items.push({element: el.name, param: 'IS', value: Is, dvDp: dvDis, norm: dvDis * Is});
        if (hasBv > 0.5) {
          const uz = -(vd + bv) / nVt, dfDbv = (ibv / nVt) * Math.exp(Math.min(uz, 80));
          const dvDbv = -((a1 - a2) * dfDbv);
          items.push({element: el.name, param: 'BV', value: bv, dvDp: dvDbv, norm: dvDbv * bv});
        }
      }
    }
    return {kind: 'sens', outNode, vOut: xOp[outI], items};
  }

  function computeNoise(xOp, Jdc, outNode, vinName, sk, pts, fstart, fstop, asked = true) {
    if (!(outNode in nodeIdx)) return null;
    const below = deck.elements.find(el => el.kind === 'R' && ohms(valueOf(el)) < 0);          // ngspice takes its noise off that of the others
    if (below && !asked) return null;
    if (below) throw new Error(`Unsupported .noise with the negative resistor ${below.name}: there is no noise model for one`);
    const {Cac} = buildAcReactive(xOp);
    const freq = freqGrid(sk, pts, fstart, fstop), nTot = freq.length;
    const outI = nodeIdx[outNode], eR = new Float64Array(dim), eI = new Float64Array(dim);
    eR[outI] = 1;
    // Each source as [from, to, white, a, b]: current noise white + a / f^b, in A^2/Hz.
    // GMIN's current counts as any other does, as in ngspice: a part that is off has nothing else.
    const sources = [];
    for (const el of deck.elements) {
      const i1 = at(el)?.[0] ?? -1, i2 = at(el)?.[1] ?? -1;
      if (el.kind === 'R') sources.push([i1, i2, (4 * BOLTZMANN_K * tempOf(el)) / ohms(valueOf(el)), 0, 1]);
      else if (el.kind === 'D') {
        const id = Math.abs(diodeAt(el, xOp)[0]);
        sources.push([i1, i2, 2 * Q_ELEM * id, ...flicker(el, id)]);
      } else if (el.kind === 'M') {
        sources.push([at(el)[0], at(el)[2], ...mosNoise(el, xOp)]);
      } else if (el.kind === 'J') {
        const [nd, ng, ns] = at(el), {pol, channel: [vto, beta, lam], gate: [Is, ut]} = jfetParams(el);
        const a = [pol * (vNode(xOp, ng) - vNode(xOp, ns)), pol * (vNode(xOp, nd) - vNode(xOp, ns)), vto, beta, lam, 0];
        const drain = SEL.jfet_ids(...a) - SEL.diode_i_z(a[0] - a[1], Is, ut, ...NO_BREAKDOWN, gmin);      // the gate's junction included
        sources.push([nd, ns, (8 / 3) * BOLTZMANN_K * tempOf(el) * Math.abs(SEL.jfet_gm(...a)), ...flicker(el, drain)]);
      } else if (el.kind === 'Q') {
        const [nc, nb, ne] = at(el), {pol, currents} = bjtParams(el);
        const [ic, ib] = SEL.bjt_currents(...bjtBias(el, xOp, pol), ...currents, gmin).map(Math.abs);
        sources.push([nc, ne, 2 * Q_ELEM * ic, 0, 1]);
        sources.push([nb, ne, 2 * Q_ELEM * ib, ...flicker(el, ib)]);
      }
    }
    const onoise = new Float64Array(nTot), inoise = new Float64Array(nTot);
    const bvR = new Float64Array(dim), bvI = new Float64Array(dim);
    const vin = deck.elements.find(el => el.name === vinName);          // none, if the workbench asks for a deck of I sources alone
    if (vinName in branchIdx) bvR[branchIdx[vinName]] = 1;
    else if (vin) at(vin).slice(0, 2).forEach((n, i) => { if (n >= 0) bvR[n] += i ? 1 : -1; });       // then the input noise is a current
    for (let k = 0; k < nTot; k++) {
      const w = 2 * Math.PI * freq[k];
      lu.factor(Jdc, Cac.map(c => w * c));
      const [ar, ai] = lu.solve(eR, eI, true);
      let sv = 0;
      for (const [n1, n2, white, a, b] of sources) {
        const zr = (n1 >= 0 ? ar[n1] : 0) - (n2 >= 0 ? ar[n2] : 0);
        const zi = (n1 >= 0 ? ai[n1] : 0) - (n2 >= 0 ? ai[n2] : 0);
        sv += (zr * zr + zi * zi) * (white + a / freq[k] ** b);
      }
      onoise[k] = Math.sqrt(Math.max(0, sv));
      if (!vin) continue;
      const [gr, gi] = lu.solve(bvR, bvI);
      inoise[k] = onoise[k] / Math.max(1e-30, Math.hypot(gr[outI], gi[outI]));
    }
    let integ = 0;
    for (let k = 0; k < nTot - 1; k++) integ += 0.5 * (onoise[k] ** 2 + onoise[k + 1] ** 2) * (freq[k + 1] - freq[k]);
    return {kind: 'noise', outNode, freq, onoise, inoise: vin ? inoise : null, integratedRmsV: Math.sqrt(Math.max(0, integ))};
  }

  // Sweep a source, a resistor or the temperature, and with eight arguments another one around it.
  function runDc(src, start, stop, step, src2, start2, stop2, step2) {
    const points = (a, b, by) => Float64Array.from({length: Math.floor(Math.abs(b - a) / Math.abs(by) + 1e-9) + 1}, (_, i) => a + i * (b >= a ? Math.abs(by) : -Math.abs(by)));
    const keys = [...nodes.map(n => [`v(${n})`, nodeIdx[n]]), ...branchElems.map(e => [`i(${e.name})`, branchIdx[e.name]])];
    const own = {temp: temp - cards.ZERO_C}, sweep = points(start, stop, step), sources = {};
    let worst = 0;
    for (const name of [src, src2]) if (elemByName[name]?.kind === 'R') own[name] = elemByName[name].val;
    const put = (name, v) => {
      if (!(name in own)) { sources[name] = v; return; }
      if (name === 'temp') temp = v + cards.ZERO_C; else elemByName[name].val = v;
      reset();
    };
    const curve = () => {
      const traces = Object.fromEntries(keys.map(([k]) => [k, new Float64Array(sweep.length)]));
      let x = null;
      for (let i = 0; i < sweep.length; i++) {
        put(src, sweep[i]);
        const r = solveNR(x, null, sources);
        x = r.x; worst = Math.max(worst, r.kclErr);
        for (const [k, at] of keys) traces[k][i] = x[at];
      }
      return traces;
    };
    try {
      if (src2 === undefined) return {kind: 'dc', src, sweep, traces: curve(), worstKcl: worst};
      const sweep2 = points(start2, stop2, step2), curves = [];
      for (const v2 of sweep2) { put(src2, v2); curves.push({v2, traces: curve()}); }
      return {kind: 'dc2', src, src2, sweep, sweep2, curves, traces: curves.at(-1).traces, worstKcl: worst};
    } finally {
      for (const [name, v] of Object.entries(own)) put(name, v);
    }
  }

  function analyse() {
    const results = {};
    let opBase;
    try { opBase = solveNR(); } catch (e) {               // .tran uic asks for no operating point: without one, show where it starts
      if (!/singular/.test(e.message) || deck.analyses.some(a => a.kind !== 'tran') || !tranSet.uic) throw e;
      opBase = startUic();
    }
    const JdcBase = evalFJ(opBase.x).J.values();
    const defaultOutNode = nodes.includes('out') ? 'out' : nodes[nodes.length - 1] || '';
    const defaultVin = branchElems[0]?.name || '';
    results.op = {kind: 'op', values: packPoint(opBase.x), devices: inspectDevices(opBase.x), worstKcl: opBase.kclErr, iterations: opBase.it};
    if (defaultOutNode) {
      // Only the workbench's noise and sensitivity tab reads these, so they are worked out when it does.
      const auto = memo(k => k === 'sens' ? computeSens(opBase.x, JdcBase, defaultOutNode) : computeNoise(opBase.x, JdcBase, defaultOutNode, defaultVin, 'dec', 20, 10, 1e6, false));
      Object.defineProperties(results, {autoSens: {get: () => auto('sens')}, autoNoise: {get: () => auto('noise')}});
    }

    for (const {kind, args} of deck.analyses) {
      if (kind === 'op') {
        // already populated in results.op
      } else if (kind === 'dc') {
        results.dc = {...runDc(...args), op: results.op.values};
      } else if (kind === 'ac') {
        const [sk, pts, fstart, fstop] = args;
        const freq = freqGrid(sk, pts, fstart, fstop), nTot = freq.length;
        const {Cac, br, bi} = buildAcReactive(opBase.x);
        const traced = [...nodes.map(n => [`v(${n})`, nodeIdx[n]]), ...branchElems.map(e => [`i(${e.name})`, branchIdx[e.name]])];       // re and im have the currents too; the plot is of voltages
        const columns = of => of.map(() => new Float64Array(nTot)), named = cols => Object.fromEntries(cols.map((c, i) => [traced[i][0], c]));
        const re = columns(traced), im = columns(traced), magDb = columns(nodes), phaseDeg = columns(nodes);
        for (let k = 0; k < nTot; k++) {
          const w = 2 * Math.PI * freq[k];
          const [xr, xi] = lu.factor(JdcBase, Cac.map(c => w * c)).solve(br, bi);
          traced.forEach(([, at], i) => { re[i][k] = xr[at]; im[i][k] = xi[at]; });
        }
        for (let i = 0; i < nodes.length; i++) for (let k = 0; k < nTot; k++) {
          const vr = re[i][k], vi = im[i][k];
          magDb[i][k] = 20 * Math.log10(Math.max(1e-30, Math.sqrt(vr * vr + vi * vi)));
          phaseDeg[i][k] = (Math.atan2(vi, vr) * 180) / Math.PI;
        }
        results.ac = {kind: 'ac', freq, magDb: named(magDb), phaseDeg: named(phaseDeg), re: named(re), im: named(im), op: results.op.values, worstKcl: opBase.kclErr};
      } else if (kind === 'tran') {
        if (deck.digital && !openDigital) throw new Error('this deck needs digital.mjs: call useDigital(openDigital) first');
        results.tran = {...runTran(...args, {bridge: deck.digital ? openDigital(deck, nodeIdx) : null}), op: results.op.values};
      } else if (kind === 'noise') {
        results.noise = {
          ...computeNoise(opBase.x, JdcBase, ...args),
          op: results.op.values, worstKcl: opBase.kclErr,
        };
      } else if (kind === 'sens') {
        results.sens = {
          ...computeSens(opBase.x, JdcBase, args[0]),
          op: results.op.values, worstKcl: opBase.kclErr,
        };
      }
    }
    results.deck = deck;
    results.primary = results[deck.analyses[deck.analyses.length - 1].kind];
    return results;
  }

  return {deck, nodeIdx, nNodes, dim, lu, reset, solveNR, evalFJ, buildAcReactive, mosSize, mosParams, diodeParams, jfetParams, jfetGate, bjtParams, runTran, analyse};
}
