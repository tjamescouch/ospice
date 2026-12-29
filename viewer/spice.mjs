// General-topology float64 SPICE engine (MNA + Adjoint Sensitivity & Noise + FFT) for the browser and Node parity tests.
// Every nonlinear device evaluation and Jacobian conductance comes from ./devices.sel.mjs,
// compiled directly from sel/devices.sel via `sel2metal ir`.

import * as SEL from './devices.sel.mjs';

const BOLTZMANN_K = 1.380649e-23;
const Q_ELEM = 1.602176634e-19;
const TEMP_K = 300.15; // SPICE's default 27 C, for junctions and noise alike
// .tran step control: truncation error of each charge or flux, and interpolation error of each
// output, both relative to the largest value that quantity has reached.
const TRAN_RELTOL = 2e-5, INTERP_RELTOL = 1e-3, Q_FLOOR = 1e-18;
const VT_NOM = (BOLTZMANN_K * TEMP_K) / Q_ELEM;
const GMIN_DEFAULT = 1e-12;
const SUFFIX = {
  meg: 1e6, mil: 25.4e-6, t: 1e12, g: 1e9, x: 1e6, k: 1e3,
  m: 1e-3, u: 1e-6, n: 1e-9, p: 1e-12, f: 1e-15,
};

export function parseVal(tok, params = null) {
  const s = String(tok).trim().replace(/^[{}]+|[{}]+$/g, '');
  if (params && Object.prototype.hasOwnProperty.call(params, s.toLowerCase())) return Number(params[s.toLowerCase()]);
  const m = s.match(/^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)([a-zA-Z]*)$/);
  if (!m) throw new Error(`Cannot parse SPICE value: ${tok}`);
  const val = Number(m[1]), suf = m[2].toLowerCase();
  if (!suf) return val;
  for (const k of ['meg', 'mil', 't', 'g', 'x', 'k', 'm', 'u', 'n', 'p', 'f']) {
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
  if (wave.kind === 'pwl') {
    if (a.length < 2) return 0;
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

// Times in (0, tstop) where a waveform's slope jumps.
function waveCorners(wave, tstop) {
  if (!wave) return [];
  const a = wave.args;
  let out = [];
  if (wave.kind === 'sin') out = a.length > 3 ? [a[3]] : [];
  else if (wave.kind === 'pwl') out = a.filter((_, i) => i % 2 === 0);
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

function parseSourceSpec(rest, params) {
  let dc = 0, acMag = 0, acPhase = 0, wave = null, dcExplicit = false;
  const mw = rest.match(/\b(sin|pulse|pwl)\s*\(([^)]*)\)/i);
  if (mw) {
    const kind = mw[1].toLowerCase();
    const args = mw[2].trim().split(/[\s,]+/).filter(Boolean).map(x => parseVal(x, params));
    wave = {kind, args};
    rest = (rest.slice(0, mw.index) + ' ' + rest.slice(mw.index + mw[0].length)).trim();
  }
  const toks = rest.trim().split(/[\s,]+/).filter(Boolean);
  for (let i = 0; i < toks.length; i++) {
    const tl = toks[i].toLowerCase();
    if (tl === 'dc' && i + 1 < toks.length) { dc = parseVal(toks[++i], params); dcExplicit = true; }
    else if (tl.startsWith('dc=')) { dc = parseVal(toks[i].split('=')[1], params); dcExplicit = true; }
    else if (tl === 'ac' && i + 1 < toks.length) {
      acMag = parseVal(toks[++i], params);
      if (i + 1 < toks.length) { try { acPhase = parseVal(toks[i + 1], params); i++; } catch {} }
    } else if (!dcExplicit) {
      try { dc = parseVal(toks[i], params); dcExplicit = true; } catch {}
    }
  }
  if (!dcExplicit && wave) dc = evalWave(wave, 0);
  return {dc, acMag, acPhase, wave};
}

const normNode = n => (n.toLowerCase() === '0' || n.toLowerCase() === 'gnd' ? '0' : n.toLowerCase());

function expandSubckts(lines, subckts, prefix = '', nodeMap = {}) {
  const out = [];
  const mapN = raw => {
    const nn = normNode(raw);
    if (nn === '0') return '0';
    return nodeMap[nn] ?? (prefix ? `${prefix}${nn}` : nn);
  };
  const mapEl = raw => (prefix ? `${raw[0]}${prefix}${raw.slice(1).toLowerCase()}` : raw.toLowerCase());

  for (const line of lines) {
    const lead = line[0].toUpperCase(), toks = line.split(/\s+/);
    if (lead === 'X') {
      const inst = toks[0].slice(1).toLowerCase();
      const pos = toks.slice(1).filter(t => !t.includes('='));
      const subName = pos[pos.length - 1].toLowerCase();
      const actual = pos.slice(0, -1);
      const sub = subckts[subName];
      if (!sub) throw new Error(`Unknown .subckt '${subName}'`);
      if (actual.length !== sub.ports.length) throw new Error(`.subckt ${subName} expects ${sub.ports.length} ports`);
      const childMap = {};
      sub.ports.forEach((p, idx) => { childMap[p] = mapN(actual[idx]); });
      out.push(...expandSubckts(sub.body, subckts, `${prefix}${inst}_`, childMap));
    } else {
      const en = mapEl(toks[0]);
      if ('RCLD'.includes(lead)) out.push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${toks.slice(3).join(' ')}`);
      else if (lead === 'V' || lead === 'I') {
        const rest = line.replace(/^\S+\s+\S+\s+\S+\s*/, '');
        out.push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${rest}`);
      } else if (lead === 'Q' || lead === 'J') {
        out.push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${mapN(toks[3])} ${toks.slice(4).join(' ')}`);
      } else if (lead === 'M') {
        const pos = toks.slice(1).filter(t => !t.includes('=')), kvs = toks.slice(1).filter(t => t.includes('='));
        if (pos.length >= 5) out.push(`${en} ${mapN(pos[0])} ${mapN(pos[1])} ${mapN(pos[2])} ${mapN(pos[3])} ${pos[4]} ${kvs.join(' ')}`);
        else out.push(`${en} ${mapN(pos[0])} ${mapN(pos[1])} ${mapN(pos[2])} ${pos[3]} ${kvs.join(' ')}`);
      } else if (lead === 'E' || lead === 'G') {
        out.push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${mapN(toks[3])} ${mapN(toks[4])} ${toks.slice(5).join(' ')}`);
      } else if (lead === 'F' || lead === 'H') {
        out.push(`${en} ${mapN(toks[1])} ${mapN(toks[2])} ${mapEl(toks[3])} ${toks.slice(4).join(' ')}`);
      } else if (lead === 'K') {
        out.push(`${en} ${mapEl(toks[1])} ${mapEl(toks[2])} ${toks[3]}`);
      }
    }
  }
  return out;
}

export function parseDeck(text) {
  const raw = text.split(/\r?\n/);
  const title = (raw[0] || 'untitled').trim();
  const joined = [];
  for (let idx = 0; idx < raw.length; idx++) {
    const s0 = raw[idx].trim();
    if (idx === 0 && !/^[*.RCLKVIDMJQEGFHX]/i.test(s0)) continue;
    const line = raw[idx].split(/[;$]/)[0].trim();
    if (!line || line.startsWith('*')) continue;
    if (line.startsWith('+') && joined.length) joined[joined.length - 1] += ' ' + line.slice(1).trim();
    else joined.push(line);
  }
  const params = {}, models = {}, analyses = [], ic = {}, options = {}, subckts = {}, topLines = [];
  let curSub = null;
  for (const line of joined) {
    if (/^\.subckt\b/i.test(line)) {
      const toks = line.split(/\s+/);
      curSub = {name: toks[1].toLowerCase(), ports: toks.slice(2).filter(t => !t.includes('=')).map(normNode), body: []};
      continue;
    }
    if (/^\.ends\b/i.test(line)) {
      if (curSub) { subckts[curSub.name] = curSub; curSub = null; }
      continue;
    }
    if (curSub) {
      if (/^\.model\b/i.test(line)) {
        const m = line.match(/\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?/i);
        if (m) {
          const mp = {};
          for (const kv of m[3].matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s,)]+)/g)) mp[kv[1].toLowerCase()] = parseVal(kv[2], params);
          models[m[1].toLowerCase()] = {type: m[2].toLowerCase(), params: mp};
        }
      } else curSub.body.push(line);
      continue;
    }
    if (line.startsWith('.')) {
      const toks = line.split(/\s+/), cmd = toks[0].toLowerCase();
      if (cmd === '.end') break;
      if (cmd === '.param') {
        for (const m of line.slice(6).matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s]+)/g)) params[m[1].toLowerCase()] = parseVal(m[2], params);
      } else if (cmd === '.option' || cmd === '.options') {
        for (const m of line.matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s]+)/g)) options[m[1].toLowerCase()] = m[2].toLowerCase();
      } else if (cmd === '.ic') {
        for (const m of line.matchAll(/v\s*\(\s*([^)]+)\s*\)\s*=\s*([^\s]+)/gi)) ic[normNode(m[1].trim())] = parseVal(m[2], params);
      } else if (cmd === '.model') {
        const m = line.match(/\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?/i);
        if (m) {
          const mp = {};
          for (const kv of m[3].matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s,)]+)/g)) mp[kv[1].toLowerCase()] = parseVal(kv[2], params);
          models[m[1].toLowerCase()] = {type: m[2].toLowerCase(), params: mp};
        }
      } else if (cmd === '.op') analyses.push({kind: 'op', args: []});
      else if (cmd === '.dc' && toks.length >= 5) {
        const a1 = [toks[1].toLowerCase(), parseVal(toks[2], params), parseVal(toks[3], params), parseVal(toks[4], params)];
        if (toks.length >= 9) a1.push(toks[5].toLowerCase(), parseVal(toks[6], params), parseVal(toks[7], params), parseVal(toks[8], params));
        analyses.push({kind: 'dc', args: a1});
      } else if (cmd === '.ac' && toks.length >= 5) analyses.push({kind: 'ac', args: [toks[1].toLowerCase(), Math.round(parseVal(toks[2], params)), parseVal(toks[3], params), parseVal(toks[4], params)]});
      else if (cmd === '.tran' && toks.length >= 3) analyses.push({kind: 'tran', args: [parseVal(toks[1], params), parseVal(toks[2], params)]});
      else if (cmd === '.noise' && toks.length >= 7) {
        const mo = toks[1].match(/v\s*\(\s*([^)]+)\s*\)/i);
        analyses.push({kind: 'noise', args: [normNode(mo ? mo[1] : toks[1]), toks[2].toLowerCase(), toks[3].toLowerCase(), Math.round(parseVal(toks[4], params)), parseVal(toks[5], params), parseVal(toks[6], params)]});
      } else if (cmd === '.sens' && toks.length >= 2) {
        const mo = toks[1].match(/v\s*\(\s*([^)]+)\s*\)/i);
        analyses.push({kind: 'sens', args: [normNode(mo ? mo[1] : toks[1])]});
      }
    } else topLines.push(line);
  }

  const parseLine = line => {
    const lead = line[0].toUpperCase(), toks = line.split(/\s+/), name = toks[0].toLowerCase();
    if ('RCL'.includes(lead)) return {kind: lead, name, nodes: [normNode(toks[1]), normNode(toks[2])], val: parseVal(toks[3], params)};
    if (lead === 'K') return {kind: 'K', name, nodes: [], ref: toks[1].toLowerCase(), ref2: toks[2].toLowerCase(), val: parseVal(toks[3], params)};
    if (lead === 'V' || lead === 'I') {
      const rest = line.replace(/^\S+\s+\S+\s+\S+\s*/, '');
      const sp = parseSourceSpec(rest || '0', params);
      return {kind: lead, name, nodes: [normNode(toks[1]), normNode(toks[2])], val: sp.dc, ...sp};
    }
    if (lead === 'D') return {kind: 'D', name, nodes: [normNode(toks[1]), normNode(toks[2])], model: (toks[3] || 'd_default').toLowerCase()};
    if (lead === 'J') {
      const pos = toks.slice(1).filter(t => !t.includes('='));
      return {kind: 'J', name, nodes: [normNode(pos[0]), normNode(pos[1]), normNode(pos[2])], model: (pos[3] || 'njf_default').toLowerCase()};
    }
    if (lead === 'M') {
      const extra = {};
      for (const kv of line.matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s]+)/g)) extra[kv[1].toLowerCase()] = parseVal(kv[2], params);
      const pos = toks.slice(1).filter(t => !t.includes('='));
      const [nd, ng, ns, nb, model] = pos.length >= 5
        ? [normNode(pos[0]), normNode(pos[1]), normNode(pos[2]), normNode(pos[3]), pos[4].toLowerCase()]
        : [normNode(pos[0]), normNode(pos[1]), normNode(pos[2]), normNode(pos[2]), pos[3].toLowerCase()];
      return {kind: 'M', name, nodes: [nd, ng, ns, nb], model, extra};
    }
    if (lead === 'Q') {
      const pos = toks.slice(1).filter(t => !t.includes('='));
      return {kind: 'Q', name, nodes: [normNode(pos[0]), normNode(pos[1]), normNode(pos[2])], model: (pos[3] || 'npn_default').toLowerCase()};
    }
    if (lead === 'E' || lead === 'G') return {kind: lead, name, nodes: [normNode(toks[1]), normNode(toks[2]), normNode(toks[3]), normNode(toks[4])], val: parseVal(toks[5], params)};
    if (lead === 'F' || lead === 'H') return {kind: lead, name, nodes: [normNode(toks[1]), normNode(toks[2])], ref: toks[3].toLowerCase(), val: parseVal(toks[4], params)};
    throw new Error(`Unsupported element: ${line}`);
  };

  // Also preserve top-level schematic items (including unexpanded X blocks) for viewer/schematic.mjs!
  const topElements = topLines.map(line => {
    if (line[0].toUpperCase() === 'X') {
      const toks = line.split(/\s+/), pos = toks.slice(1).filter(t => !t.includes('='));
      return {kind: 'X', name: toks[0].toLowerCase(), nodes: pos.slice(0, -1).map(normNode), model: pos[pos.length - 1].toLowerCase()};
    }
    return parseLine(line);
  });

  const elements = expandSubckts(topLines, subckts).map(parseLine);
  if (!analyses.length) analyses.push({kind: 'op', args: []});
  return {title, elements, topElements, subckts, models, analyses, params, ic, options};
}

function solveReal(A, b, transpose = false) {
  const n = b.length, M = new Float64Array(n * n);
  if (transpose) {
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) M[i * n + j] = A[j * n + i];
  } else M.set(A);
  const rhs = Float64Array.from(b);
  for (let k = 0; k < n; k++) {
    let piv = k, best = Math.abs(M[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.abs(M[i * n + k]); if (v > best) { best = v; piv = i; } }
    if (piv !== k) {
      for (let j = k; j < n; j++) { const t = M[k * n + j]; M[k * n + j] = M[piv * n + j]; M[piv * n + j] = t; }
      const tr = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tr;
    }
    const diag = M[k * n + k] || 1e-30;
    for (let i = k + 1; i < n; i++) {
      const f = M[i * n + k] / diag;
      if (f === 0) continue;
      for (let j = k + 1; j < n; j++) M[i * n + j] -= f * M[k * n + j];
      rhs[i] -= f * rhs[k];
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = rhs[i];
    for (let j = i + 1; j < n; j++) s -= M[i * n + j] * x[j];
    x[i] = s / (M[i * n + i] || 1e-30);
  }
  return x;
}

function solveComplex(Ar, Ai, br, bi, transpose = false) {
  const n = br.length, Mr = new Float64Array(n * n), Mi = new Float64Array(n * n);
  if (transpose) {
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { Mr[i * n + j] = Ar[j * n + i]; Mi[i * n + j] = Ai[j * n + i]; }
  } else { Mr.set(Ar); Mi.set(Ai); }
  const rr = Float64Array.from(br), ri = Float64Array.from(bi);
  for (let k = 0; k < n; k++) {
    let piv = k, best = Math.hypot(Mr[k * n + k], Mi[k * n + k]);
    for (let i = k + 1; i < n; i++) { const v = Math.hypot(Mr[i * n + k], Mi[i * n + k]); if (v > best) { best = v; piv = i; } }
    if (piv !== k) {
      for (let j = k; j < n; j++) {
        let t = Mr[k * n + j]; Mr[k * n + j] = Mr[piv * n + j]; Mr[piv * n + j] = t;
        t = Mi[k * n + j]; Mi[k * n + j] = Mi[piv * n + j]; Mi[piv * n + j] = t;
      }
      let t = rr[k]; rr[k] = rr[piv]; rr[piv] = t;
      t = ri[k]; ri[k] = ri[piv]; ri[piv] = t;
    }
    const dr = Mr[k * n + k], di = Mi[k * n + k], den = dr * dr + di * di || 1e-30;
    for (let i = k + 1; i < n; i++) {
      const nr = Mr[i * n + k], ni = Mi[i * n + k];
      if (nr === 0 && ni === 0) continue;
      const fr = (nr * dr + ni * di) / den, fi = (ni * dr - nr * di) / den;
      for (let j = k + 1; j < n; j++) {
        const jr = Mr[k * n + j], ji = Mi[k * n + j];
        Mr[i * n + j] -= fr * jr - fi * ji;
        Mi[i * n + j] -= fr * ji + fi * jr;
      }
      rr[i] -= fr * rr[k] - fi * ri[k];
      ri[i] -= fr * ri[k] + fi * rr[k];
    }
  }
  const xr = new Float64Array(n), xi = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sr = rr[i], si = ri[i];
    for (let j = i + 1; j < n; j++) {
      sr -= Mr[i * n + j] * xr[j] - Mi[i * n + j] * xi[j];
      si -= Mr[i * n + j] * xi[j] + Mi[i * n + j] * xr[j];
    }
    const dr = Mr[i * n + i], di = Mi[i * n + i], den = dr * dr + di * di || 1e-30;
    xr[i] = (sr * dr + si * di) / den;
    xi[i] = (si * dr - sr * di) / den;
  }
  return [xr, xi];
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
  const ratio = fstop / fstart;
  if (kind.startsWith('dec')) {
    const n = Math.max(1, Math.floor(pts * Math.log10(ratio) + 1e-9));
    return Float64Array.from({length: n + 1}, (_, i) => fstart * ratio ** (i / n));
  }
  if (kind.startsWith('oct')) {
    const n = Math.max(1, Math.floor(pts * Math.log2(ratio) + 1e-9));
    return Float64Array.from({length: n + 1}, (_, i) => fstart * 2 ** (i / pts));
  }
  const n = Math.max(2, pts);
  return Float64Array.from({length: n}, (_, i) => fstart + (i / (n - 1)) * (fstop - fstart));
}

export function simulate(deckOrText, gmin = GMIN_DEFAULT) {
  const deck = typeof deckOrText === 'string' ? parseDeck(deckOrText) : deckOrText;
  const nodes = [];
  for (const el of deck.elements) for (const n of el.nodes) if (n !== '0' && !nodes.includes(n)) nodes.push(n);
  const nodeIdx = Object.fromEntries(nodes.map((n, i) => [n, i]));
  const nNodes = nodes.length;
  const branchElems = deck.elements.filter(e => 'VLEH'.includes(e.kind));
  const branchIdx = Object.fromEntries(branchElems.map((e, k) => [e.name, nNodes + k]));
  const elemByName = Object.fromEntries(deck.elements.map(e => [e.name, e]));
  const couplings = deck.elements.filter(e => e.kind === 'K');
  const dim = nNodes + branchElems.length;

  const vNode = (x, n) => (n === '0' ? 0 : x[nodeIdx[n]]);
  const diodeParams = mname => {
    const mp = deck.models[mname]?.params || {};
    const bv = mp.bv ?? 0;
    return [mp.is ?? 1e-14, (mp.n ?? 1) * VT_NOM, mp.tt ?? 0, mp.cjo ?? mp.cj0 ?? 0, mp.vj ?? mp.pb ?? 1, mp.m ?? mp.mj ?? 0.5, bv > 0 ? bv : 100, mp.ibv ?? 1e-3, bv > 0 ? 1 : 0];
  };
  const mosParams = el => {
    const m = deck.models[el.model] || {type: 'nmos', params: {}};
    const pol = m.type === 'pmos' ? -1 : 1, mp = m.params;
    const vtRaw = mp.vto ?? mp.vt0 ?? 0.7 * pol;
    const vt = pol < 0 && vtRaw < 0 ? Math.abs(vtRaw) : pol * vtRaw;
    const w = el.extra?.w ?? mp.w ?? 10e-6, l = el.extra?.l ?? mp.l ?? 1e-6;
    const cgs = (mp.cgs ?? 0) + (mp.cgso ?? 0) * w, cgd = (mp.cgd ?? 0) + (mp.cgdo ?? 0) * w, cbd = [mp.cbd ?? 0, mp.pb ?? 0.8, mp.mj ?? 0.5];
    return [pol, vt, (mp.kp ?? 1.2e-4) * (w / Math.max(1e-12, l)), mp.lambda ?? 0, cgs, cgd, cbd];
  };
  const jfetParams = mname => {
    const m = deck.models[mname] || {type: 'njf', params: {}};
    const pol = m.type === 'pjf' ? -1 : 1, mp = m.params;
    // SPICE: a negative VTO means depletion for NJF and PJF alike
    return [pol, mp.vto ?? mp.vt0 ?? -2, mp.beta ?? 1e-4, mp.lambda ?? 0];
  };
  // The two gate junctions as [gate, other terminal, IS, zero-bias capacitance, PB].
  const jfetGate = el => {
    const [nd, ng, ns] = el.nodes, mp = deck.models[el.model]?.params || {};
    return [[ng, ns, mp.is ?? 1e-14, mp.cgs ?? 0, mp.pb ?? 1], [ng, nd, mp.is ?? 1e-14, mp.cgd ?? 0, mp.pb ?? 1]];
  };
  const bjtParams = mname => {
    const m = deck.models[mname] || {type: 'npn', params: {}};
    const pol = m.type === 'pnp' ? -1 : 1, mp = m.params;
    const va = mp.vaf ?? mp.va ?? 0;
    const invVa = va > 0 ? 1 / va : 0;
    const be = [mp.tf ?? 0, mp.cje ?? 0, mp.vje ?? 0.75, mp.mje ?? 0.33, invVa], bc = [mp.tr ?? 0, mp.cjc ?? 0, mp.vjc ?? 0.75, mp.mjc ?? 0.33];
    return [pol, mp.is ?? 1e-15, mp.bf ?? 100, mp.br ?? 1, invVa, be, bc];
  };

  // Current g * (v(c1) - v(c2)) flowing from n1 to n2.
  const stampGm = (J, n1, n2, c1, c2, g) => {
    for (const [n, sn] of [[n1, 1], [n2, -1]]) for (const [c, sc] of [[c1, 1], [c2, -1]]) {
      if (n !== '0' && c !== '0') J[nodeIdx[n] * dim + nodeIdx[c]] += sn * sc * g;
    }
  };

  function evalFJ(x, t = null, dcOverrides = null, tranCtx = null, applyIc = false) {
    const f = new Float64Array(dim), J = new Float64Array(dim * dim), state = {};
    for (let i = 0; i < nNodes; i++) { f[i] += gmin * x[i]; J[i * dim + i] += gmin; }
    if (applyIc && deck.ic) {
      const gIc = 1e6;
      for (const [nic, vic] of Object.entries(deck.ic)) {
        if (nic in nodeIdx) { const ii = nodeIdx[nic]; f[ii] += gIc * (x[ii] - vic); J[ii * dim + ii] += gIc; }
      }
    }
    const stampG = (n1, n2, g) => {
      const i1 = nodeIdx[n1] ?? -1, i2 = nodeIdx[n2] ?? -1;
      if (i1 >= 0) J[i1 * dim + i1] += g;
      if (i2 >= 0) J[i2 * dim + i2] += g;
      if (i1 >= 0 && i2 >= 0) { J[i1 * dim + i2] -= g; J[i2 * dim + i1] -= g; }
    };
    const addI = (n1, n2, cur) => {
      const i1 = nodeIdx[n1] ?? -1, i2 = nodeIdx[n2] ?? -1;
      if (i1 >= 0) f[i1] += cur;
      if (i2 >= 0) f[i2] -= cur;
    };
    const stampLinCap = (key, n1, n2, cval) => {
      if (cval <= 0) return;
      const dv = vNode(x, n1) - vNode(x, n2), qNow = cval * dv;
      state[`q:${key}`] = qNow;
      if (tranCtx) {
        const ag0 = tranCtx.ag0, icNow = ag0 * qNow + tranCtx.hist[`q:${key}`];
        state[`i:${key}`] = icNow; addI(n1, n2, icNow); stampG(n1, n2, ag0 * cval);
      } else state[`i:${key}`] = 0;
    };

    // Nonlinear charge qNow from n1 to n2; caps lists [c1, c2, dq/dv(c1, c2)].
    const stampCharge = (key, n1, n2, qNow, caps) => {
      state[`q:${key}`] = qNow; state[`i:${key}`] = 0;
      if (!tranCtx) return;
      const ag0 = tranCtx.ag0, iNow = ag0 * qNow + tranCtx.hist[`q:${key}`];
      state[`i:${key}`] = iNow; addI(n1, n2, iNow);
      for (const [c1, c2, cap] of caps) stampGm(J, n1, n2, c1, c2, ag0 * cap);
    };

    const indFlux = {};
    for (const el of deck.elements) if (el.kind === 'L') indFlux[el.name] = el.val * x[branchIdx[el.name]];
    for (const kel of couplings) {
      const l1 = elemByName[kel.ref], l2 = elemByName[kel.ref2];
      const mv = kel.val * Math.sqrt(Math.max(0, l1.val * l2.val));
      indFlux[l1.name] += mv * x[branchIdx[l2.name]];
      indFlux[l2.name] += mv * x[branchIdx[l1.name]];
    }

    for (const el of deck.elements) {
      const k = el.kind;
      if (k === 'R') {
        const g = 1 / Math.max(1e-15, el.val);
        addI(el.nodes[0], el.nodes[1], g * (vNode(x, el.nodes[0]) - vNode(x, el.nodes[1])));
        stampG(el.nodes[0], el.nodes[1], g);
      } else if (k === 'I') {
        const iv = dcOverrides && el.name in dcOverrides ? dcOverrides[el.name] : t !== null && el.wave ? evalWave(el.wave, t) : el.dc;
        addI(el.nodes[0], el.nodes[1], iv);
      } else if (k === 'V') {
        const bi = branchIdx[el.name], i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const vv = dcOverrides && el.name in dcOverrides ? dcOverrides[el.name] : t !== null && el.wave ? evalWave(el.wave, t) : el.dc;
        const ib = x[bi];
        if (i1 >= 0) { f[i1] += ib; J[i1 * dim + bi] += 1; J[bi * dim + i1] += 1; }
        if (i2 >= 0) { f[i2] -= ib; J[i2 * dim + bi] -= 1; J[bi * dim + i2] -= 1; }
        f[bi] += vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]) - vv;
      } else if (k === 'E') {
        const bi = branchIdx[el.name], i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const ic1 = nodeIdx[el.nodes[2]] ?? -1, ic2 = nodeIdx[el.nodes[3]] ?? -1, ib = x[bi];
        if (i1 >= 0) { f[i1] += ib; J[i1 * dim + bi] += 1; J[bi * dim + i1] += 1; }
        if (i2 >= 0) { f[i2] -= ib; J[i2 * dim + bi] -= 1; J[bi * dim + i2] -= 1; }
        if (ic1 >= 0) J[bi * dim + ic1] -= el.val;
        if (ic2 >= 0) J[bi * dim + ic2] += el.val;
        f[bi] += (vNode(x, el.nodes[0]) - vNode(x, el.nodes[1])) - el.val * (vNode(x, el.nodes[2]) - vNode(x, el.nodes[3]));
      } else if (k === 'G') {
        const gm = el.val;
        addI(el.nodes[0], el.nodes[1], gm * (vNode(x, el.nodes[2]) - vNode(x, el.nodes[3])));
        const i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const ic1 = nodeIdx[el.nodes[2]] ?? -1, ic2 = nodeIdx[el.nodes[3]] ?? -1;
        if (i1 >= 0 && ic1 >= 0) J[i1 * dim + ic1] += gm;
        if (i1 >= 0 && ic2 >= 0) J[i1 * dim + ic2] -= gm;
        if (i2 >= 0 && ic1 >= 0) J[i2 * dim + ic1] -= gm;
        if (i2 >= 0 && ic2 >= 0) J[i2 * dim + ic2] += gm;
      } else if (k === 'F') {
        const bs = branchIdx[el.ref], gain = el.val;
        addI(el.nodes[0], el.nodes[1], gain * x[bs]);
        const i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        if (i1 >= 0) J[i1 * dim + bs] += gain;
        if (i2 >= 0) J[i2 * dim + bs] -= gain;
      } else if (k === 'H') {
        const bi = branchIdx[el.name], bs = branchIdx[el.ref], ib = x[bi];
        const i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        if (i1 >= 0) { f[i1] += ib; J[i1 * dim + bi] += 1; J[bi * dim + i1] += 1; }
        if (i2 >= 0) { f[i2] -= ib; J[i2 * dim + bi] -= 1; J[bi * dim + i2] -= 1; }
        J[bi * dim + bs] -= el.val;
        f[bi] += (vNode(x, el.nodes[0]) - vNode(x, el.nodes[1])) - el.val * x[bs];
      } else if (k === 'C') {
        stampLinCap(el.name, el.nodes[0], el.nodes[1], el.val);
      } else if (k === 'L') {
        const bi = branchIdx[el.name], i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const il = x[bi], dv = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]), phiNow = indFlux[el.name];
        state[`phi:${el.name}`] = phiNow; state[`v:${el.name}`] = dv;
        if (i1 >= 0) { f[i1] += il; J[i1 * dim + bi] += 1; J[bi * dim + i1] += 1; }
        if (i2 >= 0) { f[i2] -= il; J[i2 * dim + bi] -= 1; J[bi * dim + i2] -= 1; }
        if (tranCtx) {
          f[bi] += dv - (tranCtx.ag0 * phiNow + tranCtx.hist[`phi:${el.name}`]);
          J[bi * dim + bi] -= tranCtx.ag0 * el.val;
        } else f[bi] += dv;
      } else if (k === 'D') {
        const [Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv] = diodeParams(el.model);
        const vd = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]);
        addI(el.nodes[0], el.nodes[1], SEL.diode_i_z(vd, Is, nVt, bv, ibv, hasBv, gmin));
        stampG(el.nodes[0], el.nodes[1], SEL.diode_g_z(vd, Is, nVt, bv, ibv, hasBv, gmin));
        if (tt > 0 || cj0 > 0) {
          stampCharge(el.name, el.nodes[0], el.nodes[1], SEL.diode_q_z(vd, Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv),
            [[el.nodes[0], el.nodes[1], SEL.diode_c_z(vd, Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv)]]);
        }
      } else if (k === 'M') {
        const [nd, ng, ns, nb] = el.nodes, [pol, vt, kp, lam, cgs, cgd, cbd] = mosParams(el);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const ids = pol * SEL.mos_ids(vgs, vds, vt, kp, lam, gmin);
        const gm = SEL.mos_gm(vgs, vds, vt, kp, lam, gmin), gds = SEL.mos_gds(vgs, vds, vt, kp, lam, gmin);
        addI(nd, ns, ids);
        const idi = nodeIdx[nd] ?? -1, igi = nodeIdx[ng] ?? -1, isi = nodeIdx[ns] ?? -1;
        if (idi >= 0) { J[idi * dim + idi] += gds; if (igi >= 0) J[idi * dim + igi] += gm; if (isi >= 0) J[idi * dim + isi] -= gm + gds; }
        if (isi >= 0) { J[isi * dim + isi] += gm + gds; if (idi >= 0) J[isi * dim + idi] -= gds; if (igi >= 0) J[isi * dim + igi] -= gm; }
        stampLinCap(`${el.name}:gs`, ng, ns, cgs);
        stampLinCap(`${el.name}:gd`, ng, nd, cgd);
        if (cbd[0] > 0) {
          const vbd = pol * (vNode(x, nb) - vNode(x, nd));
          stampCharge(`${el.name}:bd`, nb, nd, pol * SEL.diode_q(vbd, 0, 1, 0, ...cbd), [[nb, nd, SEL.diode_c(vbd, 0, 1, 0, ...cbd)]]);
        }
      } else if (k === 'J') {
        const [nd, ng, ns] = el.nodes, [pol, vto, beta, lam] = jfetParams(el.model);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const ids = pol * SEL.jfet_ids(vgs, vds, vto, beta, lam, 0);
        const gm = SEL.jfet_gm(vgs, vds, vto, beta, lam, 0), gds = SEL.jfet_gds(vgs, vds, vto, beta, lam, 0);
        addI(nd, ns, ids);
        const idi = nodeIdx[nd] ?? -1, igi = nodeIdx[ng] ?? -1, isi = nodeIdx[ns] ?? -1;
        if (idi >= 0) { J[idi * dim + idi] += gds; if (igi >= 0) J[idi * dim + igi] += gm; if (isi >= 0) J[idi * dim + isi] -= gm + gds; }
        if (isi >= 0) { J[isi * dim + isi] += gm + gds; if (idi >= 0) J[isi * dim + idi] -= gds; if (igi >= 0) J[isi * dim + igi] -= gm; }
        jfetGate(el).forEach(([n1, n2, Is, cj0, pb], g) => {
          const vj = pol * (vNode(x, n1) - vNode(x, n2));
          addI(n1, n2, pol * SEL.diode_i(vj, Is, VT_NOM, gmin)); stampG(n1, n2, SEL.diode_g(vj, Is, VT_NOM, gmin));
          if (cj0 > 0) stampCharge(`${el.name}:${g ? 'gd' : 'gs'}`, n1, n2, pol * SEL.diode_q(vj, Is, VT_NOM, 0, cj0, pb, 0.5), [[n1, n2, SEL.diode_c(vj, Is, VT_NOM, 0, cj0, pb, 0.5)]]);
        });
      } else if (k === 'Q') {
        const [nc, nb, ne] = el.nodes, [pol, Is, bf, br, invVa, be, bc] = bjtParams(el.model);
        const vbe = pol * (vNode(x, nb) - vNode(x, ne)), vbc = pol * (vNode(x, nb) - vNode(x, nc));
        const ic = pol * SEL.bjt_ic(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const ib = pol * SEL.bjt_ib(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const icBe = SEL.bjt_ic_be(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const icBc = SEL.bjt_ic_bc(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const ibBe = SEL.bjt_ib_be(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const ibBc = SEL.bjt_ib_bc(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const ici = nodeIdx[nc] ?? -1, ibi = nodeIdx[nb] ?? -1, iei = nodeIdx[ne] ?? -1;
        if (ici >= 0) f[ici] += ic;
        if (ibi >= 0) f[ibi] += ib;
        if (iei >= 0) f[iei] -= ic + ib;
        const dic = [-icBc, icBe + icBc, -icBe], dib = [-ibBc, ibBe + ibBc, -ibBe];
        const die = [-(dic[0] + dib[0]), -(dic[1] + dib[1]), -(dic[2] + dib[2])];
        const cols = [ici, ibi, iei];
        for (const [ri, row] of [[ici, dic], [ibi, dib], [iei, die]]) {
          if (ri >= 0) for (let c = 0; c < 3; c++) if (cols[c] >= 0) J[ri * dim + cols[c]] += row[c];
        }
        if (be[0] > 0 || be[1] > 0) {
          stampCharge(`${el.name}:be`, nb, ne, pol * SEL.bjt_qbe(vbe, vbc, Is, VT_NOM, ...be),
            [[nb, ne, SEL.bjt_cbe_be(vbe, vbc, Is, VT_NOM, ...be)], [nb, nc, SEL.bjt_cbe_bc(vbe, vbc, Is, VT_NOM, ...be)]]);
        }
        if (bc[0] > 0 || bc[1] > 0) {
          stampCharge(`${el.name}:bc`, nb, nc, pol * SEL.diode_q(vbc, Is, VT_NOM, ...bc), [[nb, nc, SEL.diode_c(vbc, Is, VT_NOM, ...bc)]]);
        }
      }
    }
    if (tranCtx) {
      for (const kel of couplings) {
        const l1 = elemByName[kel.ref], l2 = elemByName[kel.ref2];
        const mv = kel.val * Math.sqrt(Math.max(0, l1.val * l2.val));
        const b1 = branchIdx[l1.name], b2 = branchIdx[l2.name];
        J[b1 * dim + b2] -= tranCtx.ag0 * mv;
        J[b2 * dim + b1] -= tranCtx.ag0 * mv;
      }
    }
    return {f, J, state};
  }

  function limitStep(xOld, dx) {
    const xTry = new Float64Array(dim);
    for (let i = 0; i < dim; i++) xTry[i] = xOld[i] + dx[i];
    let scale = 1;
    for (const el of deck.elements) {
      if (el.kind === 'D') {
        const [Is, nVt, , , , , bv, ibv, hasBv] = diodeParams(el.model);
        const vcrit = nVt * Math.log(nVt / (Math.SQRT2 * Math.max(1e-30, Is)));
        const vold = vNode(xOld, el.nodes[0]) - vNode(xOld, el.nodes[1]);
        const vnew = vNode(xTry, el.nodes[0]) - vNode(xTry, el.nodes[1]);
        let vlim = pnjlim(vnew, vold, nVt, vcrit);
        if (hasBv > 0.5 && -vnew - bv > 0) {
          const vcz = nVt * Math.log(nVt / (Math.SQRT2 * Math.max(1e-30, ibv)));
          vlim = -(pnjlim(-vnew - bv, -vold - bv, nVt, vcz) + bv);
        }
        if (Math.abs(vnew - vold) > 1e-12) scale = Math.min(scale, Math.abs(vlim - vold) / Math.abs(vnew - vold));
      } else if (el.kind === 'Q' || el.kind === 'J') {
        // JFET drain, gate, source: the junctions sit in the same places as collector, base, emitter
        const [nc, nb, ne] = el.nodes, [pol, Is] = el.kind === 'Q' ? bjtParams(el.model) : [jfetParams(el.model)[0], jfetGate(el)[0][2]];
        const vcrit = VT_NOM * Math.log(VT_NOM / (Math.SQRT2 * Math.max(1e-30, Is)));
        for (const [na, ncat] of [[nb, ne], [nb, nc]]) {
          const vold = pol * (vNode(xOld, na) - vNode(xOld, ncat));
          const vnew = pol * (vNode(xTry, na) - vNode(xTry, ncat));
          const vlim = pnjlim(vnew, vold, VT_NOM, vcrit);
          if (Math.abs(vnew - vold) > 1e-12) scale = Math.min(scale, Math.abs(vlim - vold) / Math.abs(vnew - vold));
        }
      }
    }
    const s = Math.max(0.02, scale), out = new Float64Array(dim);
    for (let i = 0; i < dim; i++) out[i] = xOld[i] + s * dx[i];
    return out;
  }

  function solveNR(xInit = null, t = null, dcOverrides = null, tranCtx = null, applyIc = false, maxIter = 130) {
    const negF = new Float64Array(dim);
    const newton = (x, iters, tm, overrides) => {
      let state = {}, kclErr = 0;
      for (let it = 1; it <= iters; it++) {
        const r = evalFJ(x, tm, overrides, tranCtx, applyIc);
        state = r.state; kclErr = 0;
        for (let i = 0; i < dim; i++) { kclErr = Math.max(kclErr, Math.abs(r.f[i])); negF[i] = -r.f[i]; }
        if (kclErr < 1e-15) return {x, state, kclErr, it, ok: true};
        const dx = solveReal(r.J, negF);
        let step = 0;
        for (let i = 0; i < dim; i++) step = Math.max(step, Math.abs(dx[i]));
        // A small residual alone is not enough: 1e-11 A into 100 kohm is still 1 uV.
        if ((kclErr < 1e-11 && step < 1e-10) || (kclErr < 1e-9 && step < 1e-12)) return {x, state, kclErr, it, ok: true};
        x = limitStep(x, dx);
      }
      return {x, state, kclErr, it: iters, ok: false};
    };
    const first = newton(xInit ? Float64Array.from(xInit) : new Float64Array(dim), maxIter, t, dcOverrides);
    if (first.ok) return first;
    let x = first.x, kclErr;
    if (!xInit && !tranCtx) {
      x = new Float64Array(dim);
      for (let step = 1; step <= 10; step++) {
        const scaled = {};
        for (const el of deck.elements) if (el.kind === 'V' || el.kind === 'I') scaled[el.name] = (step / 10) * (dcOverrides?.[el.name] ?? el.dc);
        x = newton(x, 80, null, scaled).x;
      }
    }
    const r = evalFJ(x, t, dcOverrides, tranCtx, applyIc);
    kclErr = 0;
    for (let i = 0; i < dim; i++) kclErr = Math.max(kclErr, Math.abs(r.f[i]));
    if (!(kclErr < 1e-5)) throw new Error(`KCL Drift: max residual = ${kclErr.toExponential(2)} A`);
    return {x, state: r.state, kclErr, it: maxIter};
  }

  // .tran with step control by local truncation error; see run_tran in ospice.py.
  function runTran(tstep, tstop) {
    const n = Math.max(1, Math.ceil(tstop / tstep - 1e-9)), dt = tstop / n, tiny = 1e-9 * dt, hMin = 1e-6 * dt;
    const fixed = deck.options.step === 'fixed', gear = deck.options.method === 'gear', hMax = fixed ? dt : Math.max(dt, tstop / 50);
    const labels = [...nodes.map(k => `v(${k})`), ...branchElems.map(e => `i(${e.name})`)];
    const time = Float64Array.from({length: n + 1}, (_, k) => k * dt), out = labels.map(() => new Float64Array(n + 1));
    let {x, state, kclErr: worst} = solveNR(null, 0, null, null, !!deck.ic && Object.keys(deck.ic).length > 0);
    x.forEach((v, i) => { out[i][0] = v; });
    const qKeys = Object.keys(state).filter(k => k.startsWith('q:') || k.startsWith('phi:'));
    const rateKeys = qKeys.map(k => k.startsWith('phi:') ? `v:${k.slice(4)}` : `i:${k.slice(2)}`);      // dq/dt, dphi/dt
    const qMax = qKeys.map(k => Math.max(Q_FLOOR, Math.abs(state[k])));
    const xMax = labels.map((_, i) => Math.max(i < nNodes ? 1e-6 : 1e-9, Math.abs(x[i])));
    const marks = [...new Set(deck.elements.flatMap(e => waveCorners(e.wave, tstop)))].sort((p, q) => p - q).filter((c, i, all) => c > tiny && c < tstop - tiny && (i === 0 || c - all[i - 1] > 0));
    marks.push(tstop);
    let t = 0, next = 1, steps = 0, rejected = 0;
    for (const mark of marks) {
      if (mark - t <= tiny && mark !== tstop) continue;
      const start = {t, x, state, next};
      // qs: charge history from the corner on. xs: solution history from the first step after it,
      // because currents and resistive voltages may jump at the corner itself.
      let qs = [{t, y: qKeys.map(k => state[k])}], xs = [], h = dt / 256, land = fixed;
      while (mark - t > tiny) {
        const end = land && next <= n && next * dt < mark - tiny ? next * dt : mark;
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
        try { r = solveNR(x, tNew, null, {ag0, hist}, false); }
        catch (e) { if (fixed || hNow <= hMin) throw e; rejected++; h = hNow / 8; continue; }
        const qNew = qKeys.map(k => r.state[k]), xNew = r.x;
        // Largest error over its tolerance: charges by local truncation, outputs by interpolation.
        let errQ = 0, errX = 0;
        if (!fixed && qs.length >= 2) {
          const ts = [...qs.map(p => p.t), tNew], c = qs.length === 2 ? (ts[1] - ts[0]) ** 2
            : gear ? (hNow * (hNow + hPrev)) ** 2 / (2 * hNow + hPrev) : hNow ** 3 / 2;
          for (let i = 0; i < qKeys.length; i++) {
            const d = dividedDiffs(ts, [...qs.map(p => p.y[i]), qNew[i]]);
            errQ = Math.max(errQ, c * Math.abs(d[d.length - 1]) / (TRAN_RELTOL * Math.max(qMax[i], Math.abs(qNew[i]))));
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
          } else h = Math.max(hMin, hNow * Math.max(0.1, 0.8 / Math.cbrt(errQ)));
          continue;
        }
        // Too curved to interpolate: step onto the output instead. Shrinking further would not help,
        // since a current that rings under the trapezoidal rule rings at any step.
        if (errX > 1 && !land && next <= n && next * dt < tNew - tiny) { rejected++; land = true; continue; }
        land = fixed || errX > 1;
        steps++;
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
        qNew.forEach((q, i) => { qMax[i] = Math.max(qMax[i], Math.abs(q)); });
        xNew.forEach((v, i) => { xMax[i] = Math.max(xMax[i], Math.abs(v)); });
        worst = Math.max(worst, r.kclErr);
        x = xNew; state = r.state; t = tNew;
        const grow = fixed || qs.length === 2 ? 2 : Math.min(2, 0.8 / Math.cbrt(Math.max(1e-9, errQ)));
        // A step cut short by a mark says nothing against the step before it.
        if (hNow === left && !first && grow >= 1) h = Math.min(hMax, Math.max(h, grow * hNow));
        else h = Math.min(hMax, Math.max(hMin, hNow * Math.max(0.5, grow)));
      }
    }
    return {kind: 'tran', time, traces: Object.fromEntries(labels.map((k, i) => [k, out[i]])), worstKcl: worst, steps, rejected};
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
        const dv = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]), cur = dv / Math.max(1e-15, el.val);
        devInfo[el.name] = {kind: 'R', v: dv, i: cur, p: dv * cur};
      } else if (el.kind === 'D') {
        const [Is, nVt, , , , , bv, ibv, hasBv] = diodeParams(el.model);
        const vd = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]);
        const id = SEL.diode_i_z(vd, Is, nVt, bv, ibv, hasBv, gmin), gd = SEL.diode_g_z(vd, Is, nVt, bv, ibv, hasBv, gmin);
        devInfo[el.name] = {kind: 'D', v: vd, i: id, gd, p: vd * id};
      } else if (el.kind === 'M') {
        const [nd, ng, ns] = el.nodes, [pol, vt, kp, lam] = mosParams(el);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const id = pol * SEL.mos_ids(vgs, vds, vt, kp, lam, gmin);
        const gm = SEL.mos_gm(vgs, vds, vt, kp, lam, gmin), gds = SEL.mos_gds(vgs, vds, vt, kp, lam, gmin);
        devInfo[el.name] = {kind: 'M', vgs: pol * vgs, vds: pol * vds, i: id, gm, gds, p: (vNode(x, nd) - vNode(x, ns)) * id};
      } else if (el.kind === 'J') {
        const [nd, ng, ns] = el.nodes, [pol, vto, beta, lam] = jfetParams(el.model);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const id = pol * SEL.jfet_ids(vgs, vds, vto, beta, lam, 0);
        const gm = SEL.jfet_gm(vgs, vds, vto, beta, lam, 0);
        devInfo[el.name] = {kind: 'J', vgs: pol * vgs, vds: pol * vds, i: id, gm, p: (vNode(x, nd) - vNode(x, ns)) * id};
      } else if (el.kind === 'Q') {
        const [nc, nb, ne] = el.nodes, [pol, Is, bf, br, invVa] = bjtParams(el.model);
        const vbe = pol * (vNode(x, nb) - vNode(x, ne)), vbc = pol * (vNode(x, nb) - vNode(x, nc));
        const ic = pol * SEL.bjt_ic(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const ib = pol * SEL.bjt_ib(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        const gm = SEL.bjt_ic_be(vbe, vbc, Is, bf, br, VT_NOM, invVa, gmin);
        devInfo[el.name] = {kind: 'Q', vbe: pol * vbe, vce: vNode(x, nc) - vNode(x, ne), i: ic, ib, gm, p: (vNode(x, nc) - vNode(x, ne)) * ic + (vNode(x, nb) - vNode(x, ne)) * ib};
      } else if ('VLEH'.includes(el.kind)) {
        const dv = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]), cur = x[branchIdx[el.name]];
        devInfo[el.name] = {kind: el.kind, v: dv, i: cur, p: dv * cur};
      }
    }
    return devInfo;
  }

  function buildAcReactive(xOp) {
    const Cac = new Float64Array(dim * dim), br = new Float64Array(dim), bi = new Float64Array(dim);
    const stampC = (n1, n2, c) => {
      if (c <= 0) return;
      const i1 = nodeIdx[n1] ?? -1, i2 = nodeIdx[n2] ?? -1;
      if (i1 >= 0) Cac[i1 * dim + i1] += c;
      if (i2 >= 0) Cac[i2 * dim + i2] += c;
      if (i1 >= 0 && i2 >= 0) { Cac[i1 * dim + i2] -= c; Cac[i2 * dim + i1] -= c; }
    };
    for (const el of deck.elements) {
      if (el.kind === 'C') stampC(el.nodes[0], el.nodes[1], el.val);
      else if (el.kind === 'L') { const idx = branchIdx[el.name]; Cac[idx * dim + idx] -= el.val; }
      else if (el.kind === 'D') {
        const [Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv] = diodeParams(el.model);
        if (tt > 0 || cj0 > 0) stampC(el.nodes[0], el.nodes[1], SEL.diode_c_z(vNode(xOp, el.nodes[0]) - vNode(xOp, el.nodes[1]), Is, nVt, tt, cj0, phi0, mj, bv, ibv, hasBv));
      } else if (el.kind === 'M') {
        const [nd, ng, ns, nb] = el.nodes, [pol, , , , cgs, cgd, cbd] = mosParams(el);
        stampC(ng, ns, cgs); stampC(ng, nd, cgd); 
        if (cbd[0] > 0) stampC(nb, nd, SEL.diode_c(pol * (vNode(xOp, nb) - vNode(xOp, nd)), 0, 1, 0, ...cbd));
      } else if (el.kind === 'J') {
        const [pol] = jfetParams(el.model);
        for (const [n1, n2, Is, cj0, pb] of jfetGate(el)) if (cj0 > 0) stampC(n1, n2, SEL.diode_c(pol * (vNode(xOp, n1) - vNode(xOp, n2)), Is, VT_NOM, 0, cj0, pb, 0.5));
      } else if (el.kind === 'Q') {
        const [nc, nb, ne] = el.nodes, [pol, Is, , , , be, bc] = bjtParams(el.model);
        const vbe = pol * (vNode(xOp, nb) - vNode(xOp, ne)), vbc = pol * (vNode(xOp, nb) - vNode(xOp, nc));
        if (be[0] > 0 || be[1] > 0) {
          stampGm(Cac, nb, ne, nb, ne, SEL.bjt_cbe_be(vbe, vbc, Is, VT_NOM, ...be));
          stampGm(Cac, nb, ne, nb, nc, SEL.bjt_cbe_bc(vbe, vbc, Is, VT_NOM, ...be));
        }
        if (bc[0] > 0 || bc[1] > 0) stampC(nb, nc, SEL.diode_c(vbc, Is, VT_NOM, ...bc));
      } else if (el.kind === 'V' && el.acMag) {
        const idx = branchIdx[el.name], ph = (el.acPhase * Math.PI) / 180;
        br[idx] += el.acMag * Math.cos(ph); bi[idx] += el.acMag * Math.sin(ph);
      } else if (el.kind === 'I' && el.acMag) {
        const ph = (el.acPhase * Math.PI) / 180, pr = el.acMag * Math.cos(ph), pi = el.acMag * Math.sin(ph);
        const i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        if (i1 >= 0) { br[i1] -= pr; bi[i1] -= pi; }
        if (i2 >= 0) { br[i2] += pr; bi[i2] += pi; }
      }
    }
    for (const kel of couplings) {
      const l1 = elemByName[kel.ref], l2 = elemByName[kel.ref2];
      const mv = kel.val * Math.sqrt(Math.max(0, l1.val * l2.val));
      const b1 = branchIdx[l1.name], b2 = branchIdx[l2.name];
      Cac[b1 * dim + b2] -= mv; Cac[b2 * dim + b1] -= mv;
    }
    return {Cac, br, bi};
  }

  function computeSens(xOp, Jdc, outNode) {
    if (!(outNode in nodeIdx)) return null;
    const outI = nodeIdx[outNode], eOut = new Float64Array(dim);
    eOut[outI] = 1;
    const adj = solveReal(Jdc, eOut, true), items = [];
    for (const el of deck.elements) {
      if (el.kind === 'R') {
        const dv = vNode(xOp, el.nodes[0]) - vNode(xOp, el.nodes[1]), dfDp = -dv / (el.val * el.val);
        const a1 = el.nodes[0] !== '0' ? adj[nodeIdx[el.nodes[0]]] : 0, a2 = el.nodes[1] !== '0' ? adj[nodeIdx[el.nodes[1]]] : 0;
        const dvDp = -((a1 - a2) * dfDp);
        items.push({element: el.name, param: 'R', value: el.val, dvDp, norm: dvDp * el.val});
      } else if (el.kind === 'V') {
        const dvDp = adj[branchIdx[el.name]];
        items.push({element: el.name, param: 'DC', value: el.dc, dvDp, norm: dvDp * el.dc});
      } else if (el.kind === 'I') {
        const a1 = el.nodes[0] !== '0' ? adj[nodeIdx[el.nodes[0]]] : 0, a2 = el.nodes[1] !== '0' ? adj[nodeIdx[el.nodes[1]]] : 0;
        const dvDp = -(a1 - a2);
        items.push({element: el.name, param: 'DC', value: el.dc, dvDp, norm: dvDp * el.dc});
      } else if (el.kind === 'D') {
        const [Is, nVt, , , , , bv, ibv, hasBv] = diodeParams(el.model);
        const vd = vNode(xOp, el.nodes[0]) - vNode(xOp, el.nodes[1]);
        const dfDis = SEL.diode_i(vd, Is, nVt, 0) / Math.max(1e-30, Is);
        const a1 = el.nodes[0] !== '0' ? adj[nodeIdx[el.nodes[0]]] : 0, a2 = el.nodes[1] !== '0' ? adj[nodeIdx[el.nodes[1]]] : 0;
        const dvDis = -((a1 - a2) * dfDis);
        items.push({element: el.name, param: 'IS', value: Is, dvDp: dvDis, norm: dvDis * Is});
        if (hasBv > 0.5) {
          const uz = -(vd + bv) / nVt, dfDbv = (ibv / nVt) * Math.exp(Math.min(uz, 35));
          const dvDbv = -((a1 - a2) * dfDbv);
          items.push({element: el.name, param: 'BV', value: bv, dvDp: dvDbv, norm: dvDbv * bv});
        }
      }
    }
    return {kind: 'sens', outNode, vOut: xOp[outI], items};
  }

  function computeNoise(xOp, Jdc, outNode, vinName, sk, pts, fstart, fstop) {
    if (!(outNode in nodeIdx)) return null;
    const {Cac} = buildAcReactive(xOp);
    const freq = freqGrid(sk, pts, fstart, fstop), nTot = freq.length;
    const outI = nodeIdx[outNode], eR = new Float64Array(dim), eI = new Float64Array(dim);
    eR[outI] = 1;
    const sources = [];
    for (const el of deck.elements) {
      const i1 = el.nodes?.[0] ? (nodeIdx[el.nodes[0]] ?? -1) : -1, i2 = el.nodes?.[1] ? (nodeIdx[el.nodes[1]] ?? -1) : -1;
      if (el.kind === 'R') sources.push([i1, i2, (4 * BOLTZMANN_K * TEMP_K) / Math.max(1e-15, el.val)]);
      else if (el.kind === 'D') {
        const [Is, nVt, , , , , bv, ibv, hasBv] = diodeParams(el.model);
        const id = Math.abs(SEL.diode_i_z(vNode(xOp, el.nodes[0]) - vNode(xOp, el.nodes[1]), Is, nVt, bv, ibv, hasBv, 0));
        sources.push([i1, i2, 2 * Q_ELEM * id]);
      } else if (el.kind === 'M') {
        const [nd, ng, ns] = el.nodes, [pol, vt, kp, lam] = mosParams(el);
        const gm = SEL.mos_gm(pol * (vNode(xOp, ng) - vNode(xOp, ns)), pol * (vNode(xOp, nd) - vNode(xOp, ns)), vt, kp, lam, 0);
        sources.push([nodeIdx[nd] ?? -1, nodeIdx[ns] ?? -1, (8 / 3) * BOLTZMANN_K * TEMP_K * Math.abs(gm)]);
      } else if (el.kind === 'J') {
        const [nd, ng, ns] = el.nodes, [pol, vto, beta, lam] = jfetParams(el.model);
        const gm = SEL.jfet_gm(pol * (vNode(xOp, ng) - vNode(xOp, ns)), pol * (vNode(xOp, nd) - vNode(xOp, ns)), vto, beta, lam, 0);
        sources.push([nodeIdx[nd] ?? -1, nodeIdx[ns] ?? -1, (8 / 3) * BOLTZMANN_K * TEMP_K * Math.abs(gm)]);
      } else if (el.kind === 'Q') {
        const [nc, nb, ne] = el.nodes, [pol, Is, bf, br, invVa] = bjtParams(el.model);
        const vbe = pol * (vNode(xOp, nb) - vNode(xOp, ne)), vbc = pol * (vNode(xOp, nb) - vNode(xOp, nc));
        const ic = Math.abs(SEL.bjt_ic(vbe, vbc, Is, bf, br, VT_NOM, invVa, 0)), ib = Math.abs(SEL.bjt_ib(vbe, vbc, Is, bf, br, VT_NOM, invVa, 0));
        sources.push([nodeIdx[nc] ?? -1, nodeIdx[ne] ?? -1, 2 * Q_ELEM * ic]);
        sources.push([nodeIdx[nb] ?? -1, nodeIdx[ne] ?? -1, 2 * Q_ELEM * ib]);
      }
    }
    const onoise = new Float64Array(nTot), inoise = new Float64Array(nTot), Ai = new Float64Array(dim * dim);
    const bvR = new Float64Array(dim), bvI = new Float64Array(dim);
    if (vinName && vinName in branchIdx) bvR[branchIdx[vinName]] = 1;
    for (let k = 0; k < nTot; k++) {
      const w = 2 * Math.PI * freq[k];
      for (let m = 0; m < dim * dim; m++) Ai[m] = w * Cac[m];
      const [ar, ai] = solveComplex(Jdc, Ai, eR, eI, true);
      let sv = 0;
      for (const [n1, n2, si] of sources) {
        const zr = (n1 >= 0 ? ar[n1] : 0) - (n2 >= 0 ? ar[n2] : 0);
        const zi = (n1 >= 0 ? ai[n1] : 0) - (n2 >= 0 ? ai[n2] : 0);
        sv += (zr * zr + zi * zi) * si;
      }
      onoise[k] = Math.sqrt(Math.max(0, sv));
      if (vinName && vinName in branchIdx) {
        const [gr, gi] = solveComplex(Jdc, Ai, bvR, bvI, false);
        inoise[k] = onoise[k] / Math.max(1e-30, Math.hypot(gr[outI], gi[outI]));
      }
    }
    let integ = 0;
    for (let k = 0; k < nTot - 1; k++) integ += 0.5 * (onoise[k] ** 2 + onoise[k + 1] ** 2) * (freq[k + 1] - freq[k]);
    return {kind: 'noise', outNode, freq, onoise, inoise, integratedRmsV: Math.sqrt(Math.max(0, integ))};
  }

  const results = {};
  const opBase = solveNR();
  const {J: JdcBase} = evalFJ(opBase.x);
  const defaultOutNode = nodes.includes('out') ? 'out' : nodes[nodes.length - 1] || '';
  const defaultVin = branchElems[0]?.name || '';
  results.op = {kind: 'op', values: packPoint(opBase.x), devices: inspectDevices(opBase.x), worstKcl: opBase.kclErr, iterations: opBase.it};
  if (defaultOutNode) {
    results.autoSens = computeSens(opBase.x, JdcBase, defaultOutNode);
    results.autoNoise = computeNoise(opBase.x, JdcBase, defaultOutNode, defaultVin, 'dec', 20, 10, 1e6);
  }

  for (const {kind, args} of deck.analyses) {
    if (kind === 'op') {
      // already populated in results.op
    } else if (kind === 'dc') {
      const [src, start, stop, step] = args;
      const nSteps = Math.floor(Math.abs(stop - start) / Math.abs(step) + 1e-9) + 1;
      const sStep = stop >= start ? Math.abs(step) : -Math.abs(step);
      const sweep = new Float64Array(nSteps);
      for (let i = 0; i < nSteps; i++) sweep[i] = start + i * sStep;

      if (args.length >= 8) {
        const [, , , , src2, start2, stop2, step2] = args;
        const n2 = Math.floor(Math.abs(stop2 - start2) / Math.abs(step2) + 1e-9) + 1;
        const s2 = stop2 >= start2 ? Math.abs(step2) : -Math.abs(step2);
        const sweep2 = new Float64Array(n2), curves = [];
        let worst = 0;
        for (let j = 0; j < n2; j++) {
          const v2 = start2 + j * s2; sweep2[j] = v2;
          const tr = {};
          for (const n of nodes) tr[`v(${n})`] = new Float64Array(nSteps);
          for (const el of branchElems) tr[`i(${el.name})`] = new Float64Array(nSteps);
          let xPrev = null;
          for (let i = 0; i < nSteps; i++) {
            const r = solveNR(xPrev, null, {[src]: sweep[i], [src2]: v2});
            xPrev = r.x; worst = Math.max(worst, r.kclErr);
            for (const n of nodes) tr[`v(${n})`][i] = xPrev[nodeIdx[n]];
            for (const el of branchElems) tr[`i(${el.name})`][i] = xPrev[branchIdx[el.name]];
          }
          curves.push({v2, traces: tr});
        }
        results.dc = {kind: 'dc2', src, src2, sweep, sweep2, curves, traces: curves[curves.length - 1].traces, worstKcl: worst, op: results.op.values};
      } else {
        const traces = {};
        for (const n of nodes) traces[`v(${n})`] = new Float64Array(nSteps);
        for (const el of branchElems) traces[`i(${el.name})`] = new Float64Array(nSteps);
        let xPrev = null, worst = 0;
        for (let i = 0; i < nSteps; i++) {
          const r = solveNR(xPrev, null, {[src]: sweep[i]});
          xPrev = r.x; worst = Math.max(worst, r.kclErr);
          for (const n of nodes) traces[`v(${n})`][i] = xPrev[nodeIdx[n]];
          for (const el of branchElems) traces[`i(${el.name})`][i] = xPrev[branchIdx[el.name]];
        }
        results.dc = {kind: 'dc', src, sweep, traces, worstKcl: worst, op: results.op.values};
      }
    } else if (kind === 'ac') {
      const [sk, pts, fstart, fstop] = args;
      const freq = freqGrid(sk, pts, fstart, fstop), nTot = freq.length;
      const {Cac, br, bi} = buildAcReactive(opBase.x);
      const magDb = {}, phaseDeg = {}, re = {}, im = {};
      for (const n of nodes) { magDb[`v(${n})`] = new Float64Array(nTot); phaseDeg[`v(${n})`] = new Float64Array(nTot); re[`v(${n})`] = new Float64Array(nTot); im[`v(${n})`] = new Float64Array(nTot); }
      const Ai = new Float64Array(dim * dim);
      for (let k = 0; k < nTot; k++) {
        const w = 2 * Math.PI * freq[k];
        for (let m = 0; m < dim * dim; m++) Ai[m] = w * Cac[m];
        const [xr, xi] = solveComplex(JdcBase, Ai, br, bi);
        for (const n of nodes) {
          const idx = nodeIdx[n], vr = xr[idx], vi = xi[idx];
          re[`v(${n})`][k] = vr; im[`v(${n})`][k] = vi;
          magDb[`v(${n})`][k] = 20 * Math.log10(Math.max(1e-30, Math.hypot(vr, vi)));
          phaseDeg[`v(${n})`][k] = (Math.atan2(vi, vr) * 180) / Math.PI;
        }
      }
      results.ac = {kind: 'ac', freq, magDb, phaseDeg, re, im, op: results.op.values, worstKcl: opBase.kclErr};
    } else if (kind === 'tran') {
      results.tran = {...runTran(...args), op: results.op.values};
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
