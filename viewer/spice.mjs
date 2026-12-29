// General-topology float64 SPICE engine (MNA) for the browser and Node parity tests.
// Every nonlinear device evaluation and Jacobian conductance comes from ./devices.sel.mjs,
// compiled directly from sel/devices.sel via `sel2metal ir`.

import * as SEL from './devices.sel.mjs';

const VT_300K = 0.025852;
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
  const val = Number(m[1]);
  const suf = m[2].toLowerCase();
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

export function parseDeck(text) {
  const raw = text.split(/\r?\n/);
  const title = (raw[0] || 'untitled').trim();
  const joined = [];
  for (let idx = 0; idx < raw.length; idx++) {
    const s0 = raw[idx].trim();
    if (idx === 0 && !/^([*.]|[RCLVIDMQEG])\b/i.test(s0) && !/^[RCLVIDMQEG]/i.test(s0)) continue;
    const line = raw[idx].split(/[;$]/)[0].trim();
    if (!line || line.startsWith('*')) continue;
    if (line.startsWith('+') && joined.length) joined[joined.length - 1] += ' ' + line.slice(1).trim();
    else joined.push(line);
  }
  const params = {}, models = {}, analyses = [], elemLines = [];
  for (const line of joined) {
    if (line.startsWith('.')) {
      const toks = line.split(/\s+/);
      const cmd = toks[0].toLowerCase();
      if (cmd === '.end') break;
      if (cmd === '.param') {
        for (const m of line.slice(6).matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s]+)/g)) params[m[1].toLowerCase()] = parseVal(m[2], params);
      } else if (cmd === '.model') {
        const m = line.match(/\.model\s+(\S+)\s+([A-Za-z0-9_]+)\s*\(?([^)]*)\)?/i);
        if (m) {
          const mp = {};
          for (const kv of m[3].matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s,)]+)/g)) mp[kv[1].toLowerCase()] = parseVal(kv[2], params);
          models[m[1].toLowerCase()] = {type: m[2].toLowerCase(), params: mp};
        }
      } else if (cmd === '.op') analyses.push({kind: 'op', args: []});
      else if (cmd === '.dc' && toks.length >= 5) analyses.push({kind: 'dc', args: [toks[1].toLowerCase(), parseVal(toks[2], params), parseVal(toks[3], params), parseVal(toks[4], params)]});
      else if (cmd === '.ac' && toks.length >= 5) analyses.push({kind: 'ac', args: [toks[1].toLowerCase(), Math.round(parseVal(toks[2], params)), parseVal(toks[3], params), parseVal(toks[4], params)]});
      else if (cmd === '.tran' && toks.length >= 3) analyses.push({kind: 'tran', args: [parseVal(toks[1], params), parseVal(toks[2], params)]});
    } else elemLines.push(line);
  }
  const norm = n => (n.toLowerCase() === '0' || n.toLowerCase() === 'gnd' ? '0' : n.toLowerCase());
  const elements = [];
  for (const line of elemLines) {
    const lead = line[0].toUpperCase(), toks = line.split(/\s+/), name = toks[0].toLowerCase();
    if (lead === 'R' || lead === 'C' || lead === 'L') {
      elements.push({kind: lead, name, nodes: [norm(toks[1]), norm(toks[2])], val: parseVal(toks[3], params)});
    } else if (lead === 'V' || lead === 'I') {
      const rest = line.replace(/^\S+\s+\S+\s+\S+\s*/, '');
      const sp = parseSourceSpec(rest || '0', params);
      elements.push({kind: lead, name, nodes: [norm(toks[1]), norm(toks[2])], val: sp.dc, ...sp});
    } else if (lead === 'D') {
      elements.push({kind: 'D', name, nodes: [norm(toks[1]), norm(toks[2])], model: (toks[3] || 'd_default').toLowerCase()});
    } else if (lead === 'M') {
      const extra = {};
      for (const kv of line.matchAll(/([A-Za-z_]\w*)\s*=\s*([^\s]+)/g)) extra[kv[1].toLowerCase()] = parseVal(kv[2], params);
      const pos = toks.slice(1).filter(t => !t.includes('='));
      const [nd, ng, ns, nb, model] = pos.length >= 5
        ? [norm(pos[0]), norm(pos[1]), norm(pos[2]), norm(pos[3]), pos[4].toLowerCase()]
        : [norm(pos[0]), norm(pos[1]), norm(pos[2]), norm(pos[2]), pos[3].toLowerCase()];
      elements.push({kind: 'M', name, nodes: [nd, ng, ns, nb], model, extra});
    } else if (lead === 'Q') {
      const pos = toks.slice(1).filter(t => !t.includes('='));
      elements.push({kind: 'Q', name, nodes: [norm(pos[0]), norm(pos[1]), norm(pos[2])], model: (pos[3] || 'npn_default').toLowerCase()});
    } else if (lead === 'E' || lead === 'G') {
      elements.push({kind: lead, name, nodes: [norm(toks[1]), norm(toks[2]), norm(toks[3]), norm(toks[4])], val: parseVal(toks[5], params)});
    }
  }
  if (!analyses.length) analyses.push({kind: 'op', args: []});
  return {title, elements, models, analyses, params};
}

function solveReal(A, b) {
  const n = b.length;
  const M = new Float64Array(n * n);
  M.set(A);
  const rhs = Float64Array.from(b);
  for (let k = 0; k < n; k++) {
    let piv = k, best = Math.abs(M[k * n + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(M[i * n + k]);
      if (v > best) { best = v; piv = i; }
    }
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

function solveComplex(Ar, Ai, br, bi) {
  const n = br.length;
  const Mr = Float64Array.from(Ar), Mi = Float64Array.from(Ai);
  const rr = Float64Array.from(br), ri = Float64Array.from(bi);
  for (let k = 0; k < n; k++) {
    let piv = k, best = Math.hypot(Mr[k * n + k], Mi[k * n + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.hypot(Mr[i * n + k], Mi[i * n + k]);
      if (v > best) { best = v; piv = i; }
    }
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

export function simulate(deckOrText, gmin = GMIN_DEFAULT) {
  const deck = typeof deckOrText === 'string' ? parseDeck(deckOrText) : deckOrText;
  const nodes = [];
  for (const el of deck.elements) for (const n of el.nodes) if (n !== '0' && !nodes.includes(n)) nodes.push(n);
  const nodeIdx = Object.fromEntries(nodes.map((n, i) => [n, i]));
  const nNodes = nodes.length;
  const branchElems = deck.elements.filter(e => e.kind === 'V' || e.kind === 'L' || e.kind === 'E');
  const branchIdx = Object.fromEntries(branchElems.map((e, k) => [e.name, nNodes + k]));
  const dim = nNodes + branchElems.length;

  const vNode = (x, n) => (n === '0' ? 0 : x[nodeIdx[n]]);
  const diodeParams = mname => {
    const mp = deck.models[mname]?.params || {};
    return [mp.is ?? 1e-14, (mp.n ?? 1) * VT_300K, mp.tt ?? 0, mp.cjo ?? mp.cj0 ?? 0, mp.vj ?? mp.pb ?? 0.7];
  };
  const mosParams = el => {
    const m = deck.models[el.model] || {type: 'nmos', params: {}};
    const pol = m.type === 'pmos' ? -1 : 1, mp = m.params;
    const vtRaw = mp.vto ?? mp.vt0 ?? 0.7 * pol;
    const vt = pol < 0 && vtRaw < 0 ? Math.abs(vtRaw) : pol * vtRaw;
    const w = el.extra?.w ?? mp.w ?? 10e-6, l = el.extra?.l ?? mp.l ?? 1e-6;
    return [pol, vt, (mp.kp ?? 1.2e-4) * (w / Math.max(1e-12, l)), mp.lambda ?? 0];
  };
  const bjtParams = mname => {
    const m = deck.models[mname] || {type: 'npn', params: {}};
    const pol = m.type === 'pnp' ? -1 : 1, mp = m.params;
    const va = mp.vaf ?? mp.va ?? 0;
    return [pol, mp.is ?? 1e-15, mp.bf ?? 100, mp.br ?? 1, va > 0 ? 1 / va : 0];
  };

  function evalFJ(x, t = null, dcOverrides = null, tranCtx = null) {
    const f = new Float64Array(dim), J = new Float64Array(dim * dim), state = {};
    for (let i = 0; i < nNodes; i++) { f[i] += gmin * x[i]; J[i * dim + i] += gmin; }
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
        const bi = branchIdx[el.name];
        const i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const ic1 = nodeIdx[el.nodes[2]] ?? -1, ic2 = nodeIdx[el.nodes[3]] ?? -1;
        const ib = x[bi];
        if (i1 >= 0) { f[i1] += ib; J[i1 * dim + bi] += 1; J[bi * dim + i1] += 1; }
        if (i2 >= 0) { f[i2] -= ib; J[i2 * dim + bi] -= 1; J[bi * dim + i2] -= 1; }
        if (ic1 >= 0) J[bi * dim + ic1] -= el.val;
        if (ic2 >= 0) J[bi * dim + ic2] += el.val;
        f[bi] += (vNode(x, el.nodes[0]) - vNode(x, el.nodes[1])) - el.val * (vNode(x, el.nodes[2]) - vNode(x, el.nodes[3]));
      } else if (k === 'G') {
        const gm = el.val, vctrl = vNode(x, el.nodes[2]) - vNode(x, el.nodes[3]);
        addI(el.nodes[0], el.nodes[1], gm * vctrl);
        const i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const ic1 = nodeIdx[el.nodes[2]] ?? -1, ic2 = nodeIdx[el.nodes[3]] ?? -1;
        if (i1 >= 0 && ic1 >= 0) J[i1 * dim + ic1] += gm;
        if (i1 >= 0 && ic2 >= 0) J[i1 * dim + ic2] -= gm;
        if (i2 >= 0 && ic1 >= 0) J[i2 * dim + ic1] -= gm;
        if (i2 >= 0 && ic2 >= 0) J[i2 * dim + ic2] += gm;
      } else if (k === 'C') {
        const dv = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]), qNow = el.val * dv;
        state[`q:${el.name}`] = qNow;
        if (tranCtx) {
          const ag0 = tranCtx.ag0, qPrev = tranCtx.prev[`q:${el.name}`], icPrev = tranCtx.prev[`i:${el.name}`];
          const icNow = tranCtx.method === 'trap' ? ag0 * (qNow - qPrev) - icPrev : ag0 * (qNow - qPrev);
          state[`i:${el.name}`] = icNow;
          addI(el.nodes[0], el.nodes[1], icNow);
          stampG(el.nodes[0], el.nodes[1], ag0 * el.val);
        } else state[`i:${el.name}`] = 0;
      } else if (k === 'L') {
        const bi = branchIdx[el.name], i1 = nodeIdx[el.nodes[0]] ?? -1, i2 = nodeIdx[el.nodes[1]] ?? -1;
        const il = x[bi], dv = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]), phiNow = el.val * il;
        state[`phi:${el.name}`] = phiNow; state[`v:${el.name}`] = dv;
        if (i1 >= 0) { f[i1] += il; J[i1 * dim + bi] += 1; J[bi * dim + i1] += 1; }
        if (i2 >= 0) { f[i2] -= il; J[i2 * dim + bi] -= 1; J[bi * dim + i2] -= 1; }
        if (tranCtx) {
          const ag0 = tranCtx.ag0, phiPrev = tranCtx.prev[`phi:${el.name}`], vlPrev = tranCtx.prev[`v:${el.name}`];
          const vlModel = tranCtx.method === 'trap' ? ag0 * (phiNow - phiPrev) - vlPrev : ag0 * (phiNow - phiPrev);
          f[bi] += dv - vlModel;
          J[bi * dim + bi] -= ag0 * el.val;
        } else f[bi] += dv;
      } else if (k === 'D') {
        const [Is, nVt, tt, cj0, phi0] = diodeParams(el.model);
        const vd = vNode(x, el.nodes[0]) - vNode(x, el.nodes[1]);
        addI(el.nodes[0], el.nodes[1], SEL.diode_i(vd, Is, nVt, gmin));
        stampG(el.nodes[0], el.nodes[1], SEL.diode_g(vd, Is, nVt, gmin));
        if (tt > 0 || cj0 > 0) {
          const qd = SEL.diode_q(vd, Is, nVt, tt, cj0, phi0), cd = SEL.diode_c(vd, Is, nVt, tt, cj0, phi0);
          state[`qd:${el.name}`] = qd;
          if (tranCtx) {
            const ag0 = tranCtx.ag0, qdPrev = tranCtx.prev[`qd:${el.name}`], iqPrev = tranCtx.prev[`iq:${el.name}`];
            const iqNow = ag0 * (qd - qdPrev) - (tranCtx.method === 'trap' ? iqPrev : 0);
            state[`iq:${el.name}`] = iqNow;
            addI(el.nodes[0], el.nodes[1], iqNow);
            stampG(el.nodes[0], el.nodes[1], ag0 * cd);
          } else state[`iq:${el.name}`] = 0;
        }
      } else if (k === 'M') {
        const [nd, ng, ns] = el.nodes, [pol, vt, kp, lam] = mosParams(el);
        const vgs = pol * (vNode(x, ng) - vNode(x, ns)), vds = pol * (vNode(x, nd) - vNode(x, ns));
        const ids = pol * SEL.mos_ids(vgs, vds, vt, kp, lam, gmin);
        const gm = SEL.mos_gm(vgs, vds, vt, kp, lam, gmin), gds = SEL.mos_gds(vgs, vds, vt, kp, lam, gmin);
        addI(nd, ns, ids);
        const idi = nodeIdx[nd] ?? -1, igi = nodeIdx[ng] ?? -1, isi = nodeIdx[ns] ?? -1;
        if (idi >= 0) {
          J[idi * dim + idi] += gds;
          if (igi >= 0) J[idi * dim + igi] += gm;
          if (isi >= 0) J[idi * dim + isi] -= gm + gds;
        }
        if (isi >= 0) {
          J[isi * dim + isi] += gm + gds;
          if (idi >= 0) J[isi * dim + idi] -= gds;
          if (igi >= 0) J[isi * dim + igi] -= gm;
        }
      } else if (k === 'Q') {
        const [nc, nb, ne] = el.nodes, [pol, Is, bf, br, invVa] = bjtParams(el.model);
        const vbe = pol * (vNode(x, nb) - vNode(x, ne)), vbc = pol * (vNode(x, nb) - vNode(x, nc));
        const ic = pol * SEL.bjt_ic(vbe, vbc, Is, bf, br, VT_300K, invVa, gmin);
        const ib = pol * SEL.bjt_ib(vbe, vbc, Is, bf, br, VT_300K, invVa, gmin);
        const icBe = SEL.bjt_ic_be(vbe, vbc, Is, bf, br, VT_300K, invVa, gmin);
        const icBc = SEL.bjt_ic_bc(vbe, vbc, Is, bf, br, VT_300K, invVa, gmin);
        const ibBe = SEL.bjt_ib_be(vbe, vbc, Is, bf, br, VT_300K, invVa, gmin);
        const ibBc = SEL.bjt_ib_bc(vbe, vbc, Is, bf, br, VT_300K, invVa, gmin);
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
        const [Is, nVt] = diodeParams(el.model);
        const vcrit = nVt * Math.log(nVt / (Math.SQRT2 * Math.max(1e-30, Is)));
        const vold = vNode(xOld, el.nodes[0]) - vNode(xOld, el.nodes[1]);
        const vnew = vNode(xTry, el.nodes[0]) - vNode(xTry, el.nodes[1]);
        const vlim = pnjlim(vnew, vold, nVt, vcrit);
        if (Math.abs(vnew - vold) > 1e-12) scale = Math.min(scale, Math.abs(vlim - vold) / Math.abs(vnew - vold));
      } else if (el.kind === 'Q') {
        const [nc, nb, ne] = el.nodes, [pol, Is] = bjtParams(el.model);
        const vcrit = VT_300K * Math.log(VT_300K / (Math.SQRT2 * Math.max(1e-30, Is)));
        for (const [na, ncat] of [[nb, ne], [nb, nc]]) {
          const vold = pol * (vNode(xOld, na) - vNode(xOld, ncat));
          const vnew = pol * (vNode(xTry, na) - vNode(xTry, ncat));
          const vlim = pnjlim(vnew, vold, VT_300K, vcrit);
          if (Math.abs(vnew - vold) > 1e-12) scale = Math.min(scale, Math.abs(vlim - vold) / Math.abs(vnew - vold));
        }
      }
    }
    const s = Math.max(0.02, scale), out = new Float64Array(dim);
    for (let i = 0; i < dim; i++) out[i] = xOld[i] + s * dx[i];
    return out;
  }

  function solveNR(xInit = null, t = null, dcOverrides = null, tranCtx = null, maxIter = 120) {
    let x = xInit ? Float64Array.from(xInit) : new Float64Array(dim);
    let state = {}, kclErr = 0;
    const negF = new Float64Array(dim);
    for (let it = 1; it <= maxIter; it++) {
      const r = evalFJ(x, t, dcOverrides, tranCtx);
      state = r.state;
      kclErr = 0;
      for (let i = 0; i < dim; i++) { kclErr = Math.max(kclErr, Math.abs(r.f[i])); negF[i] = -r.f[i]; }
      if (kclErr < 1e-11 && it > 1) return {x, state, kclErr, it};
      const dx = solveReal(r.J, negF);
      let maxDx = 0;
      for (let i = 0; i < dim; i++) maxDx = Math.max(maxDx, Math.abs(dx[i]));
      if (maxDx < 1e-12 && kclErr < 1e-9) return {x, state, kclErr, it};
      x = limitStep(x, dx);
    }
    const r = evalFJ(x, t, dcOverrides, tranCtx);
    kclErr = 0;
    for (let i = 0; i < dim; i++) kclErr = Math.max(kclErr, Math.abs(r.f[i]));
    if (!(kclErr < 1e-6)) throw new Error(`KCL Drift: max residual = ${kclErr.toExponential(2)} A`);
    return {x, state: r.state, kclErr, it: maxIter};
  }

  const packPoint = x => {
    const out = {};
    for (const n of nodes) out[`v(${n})`] = x[nodeIdx[n]];
    for (const el of branchElems) out[`i(${el.name})`] = x[branchIdx[el.name]];
    return out;
  };

  const results = {};
  for (const {kind, args} of deck.analyses) {
    if (kind === 'op') {
      const r = solveNR();
      results.op = {kind: 'op', values: packPoint(r.x), worstKcl: r.kclErr, iterations: r.it};
    } else if (kind === 'dc') {
      const [src, start, stop, step] = args;
      const nSteps = Math.floor(Math.abs(stop - start) / Math.abs(step) + 1e-9) + 1;
      const sStep = stop >= start ? Math.abs(step) : -Math.abs(step);
      const sweep = new Float64Array(nSteps);
      const traces = {};
      for (const n of nodes) traces[`v(${n})`] = new Float64Array(nSteps);
      for (const el of branchElems) traces[`i(${el.name})`] = new Float64Array(nSteps);
      let xPrev = null, worst = 0;
      for (let i = 0; i < nSteps; i++) {
        const v = start + i * sStep; sweep[i] = v;
        const r = solveNR(xPrev, null, {[src]: v});
        xPrev = r.x; worst = Math.max(worst, r.kclErr);
        for (const n of nodes) traces[`v(${n})`][i] = xPrev[nodeIdx[n]];
        for (const el of branchElems) traces[`i(${el.name})`][i] = xPrev[branchIdx[el.name]];
      }
      results.dc = {kind: 'dc', src, sweep, traces, worstKcl: worst, op: packPoint(xPrev)};
    } else if (kind === 'ac') {
      const [sk, pts, fstart, fstop] = args;
      const opR = solveNR();
      const {J: Jdc} = evalFJ(opR.x);
      const nTot = sk.startsWith('dec') ? Math.max(2, Math.round(pts * Math.log10(fstop / fstart)) + 1) : Math.max(2, pts);
      const freq = new Float64Array(nTot);
      for (let i = 0; i < nTot; i++) {
        freq[i] = sk.startsWith('dec')
          ? Math.pow(10, Math.log10(fstart) + (i / (nTot - 1)) * Math.log10(fstop / fstart))
          : fstart + (i / (nTot - 1)) * (fstop - fstart);
      }
      const Cac = new Float64Array(dim * dim), br = new Float64Array(dim), bi = new Float64Array(dim);
      const stampC = (n1, n2, c) => {
        const i1 = nodeIdx[n1] ?? -1, i2 = nodeIdx[n2] ?? -1;
        if (i1 >= 0) Cac[i1 * dim + i1] += c;
        if (i2 >= 0) Cac[i2 * dim + i2] += c;
        if (i1 >= 0 && i2 >= 0) { Cac[i1 * dim + i2] -= c; Cac[i2 * dim + i1] -= c; }
      };
      for (const el of deck.elements) {
        if (el.kind === 'C') stampC(el.nodes[0], el.nodes[1], el.val);
        else if (el.kind === 'L') { const idx = branchIdx[el.name]; Cac[idx * dim + idx] -= el.val; }
        else if (el.kind === 'D') {
          const [Is, nVt, tt, cj0, phi0] = diodeParams(el.model);
          if (tt > 0 || cj0 > 0) {
            const vd = vNode(opR.x, el.nodes[0]) - vNode(opR.x, el.nodes[1]);
            stampC(el.nodes[0], el.nodes[1], SEL.diode_c(vd, Is, nVt, tt, cj0, phi0));
          }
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
      const magDb = {}, phaseDeg = {}, re = {}, im = {};
      for (const n of nodes) {
        magDb[`v(${n})`] = new Float64Array(nTot);
        phaseDeg[`v(${n})`] = new Float64Array(nTot);
        re[`v(${n})`] = new Float64Array(nTot);
        im[`v(${n})`] = new Float64Array(nTot);
      }
      const Ai = new Float64Array(dim * dim);
      for (let k = 0; k < nTot; k++) {
        const w = 2 * Math.PI * freq[k];
        for (let m = 0; m < dim * dim; m++) Ai[m] = w * Cac[m];
        const [xr, xi] = solveComplex(Jdc, Ai, br, bi);
        for (const n of nodes) {
          const idx = nodeIdx[n], vr = xr[idx], vi = xi[idx];
          re[`v(${n})`][k] = vr; im[`v(${n})`][k] = vi;
          magDb[`v(${n})`][k] = 20 * Math.log10(Math.max(1e-30, Math.hypot(vr, vi)));
          phaseDeg[`v(${n})`][k] = (Math.atan2(vi, vr) * 180) / Math.PI;
        }
      }
      results.ac = {kind: 'ac', freq, magDb, phaseDeg, re, im, op: packPoint(opR.x), worstKcl: opR.kclErr};
    } else if (kind === 'tran') {
      const [tstep, tstop] = args;
      const nSteps = Math.max(1, Math.ceil(tstop / tstep)), dt = tstop / nSteps;
      let {x, state, kclErr: worst} = solveNR(null, 0);
      const time = new Float64Array(nSteps + 1);
      const traces = {};
      for (const n of nodes) { traces[`v(${n})`] = new Float64Array(nSteps + 1); traces[`v(${n})`][0] = x[nodeIdx[n]]; }
      for (const el of branchElems) { traces[`i(${el.name})`] = new Float64Array(nSteps + 1); traces[`i(${el.name})`][0] = x[branchIdx[el.name]]; }
      const op0 = packPoint(x);
      for (let s = 1; s <= nSteps; s++) {
        const tNow = s * dt, method = s === 1 ? 'be' : 'trap', ag0 = method === 'be' ? 1 / dt : 2 / dt;
        const r = solveNR(x, tNow, null, {method, ag0, prev: state});
        x = r.x; state = r.state; worst = Math.max(worst, r.kclErr);
        time[s] = tNow;
        for (const n of nodes) traces[`v(${n})`][s] = x[nodeIdx[n]];
        for (const el of branchElems) traces[`i(${el.name})`][s] = x[branchIdx[el.name]];
      }
      results.tran = {kind: 'tran', time, traces, worstKcl: worst, op: op0};
    }
  }
  results.primary = results[deck.analyses[deck.analyses.length - 1].kind];
  return results;
}
