// The WGSL that solves one deck for many trials at once: Newton for .op and .tran, complex LU for .ac.
// One shader invocation is one trial. The device equations are viewer/devices.wgsl.mjs, from SEL.
//
// 32-bit floats would lose the small currents that set a high-impedance node, so the unknown is each
// trial's difference d from the nominal solution x0, which the double-precision engine has found:
//   sum over parts of [ i(x0 + d, its own value) - i(x0, nominal value) ] = 0
// This is exactly zero at d = 0 for a nominal trial, and its rounding error shrinks with the spread.
import DEVICES from './devices.wgsl.mjs';

export const PARAMS = {D: 13, M: 36, J: 9, Q: 44};       // parameters per device; see deviceParams in mc.mjs
export const KINDS = 'DMJQ';
// A nominal step is a, b, c and the output it belongs to (-1 for none), then x0, then x0's change over the step:
//   dq/dt = a (q - q1) + b (q1 - q2) + c dq1/dt
// The kernel never forms q, q1 and q2: at a step of nanoseconds the difference of two 32-bit fluxes is mostly
// rounding. It solves for the change over the step, and keeps the last one.
export const STEP = 4;
export const PRIVATE_FLOATS = 1900;                       // WGSL guarantees 8 kB of private memory

// Offsets of consecutive arrays, from {name: length}.
export function layout(sizes, start = 0) {
  const at = {};
  for (const [k, n] of Object.entries(sizes)) { at[k] = start; start += n; }
  return {at, size: start};
}

// s: {trials, dim, nNodes, nnz, nVar, nSrc, nDev, nIc, nOut, nL, nU, T, K, V: offsets, complex}
export function kernel(s) {
  const pair = s.complex ? 2 : 1;
  const scratch = layout({G: s.nnz, C: s.nnz, L: s.nL * pair, U: s.nU * pair, D: s.dim * pair, r: s.dim * pair, f: s.dim, q: s.dim, dd: s.dim, d1: s.dim, del: s.dim, e0: 8 * s.nDev});
  const state = layout({flag: 1, d: s.dim, dq: s.dim, rate: s.dim});
  const inPrivate = scratch.size <= PRIVATE_FLOATS, floats = state.size + (inPrivate ? 0 : scratch.size);
  // Names used below, as text: G(k) is this trial's k-th conductance, and so on.
  const W = Object.fromEntries(Object.entries(scratch.at).map(([k, a]) => [k, inPrivate ? i => `W[${a} + ${i}]` : i => `S[(${state.size + a} + ${i}) * M + m]`]));
  const Z = Object.fromEntries(Object.entries(state.at).map(([k, a]) => [k, i => `S[(${a} + ${i}) * M + m]`]));
  const T = (k, i) => `T[${s.T[k]} + ${i}]`, K = (k, i) => `K[${s.K[k]} + ${i}]`, V = (k, i) => `V[(${s.V[k]} + ${i}) * M + m]`;
  const im = (k, n, i) => W[k](`${n} + ${i}`);            // imaginary halves follow the real ones

  const head = `
struct Run { first: i32, count: i32, ic: i32, out: i32 }
@group(0) @binding(0) var<uniform> run: Run;
@group(0) @binding(1) var<storage, read> T: array<i32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read> N: array<f32>;
@group(0) @binding(5) var<storage, read_write> S: array<f32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;
const M: i32 = ${s.trials};
const DIM: i32 = ${s.dim};
var<private> m: i32;
${inPrivate ? `var<private> W: array<f32, ${scratch.size}>;` : ''}
${DEVICES}
// Parameter k of a device: this trial's own value if the device varies, else the nominal one.
fn par(base: i32, own: i32, k: i32) -> f32 { if (own >= 0) { return V[(own + k) * M + m]; } return K[base + k]; }

// Currents into the terminals, their charges, and both derivatives by the terminal voltages.
struct Dev { i: array<f32, 4>, q: array<f32, 4>, g: array<f32, 16>, c: array<f32, 16> }
// Current (or charge) x from terminal a to b, with slope y by v(c) - v(e).
fn flow(p: ptr<function, Dev>, a: i32, b: i32, x: f32) { (*p).i[a] += x; (*p).i[b] -= x; }
fn slope(p: ptr<function, Dev>, a: i32, b: i32, c: i32, e: i32, y: f32) {
  (*p).g[4 * a + c] += y; (*p).g[4 * a + e] -= y; (*p).g[4 * b + c] -= y; (*p).g[4 * b + e] += y;
}
fn store(p: ptr<function, Dev>, a: i32, b: i32, x: f32) { (*p).q[a] += x; (*p).q[b] -= x; }
fn swing(p: ptr<function, Dev>, a: i32, b: i32, c: i32, e: i32, y: f32) {
  (*p).c[4 * a + c] += y; (*p).c[4 * a + e] -= y; (*p).c[4 * b + c] -= y; (*p).c[4 * b + e] += y;
}
const GMIN: f32 = ${s.gmin};
`;
  const models = {
    D: `
fn eval_D(v: vec4f, b: i32, o: i32) -> Dev {
  var y: Dev; let u = v.x - v.y;
  let r = diode_all(u, ${Array.from({length: 5}, (_, k) => `par(b, o, ${k})`).join(', ')}, GMIN, ${Array.from({length: 7}, (_, k) => `par(b, o, ${5 + k})`).join(', ')});
  flow(&y, 0, 1, r[0]); slope(&y, 0, 1, 0, 1, r[1]);
  if (par(b, o, 12) > 0.5) { store(&y, 0, 1, r[2]); swing(&y, 0, 1, 0, 1, r[3]); }
  return y;
}
fn limit_D(v0: vec4f, v1: vec4f, b: i32, o: i32) -> f32 {
  let a = v0.x - v0.y; let z = v1.x - v1.y; let nVt = par(b, o, 1);
  if (par(b, o, 4) > 0.5 && -z - par(b, o, 2) > 0.0) { return keep(-a - par(b, o, 2), -z - par(b, o, 2), nVt, par(b, o, 3)); }
  return keep(a, z, nVt, par(b, o, 0));
}`,
    // Terminals: gate, drain, source, bulk.
    M: `
fn eval_M(v: vec4f, b: i32, o: i32) -> Dev {
  var y: Dev; let pol = par(b, o, 0);
  let vg = pol * v.x; let vd = pol * v.y; let vs = pol * v.z; let vb = pol * v.w;
  let p0 = par(b, o, 8); let p1 = par(b, o, 9); let p2 = par(b, o, 10); let p3 = par(b, o, 11); let p4 = par(b, o, 12);
  if (par(b, o, 1) > 0.5) {
    let r = ekv_channel(vg, vd, vs, vb, p0, p1, p2, p3, p4, par(b, o, 13), par(b, o, 14), par(b, o, 15));
    flow(&y, 1, 2, pol * r[0]);
    for (var j = 0; j < 4; j++) { y.g[4 + j] += r[1 + j]; y.g[8 + j] -= r[1 + j]; }
  } else {
    let gs = v.x - v.z; let ds = v.y - v.z; let bs = v.w - v.z;
    let gm = mos_gm(pol * gs, pol * ds, pol * bs, p0, p1, p2, p3, p4);
    let gds = mos_gds(pol * gs, pol * ds, pol * bs, p0, p1, p2, p3, p4);
    let gmb = mos_gmb(pol * gs, pol * ds, pol * bs, p0, p1, p2, p3, p4);
    flow(&y, 1, 2, pol * mos_ids(pol * gs, pol * ds, pol * bs, p0, p1, p2, p3, p4));
    slope(&y, 1, 2, 0, 2, gm); slope(&y, 1, 2, 1, 2, gds); slope(&y, 1, 2, 3, 2, gmb);
  }
  for (var j = 0; j < 2; j++) {                           // the bulk-drain and bulk-source junctions
    let p = 22 + 7 * j; let n = 1 + j; let u = pol * (v.w - v[n]); let Is = par(b, o, p); let ut = par(b, o, p + 1);
    flow(&y, 3, n, pol * diode_i_z(u, Is, ut, 100.0, 0.0, 0.0, GMIN)); slope(&y, 3, n, 3, n, diode_g_z(u, Is, ut, 100.0, 0.0, 0.0, GMIN));
    let c0 = par(b, o, p + 2); let pb = par(b, o, p + 3); let c1 = par(b, o, p + 5);
    if (c0 > 0.0) { let mj = par(b, o, p + 4); store(&y, 3, n, pol * diode_q(u, 0.0, 1.0, 0.0, c0, pb, mj)); swing(&y, 3, n, 3, n, diode_c(u, 0.0, 1.0, 0.0, c0, pb, mj)); }
    if (c1 > 0.0) { let mj = par(b, o, p + 6); store(&y, 3, n, pol * diode_q(u, 0.0, 1.0, 0.0, c1, pb, mj)); swing(&y, 3, n, 3, n, diode_c(u, 0.0, 1.0, 0.0, c1, pb, mj)); }
  }
  if (par(b, o, 1) > 0.5 && par(b, o, 7) > 0.5) {
    let r = ekv_charge(vg, vd, vs, vb, par(b, o, 16), par(b, o, 17), par(b, o, 18), par(b, o, 19), par(b, o, 20), par(b, o, 21));
    for (var i = 0; i < 4; i++) { y.q[i] += pol * r[i]; for (var j = 0; j < 4; j++) { y.c[4 * i + j] += r[4 + 4 * i + j]; } }
  }
  let cgs = par(b, o, 2); let cgd = par(b, o, 3); let cgb = par(b, o, 4);
  store(&y, 0, 2, cgs * (v.x - v.z)); swing(&y, 0, 2, 0, 2, cgs);
  store(&y, 0, 1, cgd * (v.x - v.y)); swing(&y, 0, 1, 0, 1, cgd);
  store(&y, 0, 3, cgb * (v.x - v.w)); swing(&y, 0, 3, 0, 3, cgb);
  return y;
}
fn limit_M(v0: vec4f, v1: vec4f, b: i32, o: i32) -> f32 {
  let pol = par(b, o, 0); var s = 1.0;
  for (var j = 0; j < 2; j++) {
    let Is = par(b, o, 22 + 7 * j); let n = 1 + j;
    if (Is > 0.0) { s = min(s, keep(pol * (v0.w - v0[n]), pol * (v1.w - v1[n]), par(b, o, 23 + 7 * j), Is)); }
  }
  return s;
}`,
    // Terminals: drain, gate, source.
    J: `
fn eval_J(v: vec4f, b: i32, o: i32) -> Dev {
  var y: Dev; let pol = par(b, o, 0); let vto = par(b, o, 1); let beta = par(b, o, 2); let lam = par(b, o, 3); let Is = par(b, o, 4); let UT = par(b, o, 8);
  let gs = pol * (v.y - v.z); let ds = pol * (v.x - v.z); let gd = pol * (v.y - v.x);
  flow(&y, 0, 2, pol * jfet_ids(gs, ds, vto, beta, lam, 0.0));
  slope(&y, 0, 2, 1, 2, jfet_gm(gs, ds, vto, beta, lam, 0.0)); slope(&y, 0, 2, 0, 2, jfet_gds(gs, ds, vto, beta, lam, 0.0));
  flow(&y, 1, 2, pol * diode_i_z(gs, Is, UT, 100.0, 0.0, 0.0, GMIN)); slope(&y, 1, 2, 1, 2, diode_g_z(gs, Is, UT, 100.0, 0.0, 0.0, GMIN));
  flow(&y, 1, 0, pol * diode_i_z(gd, Is, UT, 100.0, 0.0, 0.0, GMIN)); slope(&y, 1, 0, 1, 0, diode_g_z(gd, Is, UT, 100.0, 0.0, 0.0, GMIN));
  let cgs = par(b, o, 5); let cgd = par(b, o, 6); let pb = par(b, o, 7);
  if (cgs > 0.0) { store(&y, 1, 2, pol * diode_q(gs, Is, UT, 0.0, cgs, pb, 0.5)); swing(&y, 1, 2, 1, 2, diode_c(gs, Is, UT, 0.0, cgs, pb, 0.5)); }
  if (cgd > 0.0) { store(&y, 1, 0, pol * diode_q(gd, Is, UT, 0.0, cgd, pb, 0.5)); swing(&y, 1, 0, 1, 0, diode_c(gd, Is, UT, 0.0, cgd, pb, 0.5)); }
  return y;
}
fn limit_J(v0: vec4f, v1: vec4f, b: i32, o: i32) -> f32 {
  let pol = par(b, o, 0); let Is = par(b, o, 4); let UT = par(b, o, 8);
  return min(keep(pol * (v0.y - v0.z), pol * (v1.y - v1.z), UT, Is), keep(pol * (v0.y - v0.x), pol * (v1.y - v1.x), UT, Is));
}`,
    // Terminals: collector, base, emitter, substrate.
    Q: `
fn eval_Q(v: vec4f, b: i32, o: i32) -> Dev {
  var y: Dev; let pol = par(b, o, 0); let be = pol * (v.y - v.z); let bc = pol * (v.y - v.x);
  let r = bjt_currents(be, bc, ${Array.from({length: 13}, (_, k) => `par(b, o, ${3 + k})`).join(', ')}, GMIN);
  flow(&y, 0, 2, pol * r[0]); slope(&y, 0, 2, 1, 2, r[2]); slope(&y, 0, 2, 1, 0, r[3]);
  flow(&y, 1, 2, pol * r[1]); slope(&y, 1, 2, 1, 2, r[4]); slope(&y, 1, 2, 1, 0, r[5]);
  if (par(b, o, 1) > 0.5) {
    let q = bjt_base_charge(be, bc, ${Array.from({length: 14}, (_, k) => `par(b, o, ${16 + k})`).join(', ')});
    store(&y, 1, 2, pol * q[0]); swing(&y, 1, 2, 1, 2, q[1]); swing(&y, 1, 2, 1, 0, q[2]);
  }
  if (par(b, o, 2) > 0.5) {
    let Is = par(b, o, 30); let nr = par(b, o, 31); let tr = par(b, o, 32); let cj = par(b, o, 33); let vj = par(b, o, 34); let mj = par(b, o, 35);
    store(&y, 1, 0, pol * diode_q(bc, Is, nr, tr, cj, vj, mj)); swing(&y, 1, 0, 1, 0, diode_c(bc, Is, nr, tr, cj, vj, mj));
  }
  // The substrate junction, at the collector or (in a lateral device) the base.
  let lateral = par(b, o, 36) > 0.5; let n = select(0, 1, lateral); let sp = select(pol, -pol, lateral); let w = v.w - v[n];
  flow(&y, 3, n, GMIN * w); slope(&y, 3, n, 3, n, GMIN);
  if (par(b, o, 37) > 0.5) {
    let Is = par(b, o, 38); let nr = par(b, o, 39); let cj = par(b, o, 41); let vj = par(b, o, 42); let mj = par(b, o, 43);
    if (mj == 0.0) { store(&y, 3, n, cj * w); swing(&y, 3, n, 3, n, cj); }
    else { store(&y, 3, n, sp * diode_q(sp * w, Is, nr, 0.0, cj, vj, mj)); swing(&y, 3, n, 3, n, diode_c(sp * w, Is, nr, 0.0, cj, vj, mj)); }
  }
  return y;
}
fn limit_Q(v0: vec4f, v1: vec4f, b: i32, o: i32) -> f32 {
  let pol = par(b, o, 0); let Is = par(b, o, 3);
  return min(keep(pol * (v0.y - v0.z), pol * (v1.y - v1.z), par(b, o, 4), Is), keep(pol * (v0.y - v0.x), pol * (v1.y - v1.x), par(b, o, 5), Is));
}`,
  };
  const used = [...KINDS].filter(k => s.kinds.includes(k));
  const choose = (fn, args, none) => `${used.map(k => `if (kind == ${KINDS.indexOf(k)}) { return ${fn}_${k}(${args}); }`).join('\n  ')}\n  ${none}`;

  const assembly = `
// The share of a Newton step that a junction going from a to z may take (SPICE's pnjlim).
fn keep(a: f32, z: f32, vt: f32, Is: f32) -> f32 {
  let crit = vt * log(vt / (1.41421356 * max(1e-30, Is)));
  if (z <= crit || abs(z - a) <= 2.0 * vt) { return 1.0; }
  var to = crit;
  if (a > 0.0) { let arg = 1.0 + (z - a) / vt; to = select(crit, a + vt * log(max(arg, 1e-6)), arg > 0.0); }
  else { to = vt * log(max(z / vt, 1e-6)); }
  return min(1.0, abs(to - a) / abs(z - a));
}
${used.map(k => models[k]).join('\n')}
fn device(kind: i32, v: vec4f, b: i32, o: i32) -> Dev {
  ${choose('eval', 'v, b, o', 'var y: Dev; return y;')}
}
fn limiter(kind: i32, v0: vec4f, v1: vec4f, b: i32, o: i32) -> f32 {
  ${choose('limit', 'v0, v1, b, o', 'return 1.0;')}
}
// Each device: kind, nominal parameters, own parameters or -1, four nodes (-1 for ground), 16 matrix places.
fn node(e: i32, k: i32) -> i32 { return ${T('dev', '23 * e + 3 + k')}; }
fn nominal(e: i32, x0: i32) -> vec4f {
  var v = vec4f(0.0);
  for (var k = 0; k < 4; k++) { let n = node(e, k); if (n >= 0) { v[k] = N[x0 + n]; } }
  return v;
}
fn moved(e: i32) -> vec4f {
  var v = vec4f(0.0);
  for (var k = 0; k < 4; k++) { let n = node(e, k); if (n >= 0) { v[k] = ${Z.d('n')}; } }
  return v;
}

fn past(e: i32, x0: i32) -> vec4f {                       // the nominal voltages one step back
  var v = vec4f(0.0);
  for (var k = 0; k < 4; k++) { let n = node(e, k); if (n >= 0) { v[k] = N[x0 + n] - N[x0 + DIM + n]; } }
  return v;
}

// What does not change between Newton iterations: the devices' nominal currents, and the charge that this
// trial had one step back plus what the nominal circuit has gained since.
fn reference(x0: i32) {
  for (var e = 0; e < ${s.nDev}; e++) {
    let kind = ${T('dev', '23 * e')}; let base = ${T('dev', '23 * e + 1')};
    let y = device(kind, nominal(e, x0), base, -1);
    let y1 = device(kind, past(e, x0), base, -1); let z1 = device(kind, past(e, x0) + moved(e), base, ${T('dev', '23 * e + 2')});
    for (var k = 0; k < 4; k++) { ${W.e0('8 * e + k')} = y.i[k]; ${W.e0('8 * e + 4 + k')} = z1.q[k] + (y.q[k] - y1.q[k]); }
  }
}

// f: this trial's node currents less the nominal ones. q: the same for the charge gained over the step.
// G and C: their derivatives.
fn assemble(x0: i32, ic: bool) {
  for (var i = 0; i < DIM; i++) { ${W.f('i')} = 0.0; ${W.q('i')} = 0.0; }
  for (var k = 0; k < ${s.nnz}; k++) {
    let g = ${K('G', 'k')}; let c = ${K('C', 'k')}; let r = ${T('row', 'k')}; let j = ${T('col', 'k')};
    ${W.G('k')} = g; ${W.C('k')} = c; ${W.f('r')} += g * ${Z.d('j')}; ${W.q('r')} += c * ${W.del('j')};
  }
  for (var j = 0; j < ${s.nVar}; j++) {
    let k = ${T('var', 'j')}; let r = ${T('row', 'k')}; let c = ${T('col', 'k')};
    let dg = ${V('dG', 'j')}; let dc = ${V('dC', 'j')};
    ${W.G('k')} += dg; ${W.C('k')} += dc; ${W.f('r')} += dg * (N[x0 + c] + ${Z.d('c')}); ${W.q('r')} += dc * (N[x0 + DIM + c] + ${W.del('c')});
  }
  for (var j = 0; j < ${s.nSrc}; j++) { let r = ${T('src', 'j')}; ${W.f('r')} += ${V('dS', 'j')}; }
  if (ic) { for (var j = 0; j < ${s.nIc}; j++) {
    let i = ${T('ic', '2 * j')}; let k = ${T('ic', '2 * j + 1')}; ${W.f('i')} += 1e6 * ${Z.d('i')}; ${W.G('k')} += 1e6;
  } }
  for (var e = 0; e < ${s.nDev}; e++) {
    let y = device(${T('dev', '23 * e')}, nominal(e, x0) + moved(e), ${T('dev', '23 * e + 1')}, ${T('dev', '23 * e + 2')});
    for (var a = 0; a < 4; a++) {
      let r = node(e, a);
      if (r < 0) { continue; }
      ${W.f('r')} += y.i[a] - ${W.e0('8 * e + a')}; ${W.q('r')} += y.q[a] - ${W.e0('8 * e + 4 + a')};
      for (var b = 0; b < 4; b++) {
        let k = ${T('dev', '23 * e + 7 + 4 * a + b')};
        if (k >= 0) { ${W.G('k')} += y.g[4 * a + b]; ${W.C('k')} += y.c[4 * a + b]; }
      }
    }
  }
}
`;

  const newton = `
// Left-looking LU of G + a C on the recorded pattern, then the solution for -f into dd. See sparse.mjs.
fn solve(a: f32) {
  for (var j = 0; j < DIM; j++) { ${W.r('j')} = 0.0; }
  for (var j = 0; j < DIM; j++) {
    for (var p = ${T('Ap', 'j')}; p < ${T('Ap', 'j + 1')}; p++) { let k = ${T('As', 'p')}; let i = ${T('Ar', 'p')}; ${W.r('i')} = ${W.G('k')} + a * ${W.C('k')}; }
    for (var p = ${T('Up', 'j')}; p < ${T('Up', 'j + 1')}; p++) {
      let k = ${T('Ui', 'p')}; let x = ${W.r('k')};
      ${W.r('k')} = 0.0; ${W.U('p')} = x;
      if (x != 0.0) { for (var q = ${T('Lp', 'k')}; q < ${T('Lp', 'k + 1')}; q++) { let i = ${T('Li', 'q')}; ${W.r('i')} -= ${W.L('q')} * x; } }
    }
    var d = ${W.r('j')}; ${W.r('j')} = 0.0;
    if (abs(d) < 1e-30) { d = 1e-30; }
    ${W.D('j')} = d;
    for (var p = ${T('Lp', 'j')}; p < ${T('Lp', 'j + 1')}; p++) { let i = ${T('Li', 'p')}; ${W.L('p')} = ${W.r('i')} / d; ${W.r('i')} = 0.0; }
  }
  for (var k = 0; k < DIM; k++) { let i = ${T('prow', 'k')}; ${W.r('k')} = -${W.f('i')}; }
  for (var k = 0; k < DIM; k++) { let x = ${W.r('k')}; for (var p = ${T('Lp', 'k')}; p < ${T('Lp', 'k + 1')}; p++) { let i = ${T('Li', 'p')}; ${W.r('i')} -= ${W.L('p')} * x; } }
  for (var k = DIM - 1; k >= 0; k--) {
    let x = ${W.r('k')} / ${W.D('k')}; let to = ${T('pcol', 'k')};
    ${W.dd('to')} = x;
    for (var p = ${T('Up', 'k')}; p < ${T('Up', 'k + 1')}; p++) { let i = ${T('Ui', 'p')}; ${W.r('i')} -= ${W.U('p')} * x; }
  }
}

// The Newton step at which unknown i counts as found; the error left is about its square. The floor
// follows how far the unknown swings, since 32 bits cannot place a 40 V node to a microvolt.
fn enough(x0: i32, i: i32) -> f32 {
  return select(1e-4, 1e-5, i < ${s.nNodes}) * abs(N[x0 + i] + ${Z.d('i')}) + ${K('floor', 'i')};
}

// One nominal step: solve for d, then move the charge history on. False if Newton does not settle.
fn advance(s: i32) -> bool {
  let at = s * ${STEP + 2 * s.dim}; let x0 = at + ${STEP}; let a = N[at]; let timed = a > 0.0;
  reference(x0);
  for (var i = 0; i < DIM; i++) { ${W.d1('i')} = ${Z.d('i')}; ${W.del('i')} = 0.0; }
  var last = 1e30;
  for (var it = 0; it < ${s.maxIter}; it++) {
    assemble(x0, run.ic != 0 && !timed);
    if (timed) { for (var i = 0; i < DIM; i++) {
      ${W.f('i')} += a * ${W.q('i')} + N[at + 1] * ${Z.dq('i')} + N[at + 2] * ${Z.rate('i')};
    } }
    solve(a);
    var share = 1.0;
    for (var e = 0; e < ${s.nDev}; e++) {
      let v = nominal(e, x0) + moved(e); var w = v;
      for (var k = 0; k < 4; k++) { let n = node(e, k); if (n >= 0) { w[k] += ${W.dd('n')}; } }
      share = min(share, limiter(${T('dev', '23 * e')}, v, w, ${T('dev', '23 * e + 1')}, ${T('dev', '23 * e + 2')}));
    }
    share = max(share, 1e-4);
    var settled = share == 1.0;
    // A step this small explains only so much of f. More than that means elimination lost the rest.
    for (var i = 0; i < DIM; i++) { ${W.r('i')} = 0.0; }
    for (var k = 0; k < ${s.nnz}; k++) {
      let r = ${T('row', 'k')}; let c = ${T('col', 'k')};
      ${W.r('r')} += (abs(${W.G('k')}) + a * abs(${W.C('k')})) * enough(x0, c);
    }
    for (var i = 0; i < DIM; i++) { if (!(abs(${W.f('i')}) <= 2.0 * ${W.r('i')})) { settled = false; } }
    // Rounding in a junction's exponential, times a large resistance, can be more than enough() allows.
    // Then the steps stay near the limit and stop shrinking, and there is nothing left to gain.
    var worst = 0.0;
    for (var i = 0; i < DIM; i++) { worst = max(worst, abs(${W.dd('i')}) / enough(x0, i)); }
    if (!(worst <= 1.0 || (worst <= 10.0 && worst >= 0.5 * last))) { settled = false; }
    last = select(1e30, worst, share == 1.0);
    for (var i = 0; i < DIM; i++) {
      let dd = ${W.dd('i')};
      if (!(abs(dd) < 1e9)) { return false; }
      ${W.del('i')} += share * dd; ${Z.d('i')} = ${W.d1('i')} + ${W.del('i')};
    }
    if (!settled) { continue; }
    for (var k = 0; k < ${s.nnz}; k++) { let r = ${T('row', 'k')}; ${W.q('r')} += ${W.C('k')} * ${W.dd(T('col', 'k'))}; }
    for (var i = 0; i < DIM; i++) {
      let q = ${W.q('i')};
      if (timed) { ${Z.rate('i')} = a * q + N[at + 1] * ${Z.dq('i')} + N[at + 2] * ${Z.rate('i')}; } else { ${Z.rate('i')} = 0.0; }
      ${Z.dq('i')} = q;
    }
    return true;
  }
  return false;
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  m = i32(id.x);
  if (m >= M) { return; }
  if (run.first == 0) { for (var i = 0; i < ${state.size}; i++) { S[i * M + m] = 0.0; } }
  for (var s = run.first; s < run.first + run.count; s++) {
    if (${Z.flag(0)} != 0.0) { break; }
    if (!advance(s)) { ${Z.flag(0)} = 1.0; break; }
    let keepAt = i32(N[s * ${STEP + 2 * s.dim} + 3]);
    if (keepAt >= 0) { for (var j = 0; j < ${s.nOut}; j++) { let n = ${T('out', 'j')}; O[(1 + keepAt * ${s.nOut} + j) * M + m] = ${Z.d('n')}; } }
  }
  O[m] = ${Z.flag(0)};
}`;

  const n = s.dim, nL = s.nL, nU = s.nU;
  const response = `
@group(0) @binding(7) var<storage, read> F: array<f32>;   // ln-spaced or per-trial angular frequencies
fn respond(w: f32) {
  for (var j = 0; j < DIM; j++) { ${W.r('j')} = 0.0; ${im('r', n, 'j')} = 0.0; }
  for (var j = 0; j < DIM; j++) {
    for (var p = ${T('Ap', 'j')}; p < ${T('Ap', 'j + 1')}; p++) { let k = ${T('As', 'p')}; let i = ${T('Ar', 'p')}; ${W.r('i')} = ${W.G('k')}; ${im('r', n, 'i')} = w * ${W.C('k')}; }
    for (var p = ${T('Up', 'j')}; p < ${T('Up', 'j + 1')}; p++) {
      let k = ${T('Ui', 'p')}; let x = ${W.r('k')}; let y = ${im('r', n, 'k')};
      ${W.r('k')} = 0.0; ${im('r', n, 'k')} = 0.0; ${W.U('p')} = x; ${im('U', nU, 'p')} = y;
      for (var q = ${T('Lp', 'k')}; q < ${T('Lp', 'k + 1')}; q++) {
        let i = ${T('Li', 'q')}; let a = ${W.L('q')}; let b = ${im('L', nL, 'q')};
        ${W.r('i')} -= a * x - b * y; ${im('r', n, 'i')} -= a * y + b * x;
      }
    }
    let c = ${W.r('j')}; let d = ${im('r', n, 'j')};
    ${W.r('j')} = 0.0; ${im('r', n, 'j')} = 0.0; ${W.D('j')} = c; ${im('D', n, 'j')} = d;
    for (var p = ${T('Lp', 'j')}; p < ${T('Lp', 'j + 1')}; p++) {
      let i = ${T('Li', 'p')}; let z = over(vec2f(${W.r('i')}, ${im('r', n, 'i')}), vec2f(c, d));
      ${W.L('p')} = z.x; ${im('L', nL, 'p')} = z.y; ${W.r('i')} = 0.0; ${im('r', n, 'i')} = 0.0;
    }
  }
  for (var k = 0; k < DIM; k++) { let i = ${T('prow', 'k')}; ${W.r('k')} = ${K('br', 'i')}; ${im('r', n, 'k')} = ${K('bi', 'i')}; }
  for (var k = 0; k < DIM; k++) {
    let x = ${W.r('k')}; let y = ${im('r', n, 'k')};
    for (var p = ${T('Lp', 'k')}; p < ${T('Lp', 'k + 1')}; p++) {
      let i = ${T('Li', 'p')}; let a = ${W.L('p')}; let b = ${im('L', nL, 'p')};
      ${W.r('i')} -= a * x - b * y; ${im('r', n, 'i')} -= a * y + b * x;
    }
  }
  for (var k = DIM - 1; k >= 0; k--) {
    let z = over(vec2f(${W.r('k')}, ${im('r', n, 'k')}), vec2f(${W.D('k')}, ${im('D', n, 'k')}));
    ${W.r('k')} = z.x; ${im('r', n, 'k')} = z.y;
    for (var p = ${T('Up', 'k')}; p < ${T('Up', 'k + 1')}; p++) {
      let i = ${T('Ui', 'p')}; let a = ${W.U('p')}; let b = ${im('U', nU, 'p')};
      ${W.r('i')} -= a * z.x - b * z.y; ${im('r', n, 'i')} -= a * z.y + b * z.x;
    }
  }
}
// a / b, scaled so that |b|^2 stays in range: capacitances of 1e-15 squared would not.
fn over(a: vec2f, b: vec2f) -> vec2f {
  let big = max(max(abs(b.x), abs(b.y)), 1e-30); let c = b / big; let d = a / big;
  return vec2f(d.x * c.x + d.y * c.y, d.y * c.x - d.x * c.y) / dot(c, c);
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  m = i32(id.x);
  if (m >= M || ${Z.flag(0)} != 0.0) { return; }
  for (var i = 0; i < DIM; i++) { ${W.del('i')} = 0.0; }
  reference(${STEP}); assemble(${STEP}, false);
  for (var k = 0; k < run.count; k++) {
    respond(F[k * M + m]);
    for (var j = 0; j < ${s.nOut}; j++) {
      let i = ${T('at', T('out', 'j'))};
      O[(2 * (k * ${s.nOut} + j)) * M + m] = ${W.r('i')}; O[(2 * (k * ${s.nOut} + j) + 1) * M + m] = ${im('r', n, 'i')};
    }
  }
}`;
  return {code: head + assembly + (s.complex ? response : newton), floats};
}
