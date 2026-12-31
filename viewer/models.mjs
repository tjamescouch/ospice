// What a .model card and an element line come to at the element's temperature: the numbers sel/devices.sel takes.
//
// Defaults and temperature laws are SPICE's, as ngspice has them. A parameter that ngspice acts on and ospice does
// not is refused here, never dropped: a deck either means what it says or does not run. src/models.py is the same in
// Python, with more words.
export const BOLTZMANN_K = 1.380649e-23, Q_ELEM = 1.602176634e-19, ZERO_C = 273.15;
export const EPS_OX = 3.9 * 8.854214871e-12;             // SPICE's value, 3e-6 above the physical one
const EPS_SI = 11.7 * 8.854214871e-12, T_REF = 300.15;   // where SPICE's built-in constants hold
const EKV_LEVEL = 44;                                     // .model LEVEL that selects the EKV-style MOSFET; 1 is Shichman-Hodges

// Parameters that ngspice acts on and these models do not have. The value beside one is its harmless default.
const REFUSED = {
  d: {fc: 0.5, fcs: 0.5, nbv: null, jsw: 0, js: null, cjp: 0, cjsw: 0, ns: null, ikr: 0, ikp: 0, tnom: null, trs: 0, trs1: 0, trs2: 0, tm1: 0, tm2: 0,
    ttt1: 0, ttt2: 0, tcv: 0, tlev: 0, tlevc: 0, jtun: 0, jtunsw: 0, level: 1, rsw: 0},
  q: {fc: 0.5, irb: 0, ptf: 0, nkf: 0.5, nk: 0.5, tnom: null, level: 1, rco: 0, tlev: 0, tlevc: 0, iss: 0},
  m: {fc: 0.5, tnom: null, tpg: 1, nss: 0},
  j: {fc: 0.5, b: 1, tnom: null, level: 1, tcv: 0, bex: 0, xti: null, eg: null},
  sw: {}, csw: {},
};
const KINDS = {d: 'd', npn: 'q', pnp: 'q', nmos: 'm', pmos: 'm', njf: 'j', pjf: 'j', sw: 'sw', csw: 'csw'};
// What may follow the model's name (or the value) on an element line.
const JUNCTION = ['area', 'm', 'temp', 'dtemp'], PASSIVE = ['tc1', 'tc2', 'm', 'temp', 'dtemp'];
export const INSTANCE = {D: JUNCTION, Q: JUNCTION, J: JUNCTION, M: ['w', 'l', 'm', 'ad', 'as', 'pd', 'ps', 'nrd', 'nrs', 'temp', 'dtemp'], R: PASSIVE, C: ['ic', ...PASSIVE], L: ['ic', ...PASSIVE]};

// Refuse a model whose card asks for physics that is not here.
export function check(name, {type, params: mp}) {
  const kind = KINDS[type];
  if (!kind) throw new Error(`Unsupported .model type '${type}' (${name})`);
  for (const [k, harmless] of Object.entries(REFUSED[kind])) if (k in mp && mp[k] !== harmless) throw new Error(`Unsupported parameter ${k.toUpperCase()} in .model ${name}`);
  if (kind === 'm' && ![1, EKV_LEVEL].includes(mp.level ?? 1)) throw new Error(`Unsupported MOSFET LEVEL ${mp.level} in .model ${name}: there are 1 and ${EKV_LEVEL}`);
  const rb = mp.rb ?? 0, rbm = mp.rbm ?? rb;
  if (kind === 'q' && rbm >= 0 && rbm < rb) throw new Error(`Unsupported RBM below RB in .model ${name}`);
}

export const thermal = temp => (BOLTZMANN_K * temp) / Q_ELEM;
const gap = temp => 1.16 - (7.02e-4 * temp * temp) / (temp + 1108);
// How far a built-in potential has moved from T_REF, apart from its scaling with temperature.
const shift = temp => -2 * thermal(temp) * (1.5 * Math.log(temp / T_REF) + (Q_ELEM * (1.1150877 / (2 * T_REF) - gap(temp) / (2 * temp))) / BOLTZMANN_K);
// A built-in potential given at tnom, at temp and at T_REF.
function potential(phi, temp, tnom) {
  const ref = (phi - shift(tnom)) / (tnom / T_REF);
  return [(temp / T_REF) * ref + shift(temp), ref];
}
// A junction's potential at temp, and the factor on its zero-bias capacitance.
function junction(phi, mj, temp, tnom) {
  const [now, ref] = potential(phi, temp, tnom), grow = (t, p) => 1 + mj * (4e-4 * (t - T_REF) - (p - ref) / ref);
  return [now, grow(temp, now) / grow(tnom, phi)];
}
// ln of the factor on a saturation current, before the emission coefficient divides it.
export const leak = (eg, xti, temp, tnom) => ((temp / tnom - 1) * eg) / thermal(temp) + xti * Math.log(temp / tnom);
export const temperature = (extra, temp) => (extra?.temp !== undefined ? extra.temp + ZERO_C : temp + (extra?.dtemp ?? 0));
const size = extra => (extra?.area ?? 1) * (extra?.m ?? 1);

// {junction: [Is, n kT/q, bv, ibv, hasBv], rest: the arguments of diode_all after gmin, charged}
export function diode(mp, extra, temp, tnom) {
  const t = temperature(extra, temp), area = size(extra), n = mp.n ?? 1, nr = mp.nr ?? 2, bv = mp.bv ?? 0, has = bv > 0 ? 1 : 0;
  const grown = leak(mp.eg ?? 1.11, mp.xti ?? 3, t, tnom), Is = (mp.is ?? 1e-14) * area * Math.exp(grown / n);
  let ibv = (mp.ibv ?? 1e-3) * area;
  if (ibv < (Is * bv) / thermal(t)) ibv = Is;            // SPICE: too little to be told from the saturation current, which it then starts from
  const mj = mp.m ?? mp.mj ?? 0.5, [vj, grow] = junction(mp.vj ?? mp.pb ?? 1, mj, t, tnom), cj = (mp.cjo ?? mp.cj0 ?? 0) * area * grow, tt = mp.tt ?? 0;
  return {junction: [Is, n * thermal(t), has ? bv : 100, ibv, has],
    rest: [mp.ikf > 0 ? 1 / (mp.ikf * area) : 0, (mp.isr ?? 0) * area * Math.exp(grown / nr), nr * thermal(t), tt, cj, vj, mj], charged: tt > 0 || cj > 0};
}

// Width, channel length, and oxide capacitance per area (0 when the model gives none).
export const mosSize = (mp, extra) => [extra?.w ?? mp.w ?? 100e-6, Math.max(1e-12, (extra?.l ?? mp.l ?? 100e-6) - 2 * (mp.ld ?? 0)), mp.cox ?? (mp.tox > 0 ? EPS_OX / mp.tox : 0)];

// {pol, ekv, channel: arguments of mos_ids or ekv_ids, charge: arguments of ekv_q* or mos_meyer or null, cgs, cgd, cgb,
//  bulk: the drain and source junctions as [Is, kT/q, bottom C, PB, MJ, sidewall C, MJSW]}
// Threshold (its sign that of an NMOS), surface potential and KP at t, by SPICE's laws for level 1.
function mosHeat(pol, vth, phi, gam, kp, t, tnom) {
  const phiT = potential(phi, t, tnom)[0];
  return [vth - gam * Math.sqrt(phi) + pol * 0.5 * (gap(tnom) - gap(t)) + 0.5 * (phiT - phi) + gam * Math.sqrt(phiT), phiT, kp / (t / tnom) ** 1.5];
}

export function mos({type, params: mp}, extra, temp, tnom) {
  const pol = type === 'pmos' ? -1 : 1, t = temperature(extra, temp), m = extra?.m ?? 1, ekv = mp.level === EKV_LEVEL, ut = thermal(t);
  const [w1, l, cox] = mosSize(mp, extra), w = w1 * m, pb = mp.pb ?? 0.8, mj = mp.mj ?? 0.5, mjsw = mp.mjsw ?? 0.5;
  const [pbT, grow] = junction(pb, mj, t, tnom), growSw = junction(pb, mjsw, t, tnom)[1], leaks = Math.exp(gap(tnom) / thermal(tnom) - gap(t) / ut);
  const dense = mp.js > 0 && extra?.ad > 0 && extra?.as > 0;
  const bulk = [['cbd', 'ad', 'pd'], ['cbs', 'as', 'ps']].map(([own, area, edge]) => [(dense ? mp.js * extra[area] : mp.is ?? (ekv ? 0 : 1e-14)) * m * leaks, ut,
    (mp[own] ?? (mp.cj ?? 0) * (extra?.[area] ?? 0)) * m * grow, pbT, mj, (mp.cjsw ?? 0) * (extra?.[edge] ?? 0) * m * growSw, mjsw]);
  const out = {pol, ekv, bulk, cgs: (mp.cgs ?? 0) * m + (mp.cgso ?? 0) * w, cgd: (mp.cgd ?? 0) * m + (mp.cgdo ?? 0) * w, cgb: (mp.cgbo ?? 0) * l * m};
  if (ekv) {
    const vto = mp.vto ?? mp.vt0 ?? 0.7 * pol, gam = mp.gamma ?? 0.5, eta = mp.eta ?? 0;
    const [vth, phi, kp] = mosHeat(pol, pol < 0 && vto < 0 ? Math.abs(vto) : pol * vto, mp.phi ?? 0.7, gam, mp.kp ?? 1.2e-4, t, tnom);
    return {...out, channel: [vth, phi, gam, (kp * w) / l, mp.lambda ?? 0, eta, mp.ucrit > 0 ? 1 / (mp.ucrit * l) : 0, ut], charge: cox > 0 ? [vth, phi, gam, eta, cox * w * l, ut] : null};
  }
  // What the card leaves out follows from the oxide and the doping, where it gives those.
  let phi = mp.phi ?? 0.6, gam = mp.gamma ?? 0, vto = mp.vto ?? mp.vt0 ?? 0;
  const kp = mp.kp ?? (cox > 0 ? (mp.uo ?? 600) * 1e-4 * cox : 2e-5);
  if (cox > 0 && mp.nsub > 0) {
    const doping = mp.nsub * 1e6;
    if (doping <= 1.45e16) throw new Error("a MOSFET's NSUB must exceed 1.45e10 per cubic cm");
    phi = mp.phi ?? Math.max(0.1, 2 * thermal(tnom) * Math.log(doping / 1.45e16));
    gam = mp.gamma ?? Math.sqrt(2 * EPS_SI * Q_ELEM * doping) / cox;
    vto = mp.vto ?? mp.vt0 ?? -0.5 * pol * gap(tnom) - 0.5 * pol * phi + pol * (gam * Math.sqrt(phi) + phi);     // a gate of the opposite doping to the bulk (TPG = 1)
  }
  const [vth, phiT, kpT] = mosHeat(pol, pol * vto, phi, gam, kp, t, tnom);
  return {...out, channel: [vth, (kpT * w) / l, mp.lambda ?? 0, gam, phiT], charge: cox > 0 ? [vth, gam, phiT, cox * w * l] : null};
}

// {pol, channel: [VTO, BETA, LAMBDA], gate: [Is, kT/q, CGS, CGD, PB]}
export function jfet({type, params: mp}, extra, temp, tnom) {
  const t = temperature(extra, temp), area = size(extra), [pb, grow] = junction(mp.pb ?? 1, 0.5, t, tnom);
  // SPICE: a negative VTO means depletion for NJF and PJF alike
  return {pol: type === 'pjf' ? -1 : 1, channel: [mp.vto ?? mp.vt0 ?? -2, (mp.beta ?? 1e-4) * area, mp.lambda ?? 0],
    gate: [(mp.is ?? 1e-14) * area * Math.exp(leak(1.11, 0, t, tnom)), thermal(t), (mp.cgs ?? 0) * area * grow, (mp.cgd ?? 0) * area * grow, pb]};
}

// {pol, currents: for bjt_currents, be: for bjt_base_charge, bc, outer (CJC outside the base resistance) and substrate
//  (CJS): for diode_q; each null without charge. lateral: the substrate junction is at the base, not the collector}
export function bjt({type, params: mp}, extra, temp, tnom) {
  const t = temperature(extra, temp), area = size(extra), ut = thermal(t), grown = leak(mp.eg ?? 1.11, mp.xti ?? 3, t, tnom), beta = (t / tnom) ** (mp.xtb ?? 0);
  const inverse = (...names) => { for (const n of names) if (mp[n] > 0) return 1 / mp[n]; return 0; };
  const ne = mp.ne ?? 1.5, nc = mp.nc ?? 2, Is = (mp.is ?? 1e-16) * area * Math.exp(grown), nf = (mp.nf ?? 1) * ut, nr = (mp.nr ?? 1) * ut;
  const iva = inverse('vaf', 'va'), ivb = inverse('var', 'vb'), ikf = inverse('ikf', 'ik') / area, ikr = inverse('ikr') / area;
  const depletion = (c, v, m, mj0) => { const mj = mp[m] ?? mj0, [phi, grow] = junction(mp[v] ?? 0.75, mj, t, tnom); return [(mp[c] ?? 0) * area * grow, phi, mj]; };
  const cje = depletion('cje', 'vje', 'mje', 0.33), cjc = depletion('cjc', 'vjc', 'mjc', 0.33), cjs = 'cjs' in mp ? depletion('cjs', 'vjs', 'mjs', 0) : [(mp.ccs ?? 0) * area, 0.75, 0];
  const {tf = 0, tr = 0, xcjc = 1} = mp;
  return {
    pol: type === 'pnp' ? -1 : 1, lateral: (mp.subs ?? (type === 'pnp' ? -1 : 1)) < 0,
    currents: [Is, nf, nr, (mp.bf ?? 100) * beta, (mp.br ?? 1) * beta, iva, ivb, ikf, ikr, ((mp.ise ?? 0) * area * Math.exp(grown / ne)) / beta, ne * ut, ((mp.isc ?? 0) * area * Math.exp(grown / nc)) / beta, nc * ut],
    be: tf > 0 || cje[0] > 0 ? [Is, nf, nr, iva, ivb, ikf, ikr, tf, ...cje, mp.xtf ?? 0, mp.vtf > 0 ? 1 / (1.44 * mp.vtf) : 0, (mp.itf ?? 0) * area] : null,
    bc: tr > 0 || cjc[0] > 0 ? [Is, nr, tr, cjc[0] * xcjc, cjc[1], cjc[2]] : null,
    outer: cjc[0] > 0 && xcjc < 1 ? [Is, nr, 0, cjc[0] * (1 - xcjc), cjc[1], cjc[2]] : null,
    substrate: cjs[0] > 0 ? [Is, nr, 0, ...cjs] : null,
  };
}

// The factor on a resistor's, capacitor's or inductor's value.
export function passive(extra, temp, tnom) {
  const d = temperature(extra, temp) - tnom;
  return 1 + (extra?.tc1 ?? 0) * d + (extra?.tc2 ?? 0) * d * d;
}

// Series resistances of each device: [parameter, node it splits, name of the internal node].
export const SERIES = {D: [['rs', 0, 'anode']], Q: [['rc', 0, 'collector'], ['rb', 1, 'base'], ['re', 2, 'emitter']], M: [['rd', 0, 'drain'], ['rs', 2, 'source']], J: [['rd', 0, 'drain'], ['rs', 2, 'source']]};
export function series(kind, param, mp, extra) {
  const r = mp[param] ?? (kind === 'M' ? (mp.rsh ?? 0) * (extra?.[param === 'rd' ? 'nrd' : 'nrs'] ?? 1) : 0);
  return r / (kind === 'M' ? extra?.m ?? 1 : size(extra));
}
