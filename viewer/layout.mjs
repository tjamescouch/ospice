// Where a deck's parts and wires go on the schematic. No DOM here: schematic.mjs draws what this returns.
//
// Everything sits on a 10-unit grid. A part is {x, y, r, m}: its centre, a rotation in degrees, and whether
// it is mirrored top to bottom first. Wires run along the grid and may cross, but never touch another net,
// so the netlist can be read back from the drawing alone (tests/test_schematic.py does).
export const GRID = 10;
const snap = v => GRID * Math.round(v / GRID);

// The pins of a part around its own centre, in the order of its nodes, the way each one faces, and the
// part's box [x0, y0, x1, y1].
const LEFT = [-1, 0], RIGHT = [1, 0], UP = [0, -1], DOWN = [0, 1];
export function shape(el) {
  const n = el.nodes.length;
  if ('EG'.includes(el.kind) || (el.kind === 'S' && el.nodes.length > 2)) return {pins: [[-30, 0], [30, 0], [-10, 20], [10, 20]], out: [LEFT, RIGHT, DOWN, DOWN], box: [-30, -10, 30, 20]};
  if ('MQJ'.includes(el.kind)) {
    const bulk = n > 3 && el.nodes[3] !== el.nodes[2];                // drawn only when it is not tied to the source
    return {pins: [[10, -30], [-30, 0], [10, 30], ...(bulk ? [[30, 0]] : [])], out: [UP, LEFT, DOWN, RIGHT], box: [-30, -30, bulk ? 30 : 20, 30]};
  }
  if (el.kind === 'X') {
    const left = Math.ceil(n / 2), h = 10 * Math.max(1, left), side = (i, of) => 20 * i - 10 * (of - 1);
    const rows = el.nodes.map((_, i) => (i < left ? [-40, side(i, left)] : [40, side(i - left, n - left)]));
    return {pins: rows, out: rows.map(([x]) => (x < 0 ? LEFT : RIGHT)), box: [-40, -h, 40, h]};
  }
  return {pins: [[-30, 0], [30, 0]], out: [LEFT, RIGHT], box: [-30, -10, 30, 10]};
}

const turn = ([x, y], {r = 0, m = false}) => {
  if (m) y = -y;
  return r === 90 ? [-y, x] : r === 180 ? [-x, -y] : r === 270 ? [y, -x] : [x, y];
};
export const pinsAt = (el, at) => shape(el).pins.map(p => { const [x, y] = turn(p, at); return [at.x + x, at.y + y]; });
export function boxAt(el, at) {
  const [a, b, c, d] = shape(el).box, [x, y] = turn([a, b], at), [u, v] = turn([c, d], at);
  return [at.x + Math.min(x, u), at.y + Math.min(y, v), at.x + Math.max(x, u), at.y + Math.max(y, v)];
}
const apart = (p, q, gap) => p[2] + gap <= q[0] || q[2] + gap <= p[0] || p[3] + gap <= q[1] || q[3] + gap <= p[1];

// The free place nearest to the one asked for.
export function settle(el, at, boxes, gap = 2 * GRID) {
  at = {...at, x: snap(at.x), y: snap(at.y)};
  for (let ring = 0; ; ring++) {
    let best = null;
    for (let i = -ring; i <= ring; i++) for (const [dx, dy] of [[i, -ring], [i, ring], [-ring, i], [ring, i]]) {
      const to = {...at, x: at.x + GRID * dx, y: at.y + GRID * dy}, d = dx * dx + dy * dy;
      if ((!best || d < best.d) && boxes.every(b => apart(boxAt(el, to), b, gap))) best = {to, d};
    }
    if (best) return best.to;
  }
}

// Nodes held by a plain DC source to ground with a supply's name. They get a rail symbol at each pin, not wires.
export function railsOf(elems) {
  const rails = new Set();
  for (const e of elems) if (e.kind === 'V' && e.nodes.includes('0') && !e.wave && !e.acMag) {
    const other = e.nodes[0] === '0' ? e.nodes[1] : e.nodes[0];
    if (other !== '0' && (/^(vdd|vcc|vss|vee|vp|vn|vbias|sup)/i.test(other) || /^(vdd|vcc|vss|vee)/i.test(e.name))) rails.add(other);
  }
  return rails;
}

// Places for the parts that `saved` does not have, from the sources on the left to `out` on the right.
export function place(deck, elems, saved = {}) {
  const rails = railsOf(elems), tagged = n => n === '0' || rails.has(n), nets = [...new Set(elems.flatMap(e => e.nodes))].filter(n => !tagged(n));
  const next = Object.fromEntries(nets.map(n => [n, new Set()])), depth = {}, queue = [];
  for (const e of elems) for (const a of e.nodes) for (const b of e.nodes) if (a !== b && !tagged(a) && !tagged(b)) next[a].add(b);
  const seed = n => { if (!(n in depth)) { depth[n] = 0; queue.push(n); } };
  for (const e of elems) if ('VI'.includes(e.kind)) e.nodes.filter(n => !tagged(n)).forEach(seed);
  for (const n of nets) if (/^(in|vin|ac_p|src)/i.test(n)) seed(n);
  if (!queue.length && nets.length) seed(nets[0]);
  let last = 0;
  for (let rest = nets.slice(); ;) {
    while (queue.length) { const u = queue.shift(); last = Math.max(last, depth[u]); for (const v of next[u]) if (!(v in depth)) { depth[v] = depth[u] + 1; queue.push(v); } }
    rest = rest.filter(n => !(n in depth));
    if (!rest.length) break;
    depth[rest[0]] = last + 1; queue.push(rest[0]);
  }
  for (const n of nets) if (/^v?out$/i.test(n)) depth[n] = last;
  const columns = new Map(), spot = {};
  for (const n of nets) columns.set(depth[n], [...(columns.get(depth[n]) ?? []), n]);
  for (const [c, list] of columns) list.forEach((n, i) => { spot[n] = [160 * c, 160 * i - 80 * (list.length - 1)]; });

  const places = {}, boxes = [], put = (el, at, gap) => { places[el.name] = settle(el, at, boxes, gap); boxes.push(boxAt(el, places[el.name])); };
  for (const el of elems) if (saved[el.name]) put(el, saved[el.name]);
  const used = {};
  let supplies = 0;
  for (const el of elems) {
    if (saved[el.name]) continue;
    const [a, b] = el.nodes, P = spot[a], Q = spot[b], nth = key => (used[key] = (used[key] ?? -1) + 1);
    if (el.kind === 'X') {
      const at = el.nodes.map(n => spot[n]).filter(Boolean);
      put(el, {x: at.reduce((s, p) => s + p[0], 0) / Math.max(1, at.length), y: at.reduce((s, p) => s + p[1], 0) / Math.max(1, at.length), r: 0, m: false}, 30);
    } else if ('MQJ'.includes(el.kind)) {
      const type = deck.models[el.model]?.type ?? '', m = /^p/.test(type), top = spot[a], low = spot[el.nodes[2]], gate = spot[b];
      const x = (top ?? low ?? [gate ? gate[0] + 70 : 0])[0] - 10;
      const y = top && low ? (top[1] + low[1]) / 2 : top ? top[1] + (m ? -50 : 50) : low ? low[1] + (m ? 50 : -50) : gate ? gate[1] : 0;
      put(el, {x, y, r: 0, m}, 30);
    } else if (P && Q) {
      const flat = Math.abs(Q[0] - P[0]) >= Math.abs(Q[1] - P[1]), k = nth([a, b].sort().join(' ')), off = (k % 2 ? -1 : 1) * (flat ? 50 : 90) * Math.ceil(k / 2);
      put(el, {x: (P[0] + Q[0]) / 2 + (flat ? 0 : off), y: (P[1] + Q[1]) / 2 + (flat ? off : 0), r: flat ? (P[0] <= Q[0] ? 0 : 180) : P[1] <= Q[1] ? 90 : 270, m: false}, 30);
    } else if (P || Q) {
      const [x, y] = P ?? Q, other = P ? b : a, up = other !== '0', k = nth(`${P ? a : b} ${up}`), left = 'VI'.includes(el.kind);
      put(el, {x: x + (left ? -50 : 0) + (k % 2 ? 1 : -1) * 90 * Math.ceil(k / 2), y: y + (up ? -50 : 50), r: !!P === up ? 270 : 90, m: false}, 30);
    } else put(el, {x: -140 - 70 * supplies++, y: 0, r: a === '0' ? 270 : 90, m: false}, 30);
  }
  return places;
}

// ---- Wires. A net is a set of unit steps between grid points; `ways` holds, for each point, which of the
// four directions the net leaves it by.
const DX = [1, 0, -1, 0], DY = [0, 1, 0, -1], STRAIGHT = [5, 10];         // direction bits: right 1, down 2, left 4, up 8
const key = (x, y) => (x + 8192) * 16384 + (y + 8192);
const unkey = k => [Math.floor(k / 16384) - 8192, (k % 16384) - 8192];

class Heap {
  constructor() { this.a = []; }
  push(c, v) { const a = this.a; let i = a.push([c, v]) - 1; while (i && a[(i - 1) >> 1][0] > a[i][0]) { [a[i], a[(i - 1) >> 1]] = [a[(i - 1) >> 1], a[i]]; i = (i - 1) >> 1; } }
  pop() {
    const a = this.a, top = a[0], end = a.pop();
    if (a.length) { a[0] = end; for (let i = 0; ;) { let j = 2 * i + 1; if (j >= a.length) break; if (j + 1 < a.length && a[j + 1][0] < a[j][0]) j++; if (a[i][0] <= a[j][0]) break; [a[i], a[j]] = [a[j], a[i]]; i = j; } }
    return top;
  }
}

// {parts, pins, nets, tags, box}: pins are {el, i, net, x, y, out}, nets map a name to its `ways`, and tags
// are the pins shown with a symbol or a name instead of a wire (ground, rails, and any the router gave up on).
export function layout(deck, saved = {}) {
  const elems = (deck.topElements ?? deck.elements).filter(e => e.kind !== 'K'), rails = railsOf(elems), places = place(deck, elems, saved);
  const parts = elems.map(el => ({el, at: places[el.name], box: boxAt(el, places[el.name])})), pins = [], blocked = new Set(), pinAt = new Map(), tags = [];
  for (const {el, at, box} of parts) {
    for (let x = box[0]; x <= box[2]; x += GRID) for (let y = box[1]; y <= box[3]; y += GRID) blocked.add(key(x / GRID, y / GRID));
    pinsAt(el, at).forEach(([x, y], i) => {
      const pin = {el, i, net: el.nodes[i], x, y, out: turn(shape(el).out[i], at)};
      pins.push(pin); pinAt.set(key(x / GRID, y / GRID), pin);
    });
  }
  for (const p of pins) if (p.net === '0' || rails.has(p.net)) { tags.push(p); blocked.add(key(p.x / GRID + p.out[0], p.y / GRID + p.out[1])); }
  const span = (i, f) => f(...parts.map(p => p.box[i])), box = parts.length ? [span(0, Math.min), span(1, Math.min), span(2, Math.max), span(3, Math.max)] : [0, 0, 0, 0];
  const lim = [box[0] / GRID - 6, box[1] / GRID - 6, box[2] / GRID + 6, box[3] / GRID + 6];

  const groups = new Map(), nets = new Map(), taken = new Map();                              // taken: point -> [[net, bits], ...]
  for (const p of pins) if (!tags.includes(p)) groups.set(p.net, [...(groups.get(p.net) ?? []), p]);
  const reach = l => Math.max(...l.map(p => p.x)) - Math.min(...l.map(p => p.x)) + Math.max(...l.map(p => p.y)) - Math.min(...l.map(p => p.y));
  for (const [net, list] of [...groups].sort((a, b) => reach(a[1]) - reach(b[1]))) {
    const ways = new Map(), left = new Set(list), mark = (k, bit) => {
      ways.set(k, (ways.get(k) ?? 0) | bit);
      const here = taken.get(k) ?? [], own = here.find(h => h[0] === net);
      if (own) own[1] |= bit; else taken.set(k, [...here, [net, bit]]);
    };
    nets.set(net, ways);
    const start = list[0], home = key(start.x / GRID, start.y / GRID);
    ways.set(home, 0); left.delete(start);
    while (left.size) {
      const goals = new Map([...left].map(p => [key(p.x / GRID, p.y / GRID), p])), cost = new Map(), from = new Map(), heap = new Heap();
      for (const k of ways.keys()) if (!(taken.get(k)?.length > 1)) { cost.set(k * 5 + 4, 0); heap.push(0, k * 5 + 4); }
      let end = null;
      while (heap.a.length) {
        const [c, s] = heap.pop(), k = Math.floor(s / 5), d = s % 5;
        if (c > cost.get(s)) continue;
        if (goals.has(k)) { end = s; break; }
        const [x, y] = unkey(k), across = taken.get(k)?.some(h => h[0] !== net);
        for (let e = 0; e < 4; e++) {
          if (d < 4 && (e === (d + 2) % 4 || (across && e !== d))) continue;                   // no way back, and no turn on another net
          const X = x + DX[e], Y = y + DY[e], to = key(X, Y);
          if (X < lim[0] || Y < lim[1] || X > lim[2] || Y > lim[3] || ways.has(to)) continue;
          if (blocked.has(to) && pinAt.get(to)?.net !== net) continue;
          if (pinAt.has(to) && !goals.has(to)) continue;
          const there = taken.get(to) ?? [];
          if (there.length > 1 || (there.length && there[0][1] !== STRAIGHT[(e + 1) % 2])) continue;
          const near = [[1, 0], [-1, 0], [0, 1], [0, -1]].some(([a, b]) => { const p = pinAt.get(key(X + a, Y + b)); return p && p.net !== net; });
          const total = c + 1 + (d < 4 && d !== e ? 3 : 0) + (there.length ? 4 : 0) + (near ? 1 : 0), t = to * 5 + e;
          if (total < (cost.get(t) ?? Infinity)) { cost.set(t, total); from.set(t, s); heap.push(total, t); }
        }
      }
      if (end === null) { for (const p of left) tags.push(p); tags.push(start); break; }       // no way through: name both sides
      left.delete(goals.get(Math.floor(end / 5)));
      for (let t = end; from.has(t); t = from.get(t)) { mark(Math.floor(t / 5), 1 << (((t % 5) + 2) % 4)); mark(Math.floor(from.get(t) / 5), 1 << (t % 5)); }
    }
  }
  return {parts, pins, nets, tags: [...new Set(tags)], rails, places, box};
}

// A net as straight runs [x0, y0, x1, y1], and the points where three or more of them meet.
export function runs(ways) {
  const out = [], dots = [];
  for (const [k, bits] of ways) {
    const [x, y] = unkey(k);
    if ([1, 2, 4, 8].filter(b => bits & b).length > 2) dots.push([x * GRID, y * GRID]);
    for (const e of [0, 1]) if (bits & (1 << e) && !(bits & (1 << (e + 2)) && ways.get(key(x - DX[e], y - DY[e])) & (1 << e))) {
      let X = x, Y = y;
      while (ways.get(key(X, Y)) & (1 << e)) { X += DX[e]; Y += DY[e]; }
      out.push([x * GRID, y * GRID, X * GRID, Y * GRID]);
    }
  }
  return {runs: out, dots};
}

// The unbranched stretch of a net through the unit step nearest to (x, y), as steps [k, direction], and
// the pins on each side of it. Removing it splits the net in two.
export function stretch(map, net, x, y) {
  const ways = map.nets.get(net), pins = new Map(map.pins.filter(p => p.net === net).map(p => [key(p.x / GRID, p.y / GRID), p]));
  let best = null;
  for (const [k, bits] of ways) for (const e of [0, 1]) if (bits & (1 << e)) {
    const [a, b] = unkey(k), d = Math.hypot(GRID * (a + DX[e] / 2) - x, GRID * (b + DY[e] / 2) - y);
    if (!best || d < best.d) best = {d, k, e};
  }
  if (!best) return null;
  const go = (k, e) => { const [a, b] = unkey(k); return key(a + DX[e], b + DY[e]); }, steps = [[best.k, best.e]];
  const follow = (k, e) => {
    for (;;) {
      k = go(k, e);
      const on = [0, 1, 2, 3].filter(f => ways.get(k) & (1 << f) && f !== (e + 2) % 4);
      if (pins.has(k) || on.length !== 1) return k;
      steps.push([k, e = on[0]]);
    }
  };
  const one = follow(best.k, best.e), two = follow(go(best.k, best.e), (best.e + 2) % 4);
  const cut = new Set(steps.flatMap(([k, e]) => [`${k} ${e}`, `${go(k, e)} ${(e + 2) % 4}`]));
  const side = start => {
    const seen = new Set([start]), todo = [start];
    while (todo.length) { const k = todo.pop(); for (let e = 0; e < 4; e++) if (ways.get(k) & (1 << e) && !cut.has(`${k} ${e}`)) { const t = go(k, e); if (!seen.has(t)) { seen.add(t); todo.push(t); } } }
    return [...pins].filter(([k]) => seen.has(k)).map(([, p]) => p);
  };
  return {steps: steps.map(([k, e]) => [...unkey(k), ...unkey(go(k, e))].map(v => v * GRID)), sides: [side(one), side(two)]};
}
