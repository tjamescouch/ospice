// For test_schematic.py. In: {do, decks | text, ...} on stdin. Out: JSON.
import fs from 'node:fs';
import {parseDeck} from '../viewer/spice.mjs';
import {boxAt, layout, runs, stretch} from '../viewer/layout.mjs';
import * as edit from '../viewer/deckedit.mjs';

const {do: what, ...job} = JSON.parse(fs.readFileSync(0, 'utf8'));
const pinName = p => `${p.el.name}.${p.i}`;
const map = text => layout(parseDeck(text), edit.readPlaces(text).places);

// What someone would read off the drawing: pins that lines join, whatever net the code says they belong to.
function readBack(m) {
  const boss = new Map(), find = a => { while (boss.get(a) !== a) a = boss.get(a); return a; }, join = (a, b) => { for (const k of [a, b]) if (!boss.has(k)) boss.set(k, k); boss.set(find(a), find(b)); };
  const lines = [...m.nets.values()].flatMap(w => runs(w).runs), dots = new Set([...m.nets.values()].flatMap(w => runs(w).dots.map(String)));
  const on = ([a, b, c, d], [x, y]) => x >= a && x <= c && y >= b && y <= d, ends = ([a, b, c, d]) => [[a, b], [c, d]];
  lines.forEach((l, i) => { join(`w${i}`, `w${i}`); lines.forEach((k, j) => {
    if (j >= i) return;
    // Lines join where one ends on the other, or at a dot. Two that only cross do not.
    if (ends(l).some(p => on(k, p)) || ends(k).some(p => on(l, p)) || [...dots].some(q => { const p = q.split(',').map(Number); return on(l, p) && on(k, p); })) join(`w${i}`, `w${j}`);
  }); });
  for (const p of m.pins) { join(pinName(p), pinName(p)); lines.forEach((l, i) => { if (on(l, [p.x, p.y])) join(pinName(p), `w${i}`); }); }
  for (const p of m.tags) join(pinName(p), `net ${p.net}`);
  m.pins.forEach((p, i) => m.pins.forEach((q, j) => { if (j < i && p.x === q.x && p.y === q.y) join(pinName(p), pinName(q)); }));
  const groups = {};
  for (const p of m.pins) (groups[find(pinName(p))] ??= []).push(pinName(p));
  return Object.values(groups).map(g => g.sort()).sort();
}
const fromDeck = m => { const g = {}; for (const p of m.pins) (g[p.net] ??= []).push(pinName(p)); return Object.values(g).map(v => v.sort()).sort(); };
const overlaps = m => m.parts.flatMap((p, i) => m.parts.slice(0, i).filter(q => { const a = boxAt(p.el, p.at), b = boxAt(q.el, q.at); return a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]; }).map(q => [p.el.name, q.el.name]));
const through = m => [...m.nets].flatMap(([net, w]) => runs(w).runs.flatMap(([a, b, c, d]) => m.parts.filter(({box: q}) => a < q[2] && c > q[0] && b < q[3] && d > q[1]).map(p => [net, p.el.name])));

const jobs = {
  draw: () => job.decks.map(text => { const t0 = performance.now(), m = map(text), ms = performance.now() - t0; return {drawn: readBack(m), deck: fromDeck(m), overlaps: overlaps(m), through: through(m), ms, named: m.tags.filter(p => p.net !== '0' && !m.rails.has(p.net)).length, places: Object.fromEntries(m.parts.map(p => [p.el.name, p.at]))}; }),
  // Cut each stretch of each net, and say how the pins should part.
  cut: () => job.decks.flatMap(text => { const m = map(text), out = []; for (const [net, w] of m.nets) for (const [a, b, c, d] of runs(w).runs) { const {sides} = stretch(m, net, (a + c) / 2, (b + d) / 2), side = sides[0].length <= sides[1].length ? sides[0] : sides[1];
    const next = edit.detach(edit.writePlaces(text, m.places), side.map(p => [p.el.name, p.i])); out.push({sides: sides.map(s => s.map(pinName).sort()), all: m.pins.filter(p => p.net === net).map(pinName).sort(), after: fromDeck(map(next)), before: fromDeck(m)}); } return out; }),
  edit: () => { let text = job.text; for (const [f, ...a] of job.steps) { const r = edit[f](text, ...a); text = r.text ?? r; } return {text}; },
  value: () => edit.valueOf(job.text, job.name),
  nets: () => fromDeck(map(job.text)),
};
let out;
try { out = jobs[what](); } catch (e) { out = {error: e.message, stack: e.stack}; }
console.log(JSON.stringify(out));
