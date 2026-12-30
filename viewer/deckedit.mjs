// Change values inside a netlist's text and leave everything else, comments and spacing included, as it is.

const SUFFIXES = [[1e12, 't'], [1e9, 'g'], [1e6, 'meg'], [1e3, 'k'], [1, ''], [1e-3, 'm'], [1e-6, 'u'], [1e-9, 'n'], [1e-12, 'p'], [1e-15, 'f']];

// Six digits, with a SPICE suffix: 4700 -> 4.7k
export function spiceNumber(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  const [scale, suffix] = SUFFIXES.find(([s]) => a >= s * 0.9999995) ?? SUFFIXES[SUFFIXES.length - 1];
  return Number((v / scale).toPrecision(6)) + suffix;
}

// A Verilog block is not netlist: spaces in its place, so that positions still hold.
const blankVerilog = text => text.replace(/^[ \t]*\.verilog[ \t]*\r?\n[\s\S]*?^[ \t]*\.endverilog[ \t]*$/gim, s => s.replace(/[^\n]/g, ' '));

// Every top-level element: its name, its tokens as {at, end, text} and the stretch of text it covers,
// continuation lines included.
const TOKEN = /(?:\{[^}]*\}|'[^']*'|[^\s=])+|=/g;       // {2 * r} is one
function elements(text) {
  text = blankVerilog(text);
  const out = [];
  let at = 0, first = true, depth = 0, open = null;
  for (const raw of text.split('\n')) {
    const code = raw.split(/[;$]/)[0], lead = code.trimStart(), tokens = [...code.matchAll(TOKEN)].map(m => ({at: at + m.index, end: at + m.index + m[0].length, text: m[0]}));
    if (/^\.end\s*$/i.test(lead)) break;
    if (lead && !first && lead[0] !== '*') {
      if (lead[0] === '+') {
        if (tokens[0].text === '+') tokens.shift(); else { tokens[0].at++; tokens[0].text = tokens[0].text.slice(1); }
        if (open) { open.tokens.push(...tokens); open.lines[1] = at + raw.length + 1; }
      } else {
        open = null;
        if (/^\.subckt\b/i.test(lead)) depth++;
        else if (/^\.ends\b/i.test(lead)) depth--;
        else if (lead[0] !== '.' && depth === 0) out.push(open = {name: tokens[0].text.toLowerCase(), tokens, lines: [at, at + raw.length + 1]});
      }
    }
    at += raw.length + 1; first = false;
  }
  return out;
}

const VALUE_AT = {R: 3, C: 3, L: 3, K: 3, E: 5, G: 5, F: 4, H: 4};

// Set values by part name (r1, vdd, m1.w). Returns the new text and the names it could not find a place for.
export function setValues(text, values) {
  const found = elements(text), edits = [], missing = [];
  for (const [name, v] of Object.entries(values)) {
    const el = found.find(e => e.name === name), cut = name.lastIndexOf('.'), mos = el ? null : found.find(e => e.name === name.slice(0, cut) && e.name[0] === 'm');
    const num = spiceNumber(v), swap = t => edits.push([t.at, t.end, num]), after = (t, s) => edits.push([t.end, t.end, s]);
    if (mos) {
      const T = mos.tokens, k = T.findIndex((t, i) => t.text.toLowerCase() === name.slice(cut + 1) && T[i + 1]?.text === '=');
      if (k >= 0) swap(T[k + 2]); else after(T[T.length - 1], ` ${name.slice(cut + 1).toUpperCase()}=${num}`);
    } else if (el && 'vi'.includes(name[0])) {
      const T = el.tokens, dc = T.findIndex((t, i) => i > 2 && t.text.toLowerCase() === 'dc');
      const spot = dc >= 0 ? T[dc + (T[dc + 1]?.text === '=' ? 2 : 1)] : /^[-+.\d{]/.test(T[3]?.text ?? '') ? T[3] : null;
      if (spot) swap(spot); else after(T[2], ` DC ${num}`);
    } else if (el && el.tokens[VALUE_AT[name[0].toUpperCase()]]) swap(el.tokens[VALUE_AT[name[0].toUpperCase()]]);
    else missing.push(name);
  }
  for (const [a, b, s] of edits.sort((p, q) => q[0] - p[0])) text = text.slice(0, a) + s + text.slice(b);
  return {text, missing};
}

// ---- What the schematic changes (schematic.mjs). Each takes a netlist's text and returns the new one.

const apply = (text, edits) => { for (const [a, b, s] of edits.sort((p, q) => q[0] - p[0])) text = text.slice(0, a) + s + text.slice(b); return text; };
const net = n => (/^(0|gnd)$/i.test(n) ? '0' : n.toLowerCase());
const the = (text, name) => { const el = elements(text).find(e => e.name === name); if (!el) throw new Error(`${name.toUpperCase()} is not in the netlist`); return el; };

// The tokens that name an element's nodes. Tokens from the first NAME= on are parameters.
function nodeTokens({name, tokens}) {
  const eq = tokens.findIndex(t => t.text === '='), plain = tokens.slice(0, eq < 0 ? tokens.length : eq - 1).filter(t => !/^params:$/i.test(t.text)), kind = name[0];
  if (kind === 'k') return [];
  if (kind === 'x') return plain.slice(1, -1);
  return plain.slice(1, 1 + ({e: 4, g: 4, j: 3, q: 3, m: plain.length >= 6 ? 4 : 3}[kind] ?? 2));
}
export const netsOf = text => new Set(elements(text).flatMap(e => nodeTokens(e).map(t => net(t.text))));
function freshNet(text) { const used = netsOf(text); let k = 1; while (used.has(`n${k}`)) k++; return `n${k}`; }

// Every directive's text outside comments, as {at, text}.
function directives(text) {
  text = blankVerilog(text);
  const out = [];
  let at = 0, inside = false;
  for (const raw of text.split('\n')) {
    const lead = raw.trimStart();
    if (lead[0] === '.') inside = true; else if (lead && lead[0] !== '+' && lead[0] !== '*') inside = false;
    if (inside && lead[0] !== '*') out.push({at, text: raw.split(/[;$]/)[0]});
    at += raw.length + 1;
  }
  return out;
}

// What stands after an element's nodes: a value, a source's waveform, a model and its parameters.
export function valueOf(text, name) { const el = the(text, name); return el.tokens.slice(valueStart(el)).map(t => t.text).join(' ').replace(/ ?= ?/g, '='); }
const valueStart = el => (el.name[0] === 'k' ? 3 : 1 + nodeTokens(el).length);

// Only the tokens that differ are replaced, so that comments between continuation lines stay.
export function setValue(text, name, value) {
  const el = the(text, name), old = el.tokens.slice(valueStart(el)), now = value.match(TOKEN) ?? [];
  if (!now.length) throw new Error(`${name.toUpperCase()} needs a value`);
  if (/[;$\n]/.test(value)) throw new Error('a value cannot hold ; or $');
  let a = 0, b = 0;
  while (a < old.length && a < now.length && old[a].text === now[a]) a++;
  while (b < old.length - a && b < now.length - a && old[old.length - 1 - b].text === now[now.length - 1 - b]) b++;
  const fresh = now.slice(a, now.length - b).join(' ').replace(/ ?= ?/g, '='), gone = old.slice(a, old.length - b);
  if (gone.length) return apply(text, gone.map((t, i) => [t.at, t.end, i ? '' : fresh]));
  if (!fresh) return text;
  const after = a ? old[a - 1] : el.tokens[valueStart(el) - 1];
  return apply(text, [[after.end, after.end, ` ${fresh}`]]);
}

// Join two nets under one name: ground if either is ground, else the one that was not made up here.
export function connect(text, a, b) {
  if (a === b) return text;
  if (b === '0' || (a !== '0' && /^n\d+$/.test(a) && !/^n\d+$/.test(b))) [a, b] = [b, a];
  const edits = elements(text).flatMap(nodeTokens).filter(t => net(t.text) === b).map(t => [t.at, t.end, a]);
  for (const d of directives(text)) for (const v of d.text.matchAll(/\bv\s*\(([^()]*)\)/gi)) {
    const inside = d.at + v.index + v[0].indexOf('(') + 1;
    for (const m of v[1].matchAll(/[^\s,]+/g)) if (net(m[0]) === b) edits.push([inside + m.index, inside + m.index + m[0].length, a]);
  }
  return apply(text, edits);
}

// Put some pins, [name, index] each, on a new net of their own.
export function detach(text, pins) {
  const name = freshNet(text), found = elements(text);
  return apply(text, pins.map(([n, i]) => { const t = nodeTokens(found.find(e => e.name === n))[i]; return [t.at, t.end, name]; }));
}

const FIRST = {r: '1k', c: '100n', l: '1m', v: 'DC 1', i: 'DC 1m', d: 'd_default', q: 'npn_default'};
export const PALETTE = Object.keys(FIRST).map(k => k.toUpperCase());
// A new part after the last one, on nets of its own; a source's second pin is grounded. Returns {text, name}.
export function addPart(text, kind) {
  kind = kind.toLowerCase();
  const found = elements(text), names = new Set(found.map(e => e.name)), end = found.length ? found[found.length - 1].lines[1] : Math.max(0, text.split('\n', 1)[0].length + 1);
  let k = 1; while (names.has(kind + k)) k++;
  const used = netsOf(text), nets = [];
  for (let i = 1; nets.length < (kind === 'q' ? 3 : 2); i++) if (!used.has(`n${i}`)) nets.push(`n${i}`);
  if ('vi'.includes(kind)) nets[1] = '0';
  const line = `${(kind + k).toUpperCase()} ${nets.join(' ')} ${FIRST[kind]}\n`, head = text.slice(0, end);
  return {text: head + (head && !head.endsWith('\n') ? '\n' : '') + line + text.slice(end), name: kind + k};
}

export function removePart(text, name) {
  const el = the(text, name), user = elements(text).find(e => (e.name[0] === 'k' && e.tokens.slice(1, 3).some(t => t.text.toLowerCase() === name)) || ('fh'.includes(e.name[0]) && e.tokens[3]?.text.toLowerCase() === name));
  if (user) throw new Error(`${name.toUpperCase()} is used by ${user.name.toUpperCase()}`);
  const kept = text.slice(...el.lines).split('\n').filter(l => l.trimStart()[0] === '*').map(l => `${l}\n`).join('');
  const {places} = readPlaces(text);
  delete places[name];
  text = text.slice(0, el.lines[0]) + kept + text.slice(el.lines[1]);
  return Object.keys(readPlaces(text).places).length ? writePlaces(text, places) : text;
}

// Places on the schematic are kept in comments that other simulators skip: *@ r1=120,80,90 m2=200,80,0m
export function readPlaces(text) {
  const places = {}, lines = [];
  let at = 0;
  for (const raw of text.split('\n')) {
    if (raw.startsWith('*@')) {
      lines.push([at, at + raw.length + 1]);
      for (const m of raw.matchAll(/(\S+)=(-?\d+),(-?\d+),(0|90|180|270)(m?)(?=\s|$)/g)) places[m[1].toLowerCase()] = {x: +m[2], y: +m[3], r: +m[4], m: !!m[5]};
    }
    at += raw.length + 1;
  }
  return {places, lines};
}
export function writePlaces(text, places) {
  const {lines} = readPlaces(text), rows = [];
  for (const [name, {x, y, r, m}] of Object.entries(places)) {
    const item = ` ${name}=${x},${y},${r}${m ? 'm' : ''}`;
    if (!rows.length || rows[rows.length - 1].length + item.length > 90) rows.push('*@');
    rows[rows.length - 1] += item;
  }
  const block = rows.map(r => `${r}\n`).join(''), end = text.search(/^[ \t]*\.end[ \t]*\r?$/im);
  if (lines.length) return apply(text, lines.map(([a, b], i) => [a, Math.min(b, text.length), i ? '' : block]));
  if (end >= 0) return text.slice(0, end) + block + text.slice(end);
  return text + (text && !text.endsWith('\n') ? '\n' : '') + block;
}
