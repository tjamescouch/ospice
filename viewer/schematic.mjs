// The schematic: draws a deck (layout.mjs says where everything goes) and edits it. The netlist's text is
// the only state. Every edit is a small change to that text (deckedit.mjs), and the drawing follows from it.
import {GRID, boxAt, layout, runs, settle, stretch} from './layout.mjs';
import {addPart, connect, detach, readPlaces, removePart, setValue, valueOf, writePlaces} from './deckedit.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';

function elSvg(tag, attrs = {}, text = null) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
  if (text !== null) n.textContent = text;
  return n;
}

function fmtShort(v, unit = '') {
  if (!Number.isFinite(v)) return '';
  const a = Math.abs(v);
  if (a === 0 || a < 1e-16) return '0' + unit;
  const tiers = [[1e9,'G'],[1e6,'M'],[1e3,'k'],[1,''],[1e-3,'m'],[1e-6,'u'],[1e-9,'n'],[1e-12,'p'],[1e-15,'f']];
  for (const [s, p] of tiers) if (a >= s * 0.999) return (v / s).toFixed(a / s >= 10 ? 1 : 2).replace(/\.0+$/, '') + p + unit;
  return v.toExponential(1) + unit;
}

function drawTwoTermSymbol(g, kind, isZener, isCoupled, waveKind) {
  // Draws canonical horizontal symbol centered at (0, 0) from x = -30 to x = +30
  if (kind === 'R') {
    g.appendChild(elSvg('path', {
      d: 'M -30 0 L -18 0 L -15 -6 L -9 6 L -3 -6 L 3 6 L 9 -6 L 15 6 L 18 0 L 30 0',
      fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.4', 'stroke-linejoin': 'round',
    }));
  } else if (kind === 'C') {
    g.appendChild(elSvg('path', {d: 'M -30 0 L -4 0 M 4 0 L 30 0 M -4 -10 L -4 10 M 4 -10 L 4 10', fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.5'}));
  } else if (kind === 'L') {
    g.appendChild(elSvg('path', {
      d: 'M -30 0 L -20 0 A 5 5 0 0 1 -10 0 A 5 5 0 0 1 0 0 A 5 5 0 0 1 10 0 A 5 5 0 0 1 20 0 L 30 0',
      fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.4',
    }));
    if (isCoupled) {
      g.appendChild(elSvg('path', {d: 'M -18 -8 L 18 -8 M -18 -11 L 18 -11', fill: 'none', stroke: '#888', 'stroke-width': '1'}));
      g.appendChild(elSvg('circle', {cx: -17, cy: 5, r: 1.8, fill: '#fff'}));
    }
  } else if (kind === 'D') {
    g.appendChild(elSvg('path', {d: 'M -30 0 L -8 0 M 8 0 L 30 0', fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.4'}));
    g.appendChild(elSvg('polygon', {points: '-8,-8 -8,8 7,0', fill: '#141414', stroke: '#fff', 'stroke-width': '1.4'}));
    const barD = isZener ? 'M 3 -10 L 8 -8 L 8 8 L 13 10' : 'M 8 -9 L 8 9';
    g.appendChild(elSvg('path', {d: barD, fill: 'none', stroke: '#fff', 'stroke-width': '1.6'}));
  } else if (kind === 'V' || kind === 'I') {
    g.appendChild(elSvg('path', {d: 'M -30 0 L -13 0 M 13 0 L 30 0', fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.4'}));
    g.appendChild(elSvg('circle', {cx: 0, cy: 0, r: 13, fill: '#060606', stroke: '#fff', 'stroke-width': '1.4'}));
    if (kind === 'I') {
      g.appendChild(elSvg('path', {d: 'M -7 0 L 7 0 M 3 -4 L 7 0 L 3 4', fill: 'none', stroke: '#fff', 'stroke-width': '1.3'}));
    } else if (waveKind === 'sin') {
      g.appendChild(elSvg('path', {d: 'M -7 0 Q -3.5 -7 0 0 T 7 0', fill: 'none', stroke: '#fff', 'stroke-width': '1.3'}));
    } else if (waveKind === 'pulse' || waveKind === 'pwl') {
      g.appendChild(elSvg('path', {d: 'M -7 4 L -3 4 L -3 -4 L 3 -4 L 3 4 L 7 4', fill: 'none', stroke: '#fff', 'stroke-width': '1.2'}));
    } else {
      g.appendChild(elSvg('path', {d: 'M -7 -3 L -7 3 M -10 0 L -4 0 M 6 -3 L 6 3', fill: 'none', stroke: '#fff', 'stroke-width': '1.3'}));
    }
  } else {
    // Controlled 2-port output E, G, F, H diamond
    g.appendChild(elSvg('path', {d: 'M -30 0 L -13 0 M 13 0 L 30 0', fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.4'}));
    g.appendChild(elSvg('polygon', {points: '-13,0 0,-11 13,0 0,11', fill: '#070707', stroke: '#fff', 'stroke-width': '1.4'}));
    if ('EG'.includes(kind)) g.appendChild(elSvg('path', {d: 'M -10 20 L -10 13 M 10 20 L 10 13 M -13 13 L 13 13 M -18 17 L -14 17 M -16 15 L -16 19', fill: 'none', stroke: '#888', 'stroke-width': '1.1'}));
  }
}

function drawTransistor(g, el, p) {
  const line = d => g.appendChild(elSvg('path', {d, fill: 'none', stroke: '#fff', 'stroke-width': '1.4'}));
  g.appendChild(elSvg('circle', {cx: 1, cy: 0, r: 18, fill: '#060606', stroke: '#444', 'stroke-width': '1'}));
  if (el.kind === 'Q') {
    line('M -30 0 L -6 0 M -6 -10 L -6 10 M -6 -5 L 10 -14 L 10 -30 M -6 5 L 10 14 L 10 30');
    g.appendChild(elSvg('polygon', {points: p ? '-5,5.5 2,4.5 -1,10.5' : '9,13.5 2,13.5 5,8', fill: '#fff'}));
  } else {
    line(`M -30 0 L ${p && el.kind === 'M' ? -12 : -8} 0 M -8 -10 L -8 10 M -4 -12 L -4 12 M -4 -9 L 10 -9 L 10 -30 M -4 9 L 10 9 L 10 30`);
    if (p && el.kind === 'M') g.appendChild(elSvg('circle', {cx: -10, cy: 0, r: 2, fill: '#000', stroke: '#fff', 'stroke-width': '1.2'}));
    if (el.kind === 'M' && el.nodes[3] !== undefined && el.nodes[3] !== el.nodes[2]) line('M -4 0 L 30 0');
  }
}

const HALO = {'paint-order': 'stroke', stroke: '#000', 'stroke-width': '3', 'stroke-linejoin': 'round'};
const WIRE = {fill: 'none', stroke: '#777', 'stroke-width': '1.2'};
const NEAR = 9;                                           // how close to a pin or a wire counts as on it

export class Schematic {
  // edit(text, electrical): a new netlist; electrical is false when only places changed.
  constructor(box, {edit, toggle, say}) {
    Object.assign(this, {box, edit, toggle, say, text: null, picked: null, undone: [], tool: null, drag: null});
    box.tabIndex = 0; box.style.outline = 'none';
    box.addEventListener('keydown', e => this.#key(e));
    box.addEventListener('pointerdown', e => this.#down(e));
    box.addEventListener('pointermove', e => this.#move(e));
    box.addEventListener('pointerup', e => this.#up(e));
    box.addEventListener('pointercancel', () => { this.drag = null; this.#draw(); });
    box.addEventListener('dblclick', e => { const p = this.#partAt(this.#at(e)); if (p) this.askValue(p.el.name); });
  }

  show(text, deck, op, hidden) {
    if (text !== this.text) { this.undone = []; this.picked = null; }
    Object.assign(this, {text, deck, op, hidden, map: layout(deck, readPlaces(text).places)});
    this.#draw();
  }

  #commit(text, electrical = true) {
    if (text === this.text) return;
    this.undone.push(this.text); this.text = text; this.picked = null;
    this.edit(text, electrical);
  }
  #try(change) { try { this.#commit(...change()); } catch (e) { this.say(e.message); this.#draw(); } }
  undo() { if (!this.undone.length) { this.say('nothing to undo'); return; } this.text = this.undone.pop(); this.picked = null; this.edit(this.text, true); }

  // Places are written with every edit, so that the rest of the drawing stays where it is.
  #keep(text) { return writePlaces(text, this.map.places); }

  add(kind, at = null) {
    this.#try(() => {
      const {text, name} = addPart(this.text, kind), el = {kind, name, nodes: kind === 'Q' ? ['a', 'b', 'c'] : ['a', 'b']}, [x0, y0, x1] = this.map.box;
      const spot = {...(at ?? {x: (x0 + x1) / 2, y: y0 - 50}), r: kind === 'Q' ? 0 : 90, m: false};
      return [writePlaces(text, {...this.map.places, [name]: settle(el, spot, this.map.parts.map(p => p.box))})];
    });
  }
  #place(name, change) {
    const part = this.map.parts.find(p => p.el.name === name), others = this.map.parts.filter(p => p !== part).map(p => p.box);
    const at = settle(part.el, {...part.at, ...change(part.at)}, others);
    this.#commit(writePlaces(this.text, {...this.map.places, [name]: at}), false);
    this.picked = {part: name}; this.#draw();
  }
  rotate() { if (this.picked?.part) this.#place(this.picked.part, at => ({r: (at.r + 90) % 360})); else this.say('select a part first'); }
  flip() { if (this.picked?.part) this.#place(this.picked.part, at => ({m: !at.m})); else this.say('select a part first'); }
  remove() {
    const p = this.picked;
    if (!p) { this.say('select a part, a wire or a pin first'); return; }
    this.#try(() => {
      if (p.part) return [removePart(this.#keep(this.text), p.part)];
      if (p.pin) return [this.#keep(detach(this.text, [[p.pin.el.name, p.pin.i]]))];
      const [a, b] = p.wire.sides, side = a.length <= b.length ? a : b;
      return [this.#keep(detach(this.text, side.map(q => [q.el.name, q.i])))];
    });
  }
  ground() { this.tool = this.tool ? null : '0'; this.say(this.tool ? 'click a pin to ground it' : ''); }

  askValue(name) {
    this.box.querySelector('input')?.remove();
    const part = this.map.parts.find(p => p.el.name === name), at = new DOMPoint(part.at.x, part.at.y).matrixTransform(this.svg.getScreenCTM()), home = this.box.getBoundingClientRect(), input = document.createElement('input');
    input.value = valueOf(this.text, name); input.ariaLabel = `value of ${name}`; input.spellcheck = false;
    const wide = Math.min(home.width - 8, Math.max(90, 7.5 * input.value.length + 24));
    input.style.cssText = `position:absolute;width:${wide}px;left:${Math.max(4, Math.min(home.width - wide - 4, at.x - home.x - wide / 2))}px;top:${at.y - home.y - 11}px;background:#111;color:#fff;border:1px solid #fff;font:inherit;padding:2px 6px`;
    let done = false;
    const close = keep => { if (done) return; done = true; const v = input.value.trim(); input.remove(); this.box.focus({preventScroll: true}); if (keep) this.#try(() => [setValue(this.text, name, v)]); };
    input.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') close(true); else if (e.key === 'Escape') close(false); };
    for (const k of ['pointerdown', 'pointerup', 'dblclick']) input.addEventListener(k, e => e.stopPropagation());
    input.onblur = () => close(true);
    this.box.append(input); input.focus(); input.select();
  }

  #at(e) { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(this.svg.getScreenCTM().inverse()); return [p.x, p.y]; }
  // On screen, so a small drawing can still be hit.
  #near() { return Math.max(NEAR, 7 / this.svg.getScreenCTM().a); }
  #pinAt([x, y]) {
    const far = p => Math.hypot(p.x - x, p.y - y), best = this.map.pins.reduce((a, p) => (!a || far(p) < far(a) ? p : a), null);
    return best && far(best) <= this.#near() ? best : null;
  }
  #partAt([x, y]) { return this.map.parts.find(({box: [a, b, c, d]}) => x >= a - 2 && x <= c + 2 && y >= b - 2 && y <= d + 2); }
  #wireAt([x, y]) {
    for (const [net, ways] of this.map.nets) for (const [a, b, c, d] of runs(ways).runs) if (Math.hypot(Math.max(a - x, 0, x - c), Math.max(b - y, 0, y - d)) <= this.#near() * 0.7) return net;
    return null;
  }
  // A ground or rail symbol stands for its net.
  #symbolAt([x, y]) { return this.map.tags.find(p => Math.hypot(p.x + 12 * p.out[0] - x, p.y + 12 * p.out[1] - y) <= NEAR)?.net ?? null; }

  #down(e) {
    if (e.button || !this.svg) return;
    if (e.target.closest?.('[data-net]') || e.target.tagName === 'INPUT') return;
    e.preventDefault(); this.box.focus({preventScroll: true}); this.box.querySelector('input')?.blur();
    const at = this.#at(e), pin = this.#pinAt(at), part = !pin && this.#partAt(at);
    if (this.tool) { this.tool = null; if (pin) this.#try(() => [this.#keep(connect(this.text, pin.net, '0'))]); this.say(''); return; }
    this.box.setPointerCapture(e.pointerId);
    this.drag = pin ? {pin, from: at, at} : part ? {part, from: at, at} : {from: at, at, wire: this.#wireAt(at)};
  }
  #move(e) {
    if (!this.svg) return;
    const at = this.#at(e), d = this.drag;
    if (!d) { this.#hint(at); return; }
    if (!d.moved && Math.hypot(at[0] - d.from[0], at[1] - d.from[1]) < 4) return;
    d.moved = true; d.at = at;
    if (d.part) {
      const {el, at: was} = d.part;
      d.to = {...was, x: GRID * Math.round((was.x + at[0] - d.from[0]) / GRID), y: GRID * Math.round((was.y + at[1] - d.from[1]) / GRID)};
      this.svg.querySelector(`[data-part="${CSS.escape(el.name)}"]`)?.setAttribute('transform', this.#pose(d.to));
    } else if (d.pin) {
      const {x, y, out} = d.pin, [X, Y] = at.map(v => GRID * Math.round(v / GRID));
      this.band.setAttribute('d', out[0] ? `M ${x} ${y} H ${X} V ${Y}` : `M ${x} ${y} V ${Y} H ${X}`);
    }
  }
  #up(e) {
    const d = this.drag;
    this.drag = null;
    if (!d) return;
    if (this.box.hasPointerCapture(e.pointerId)) this.box.releasePointerCapture(e.pointerId);
    if (!d.moved) {
      this.picked = d.pin ? {pin: d.pin} : d.part ? {part: d.part.el.name} : d.wire ? {wire: {net: d.wire, ...stretch(this.map, d.wire, ...d.at)}} : null;
      this.#draw();
    } else if (d.part) this.#place(d.part.el.name, () => ({x: d.to.x, y: d.to.y}));
    else if (d.pin) {
      const net = this.#pinAt(d.at)?.net ?? this.#symbolAt(d.at) ?? this.#wireAt(d.at);
      this.band.setAttribute('d', '');
      if (net === null) this.say('a wire ends on a pin, a wire, or a ground or supply symbol');
      else if (net === d.pin.net) this.say('already connected');
      else this.#try(() => [this.#keep(connect(this.text, d.pin.net, net))]);
    }
  }
  #key(e) {
    if (e.target.tagName === 'INPUT') return;
    const plain = !e.metaKey && !e.ctrlKey && !e.altKey, k = e.key.toLowerCase();
    const act = (e.metaKey || e.ctrlKey) && k === 'z' && !e.shiftKey ? () => this.undo() : !plain ? null : {delete: () => this.remove(), backspace: () => this.remove(), r: () => this.rotate(), f: () => this.flip(), g: () => this.ground(),
      enter: this.picked?.part && (() => this.askValue(this.picked.part)), escape: () => { this.picked = this.tool = this.drag = null; this.#draw(); }}[k];
    if (act) { e.preventDefault(); act(); }
  }

  #hint(at) {
    const pin = this.#pinAt(at), part = this.#partAt(at), wire = !part && this.#wireAt(at);
    this.box.style.cursor = pin ? 'crosshair' : part ? 'grab' : wire ? 'pointer' : '';
    const say = pin ? `${pin.el.name.toUpperCase()} pin ${pin.i + 1}, net ${pin.net} · drag to another pin or wire to connect` : part ? this.#describe(part.el) : wire ? `net ${wire} · click, then DELETE to cut here` : '';
    if (say !== this.said) this.say(this.said = say);
  }
  #describe(el) {
    const d = this.op?.devices?.[el.name] ?? {}, show = {v: 'V', vgs: 'V', vds: 'V', vbe: 'V', vce: 'V', i: 'A', gm: 'S'};
    let msg = `${el.name.toUpperCase()} ${valueOf(this.text, el.name)}`;
    for (const [k, unit] of Object.entries(show)) if (d[k] !== undefined) msg += ` · ${k.length > 1 ? k : k.toUpperCase()}=${fmtShort(d[k], unit)}`;
    if (d.p !== undefined) msg += ` · P=${fmtShort(Math.abs(d.p), 'W')}`;
    return `${msg} · double-click to edit`;
  }

  #pose({x, y, r, m}) { return `translate(${x},${y}) rotate(${r})${m ? ' scale(1,-1)' : ''}`; }

  #draw() {
    const {map, deck, box} = this, [x0, y0, right, y1] = map.box, x1 = right + 40, w = Math.max(440, x1 - x0 + 110), h = Math.max(240, y1 - y0 + 110);
    this.svg?.remove();
    const svg = this.svg = elSvg('svg', {viewBox: `${(x0 + x1 - w) / 2} ${(y0 + y1 - h) / 2} ${w} ${h}`, width: '100%', height: '100%'});
    svg.style.cssText = 'display:block;background:#000;user-select:none;touch-action:none;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    const wires = elSvg('g'), parts = elSvg('g'), labels = elSvg('g'), pick = this.picked;
    svg.append(wires, parts, labels, this.band = elSvg('path', {...WIRE, stroke: '#fff', 'stroke-dasharray': '4 3'}));
    box.prepend(svg);

    const coupled = new Set((deck.topElements ?? deck.elements).filter(e => e.kind === 'K').flatMap(e => [e.ref, e.ref2]));
    const busy = map.parts.map(p => p.box), free = b => busy.every(q => b[2] <= q[0] || q[2] <= b[0] || b[3] <= q[1] || q[3] <= b[1]);
    const label = (x, y, text, anchor, more = {}) => { const t = elSvg('text', {x, y, fill: '#aaa', 'font-size': '9.5', 'text-anchor': anchor, ...HALO, ...more}, text); labels.append(t); const wide = 5.8 * text.length, a = anchor === 'middle' ? x - wide / 2 : anchor === 'end' ? x - wide : x; busy.push([a, y - 9, a + wide, y + 2]); return t; };

    for (const {el, at, box: [a, b, c, d]} of map.parts) {
      const type = deck.models[el.model]?.type ?? '', on = pick?.part === el.name, g = elSvg('g', {transform: this.#pose(at), 'data-part': el.name});
      if (on) wires.append(elSvg('rect', {x: a - 5, y: b - 5, width: c - a + 10, height: d - b + 10, fill: '#101010', stroke: '#fff', 'stroke-width': '0.8', 'stroke-dasharray': '3 3'}));
      if ('MQJ'.includes(el.kind)) drawTransistor(g, el, type.startsWith('p'));
      else if (el.kind === 'X') {
        const amp = /opamp|amp|comp/i.test(el.model) && el.nodes.length === 3, H = (d - b) / 2;
        g.append(elSvg(amp ? 'polygon' : 'rect', {...(amp ? {points: `-26,${-H - 4} -26,${H + 4} 26,0`} : {x: -26, y: -H, width: 52, height: 2 * H}), fill: '#080808', stroke: '#fff', 'stroke-width': '1.4'}));
        for (const p of map.pins) if (p.el === el) { const s = p.i < Math.ceil(el.nodes.length / 2) ? -1 : 1; wires.append(elSvg('path', {...WIRE, d: `M ${p.x} ${p.y} L ${p.x - 14 * p.out[0]} ${p.y - 14 * p.out[1]}`, 'data-side': s})); }
      } else drawTwoTermSymbol(g, el.kind, el.kind === 'D' && (deck.models[el.model]?.params?.bv ?? 0) > 0, el.kind === 'L' && coupled.has(el.name), el.wave?.kind || (el.acMag ? 'sin' : 'dc'));
      parts.append(g);
      const value = 'RCLEGFH'.includes(el.kind) ? ` ${fmtShort(el.val) || '0'}` : 'VI'.includes(el.kind) && !el.wave ? ` ${fmtShort(el.val, el.kind === 'V' ? 'V' : 'A')}` : '', name = el.name.toUpperCase() + value;
      if (el.kind === 'X') label(at.x - 4, at.y + 3, name, 'middle', {fill: '#fff', stroke: 'none'});
      else if ('MQJ'.includes(el.kind)) label(c + 4, at.y - 9, name, 'start');
      else if (at.r % 180) label(c + 5, at.y + 3, name, 'start');
      else label(at.x, b - 4, name, 'middle');
    }

    for (const p of map.tags) {
      const {x, y, out: [u, v]} = p, turned = `translate(${x},${y}) rotate(${(Math.atan2(-u, v) * 180) / Math.PI})`;
      if (p.net === '0') wires.append(elSvg('path', {...WIRE, transform: turned, stroke: '#888', d: 'M 0 0 V 6 M -9 6 H 9 M -5.5 10 H 5.5 M -2 14 H 2'}));
      else {
        wires.append(elSvg('path', {...WIRE, transform: turned, stroke: '#bbb', d: map.rails.has(p.net) ? 'M 0 0 V 6 M -10 6 H 10' : 'M 0 0 V 8'}));
        label(x + 14 * u, y + (v ? (v < 0 ? -10 : 18) : 3), p.net.toUpperCase(), u ? (u < 0 ? 'end' : 'start') : 'middle', {fill: '#bbb'});
      }
    }

    for (const [net, ways] of map.nets) {
      const {runs: lines, dots} = runs(ways);
      for (const [a, b, c, d] of lines) wires.append(elSvg('path', {...WIRE, d: `M ${a} ${b} L ${c} ${d}`}));
      for (const [x, y] of dots) wires.append(elSvg('circle', {cx: x, cy: y, r: 2.4, fill: '#bbb'}));
      this.#pill(net, lines, busy, free, labels);
    }
    if (pick?.wire) for (const [a, b, c, d] of pick.wire.steps) wires.append(elSvg('path', {...WIRE, stroke: '#fff', 'stroke-width': '2.6', d: `M ${a} ${b} L ${c} ${d}`}));
    for (const p of map.pins) {
      const on = pick?.pin && pick.pin.el.name === p.el.name && pick.pin.i === p.i;
      parts.append(elSvg('circle', {cx: p.x, cy: p.y, r: on ? 4 : 1.8, fill: on ? '#fff' : '#999', 'data-pin': `${p.el.name} ${p.i}`}));
    }
  }

  // A net's name and voltage, on the longest wire with room for it. Clicking it shows or hides the trace.
  #pill(net, lines, busy, free, into) {
    const sig = `v(${net})`, off = this.hidden.has(sig), v = this.op?.values?.[sig], text = Number.isFinite(v) ? `${net} · ${fmtShort(v, 'V')}` : net, w = Math.max(30, 6 * text.length + 10);
    const pin = this.map.pins.find(p => p.net === net), spots = [];
    for (const [a, b, c, d] of [...lines].sort((p, q) => q[2] - q[0] + q[3] - q[1] - (p[2] - p[0] + p[3] - p[1]))) {
      const x = (a + c) / 2, y = (b + d) / 2;
      if (b === d) for (const s of [0, -20, 20, -40, 40]) spots.push([x + s, y - 11], [x + s, y + 11]);
      else for (const s of [0, -15, 15, -30, 30]) spots.push([x + w / 2 + 4, y + s], [x - w / 2 - 4, y + s]);
    }
    spots.push([pin.x + pin.out[0] * (w / 2 + 4), pin.y + 14 * pin.out[1]]);
    const at = ([x, y]) => [x - w / 2, y - 7.5, x + w / 2, y + 7.5], [x, y] = spots.find(s => free(at(s))) ?? spots[0];
    busy.push(at([x, y]));
    const g = elSvg('g', {'data-net': net}), rect = elSvg('rect', {x: x - w / 2, y: y - 7.5, width: w, height: 15, rx: 2, fill: off ? '#050505' : '#111', stroke: off ? '#222' : '#555', 'stroke-width': '1'});
    g.style.cursor = 'pointer';
    g.append(rect, elSvg('text', {x, y: y + 3.2, fill: off ? '#666' : '#f4f4f5', 'font-size': '9.5', 'text-anchor': 'middle'}, text));
    g.addEventListener('click', () => this.toggle(sig));
    g.addEventListener('mouseenter', () => { rect.setAttribute('stroke', '#fff'); this.say(this.said = `Node ${net}: DC = ${Number.isFinite(v) ? `${v.toFixed(5)} V` : '—'} (click to toggle trace)`); });
    g.addEventListener('mouseleave', () => rect.setAttribute('stroke', off ? '#222' : '#555'));
    into.append(g);
  }
}
