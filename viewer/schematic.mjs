// The schematic: draws an accessible, interactive SVG/DOM circuit from the netlist (layout.mjs) with
// point-to-probe hover inspection, click-to-probe oscilloscope routing, and direct netlist editing (deckedit.mjs).
import {GRID, boxAt, layout, runs, settle, stretch} from './layout.mjs';
import {addPart, connect, detach, readPlaces, removePart, setValue, valueOf, writePlaces} from './deckedit.mjs';

const SVG_NS = 'http://www.w3.org/2000/svg';

const KIND_NAMES = {
  R: 'Resistor',
  C: 'Capacitor',
  L: 'Inductor',
  D: 'Diode',
  V: 'Voltage source',
  I: 'Current source',
  Q: 'Bipolar junction transistor',
  M: 'MOSFET transistor',
  J: 'JFET transistor',
  E: 'Voltage-controlled voltage source',
  G: 'Voltage-controlled current source',
  F: 'Current-controlled current source',
  H: 'Current-controlled voltage source',
  B: 'Expression source',
  S: 'Switch',
  X: 'Subcircuit instance',
};

const PIN_ROLES = {
  D: ['anode', 'cathode'],
  Q: ['collector', 'base', 'emitter'],
  M: ['drain', 'gate', 'source', 'bulk'],
  J: ['drain', 'gate', 'source'],
  V: ['positive', 'negative'],
  I: ['positive', 'negative'],
};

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

// Any text from a deck that goes into innerHTML: a link can carry the deck, so its names are never markup.
export function escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
}

function drawTwoTermSymbol(g, kind, isZener, isCoupled, waveKind, fourPins = false) {
  // Hit rect so hovering anywhere on the component body triggers instant inspection & probing
  g.appendChild(elSvg('rect', {x: -30, y: -14, width: 60, height: 28, fill: 'transparent'}));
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
  } else if (kind === 'S') {
    g.appendChild(elSvg('path', {d: 'M -30 0 L -11 0 L 9 -9 M 11 0 L 30 0', fill: 'none', stroke: '#e5e5e5', 'stroke-width': '1.4'}));
    for (const cx of [-11, 11]) g.appendChild(elSvg('circle', {cx, cy: 0, r: 2, fill: '#000', stroke: '#fff', 'stroke-width': '1.2'}));
    if (fourPins) g.appendChild(elSvg('path', {d: 'M -10 20 L -10 13 M 10 20 L 10 13 M -13 13 L 13 13', fill: 'none', stroke: '#888', 'stroke-width': '1.1'}));
  } else {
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
const WIRE = {fill: 'none', stroke: '#777', 'stroke-width': '1.25'};
const NEAR = 9; // pin capture radius (kept <= 9 so wire clicks 10 units from a pin select the wire)

export class Schematic {
  // edit(text, electrical): a new netlist; electrical is false when only places changed.
  // hover(target): optional live point-to-probe callback as pointer/focus moves across wires, pins, and components.
  // probe(target, {additive}): optional click/activate callback to lock probes onto the oscilloscope.
  constructor(box, {edit, toggle, say, hover = null, probe = null}) {
    Object.assign(this, {
      box, edit, toggle, say, hover, probe,
      text: null, picked: null, undone: [], tool: null, drag: null,
      hoveredNet: null, hoveredPart: null, stats: null,
    });
    box.tabIndex = 0;
    box.style.outline = 'none';
    if (!box.getAttribute('role')) box.setAttribute('role', 'region');
    if (!box.getAttribute('aria-label')) box.setAttribute('aria-label', 'Interactive circuit schematic');

    // Screen-reader polite status announcer + floating hover/focus telemetry popover
    this.liveRegion = document.createElement('div');
    this.liveRegion.setAttribute('role', 'status');
    this.liveRegion.setAttribute('aria-live', 'polite');
    this.liveRegion.setAttribute('aria-atomic', 'true');
    this.liveRegion.style.cssText = 'position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0;padding:0';

    this.tip = document.createElement('div');
    this.tip.id = 'schem-inspector-tip';
    this.tip.className = 'schem-tip';
    this.tip.setAttribute('role', 'tooltip');
    this.tip.setAttribute('aria-hidden', 'true');
    this.tip.style.cssText = [
      'position:absolute;display:none;pointer-events:none;z-index:20;max-width:270px',
      'background:rgba(8,8,10,0.95);border:1px solid #52525b;border-radius:4px',
      'padding:6px 9px;color:#e4e4e7;font:10.5px/1.42 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace',
      'box-shadow:0 8px 24px rgba(0,0,0,0.82);backdrop-filter:blur(6px)',
    ].join(';');
    box.append(this.liveRegion, this.tip);

    box.addEventListener('keydown', e => this.#key(e));
    box.addEventListener('pointerdown', e => this.#down(e));
    box.addEventListener('pointermove', e => this.#move(e));
    box.addEventListener('pointerup', e => this.#up(e));
    box.addEventListener('pointerleave', () => { if (!this.drag) this.#clearHover(); });
    box.addEventListener('pointercancel', () => { this.drag = null; this.#clearHover(); this.#draw(); });
    box.addEventListener('dblclick', e => { const p = this.#partAt(this.#at(e)); if (p) this.askValue(p.el.name); });
  }

  show(text, deck, op, hidden, stats = null) {
    if (text !== this.text) { this.undone = []; this.picked = null; }
    Object.assign(this, {text, deck, op, hidden, stats, map: layout(deck, readPlaces(text).places)});
    this.#draw();
  }

  #announce(msg) {
    if (msg && this.liveRegion && this.liveRegion.textContent !== msg) this.liveRegion.textContent = msg;
  }

  #commit(text, electrical = true) {
    if (text === this.text) return;
    this.undone.push(this.text); this.text = text; this.picked = null;
    this.edit(text, electrical);
  }
  #try(change) { try { this.#commit(...change()); } catch (e) { this.say(e.message); this.#announce(e.message); this.#draw(); } }
  undo() { if (!this.undone.length) { this.say('nothing to undo'); return; } this.text = this.undone.pop(); this.picked = null; this.edit(this.text, true); }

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
    this.#hideTip();
    this.box.querySelector('input')?.remove();
    const part = this.map.parts.find(p => p.el.name === name), at = new DOMPoint(part.at.x, part.at.y).matrixTransform(this.svg.getScreenCTM()), home = this.box.getBoundingClientRect(), input = document.createElement('input');
    input.value = valueOf(this.text, name); input.ariaLabel = `Edit value of ${name.toUpperCase()}`; input.spellcheck = false;
    const wide = Math.min(home.width - 8, Math.max(96, 7.5 * input.value.length + 24));
    input.style.cssText = `position:absolute;z-index:25;width:${wide}px;left:${Math.max(4, Math.min(home.width - wide - 4, at.x - home.x - wide / 2))}px;top:${at.y - home.y - 12}px;background:#111;color:#fff;border:1px solid #fff;border-radius:3px;font:inherit;padding:2px 6px`;
    let done = false;
    const close = keep => { if (done) return; done = true; const v = input.value.trim(); input.remove(); this.box.focus({preventScroll: true}); if (keep) this.#try(() => [setValue(this.text, name, v)]); };
    input.onkeydown = e => { e.stopPropagation(); if (e.key === 'Enter') close(true); else if (e.key === 'Escape') close(false); };
    for (const k of ['pointerdown', 'pointerup', 'dblclick']) input.addEventListener(k, e => e.stopPropagation());
    input.onblur = () => close(true);
    this.box.append(input); input.focus(); input.select();
  }

  #at(e) { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(this.svg.getScreenCTM().inverse()); return [p.x, p.y]; }
  #near() { return Math.max(NEAR, 7 / this.svg.getScreenCTM().a); }
  #pinAt([x, y]) {
    const far = p => Math.hypot(p.x - x, p.y - y), best = this.map.pins.reduce((a, p) => (!a || far(p) < far(a) ? p : a), null);
    return best && far(best) <= this.#near() ? best : null;
  }
  #partAt([x, y]) { return this.map.parts.find(({box: [a, b, c, d]}) => x >= a - 2 && x <= c + 2 && y >= b - 2 && y <= d + 2); }
  #wireAt([x, y]) {
    for (const [net, ways] of this.map.nets) for (const [a, b, c, d] of runs(ways).runs) if (Math.hypot(Math.max(a - x, 0, x - c), Math.max(b - y, 0, y - d)) <= this.#near() * 0.95) return net;
    return null;
  }
  #symbolAt([x, y]) { return this.map.tags.find(p => Math.hypot(p.x + 12 * p.out[0] - x, p.y + 12 * p.out[1] - y) <= NEAR)?.net ?? null; }

  #partProbeTarget(el) {
    const nonGnd = (el.nodes || []).filter(n => n && n !== '0');
    const primaryNet = ('QMJ'.includes(el.kind) ? el.nodes[0] : nonGnd[nonGnd.length - 1]) || nonGnd[0] || null;
    const diffNets = el.nodes?.length === 2 && el.nodes[0] !== el.nodes[1] ? [el.nodes[0], el.nodes[1]] : null;
    return {
      kind: 'part',
      name: el.name,
      el,
      nets: nonGnd,
      primaryNet: primaryNet && primaryNet !== '0' ? primaryNet : null,
      diffNets,
    };
  }

  #down(e) {
    if (e.button || !this.svg) return;
    if (e.target.closest?.('[data-net]') || e.target.tagName === 'INPUT') return;
    e.preventDefault(); this.box.focus({preventScroll: true}); this.box.querySelector('input')?.blur();
    const at = this.#at(e), pin = this.#pinAt(at), part = !pin && this.#partAt(at);
    if (this.tool) { this.tool = null; if (pin) this.#try(() => [this.#keep(connect(this.text, pin.net, '0'))]); this.say(''); return; }
    this.box.setPointerCapture(e.pointerId);
    const wire = !pin && !part ? this.#wireAt(at) : null;
    const rail = !pin && !part && !wire ? this.#symbolAt(at) : null;
    this.drag = pin ? {pin, from: at, at} : part ? {part, from: at, at} : {from: at, at, wire, rail};
  }

  #move(e) {
    if (!this.svg) return;
    const at = this.#at(e), d = this.drag;
    if (!d) { this.#hint(at, e); return; }
    if (!d.moved && Math.hypot(at[0] - d.from[0], at[1] - d.from[1]) < 4) return;
    d.moved = true; d.at = at;
    this.#hideTip();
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
      // Direct click-to-probe on any wire, pin, rail, or component!
      if (this.probe) {
        const net = d.wire ?? (d.pin ? d.pin.net : d.rail);
        if (net && net !== '0') {
          this.probe({kind: 'net', net, sig: `v(${net})`}, {additive: e.shiftKey});
          this.#announce(`Probed node ${net}`);
        } else if (d.part) {
          const pt = this.#partProbeTarget(d.part.el);
          if (pt.primaryNet) {
            this.probe(pt, {additive: e.shiftKey});
            this.#announce(`Selected ${d.part.el.name.toUpperCase()}, probing ${pt.primaryNet}`);
          }
        }
      }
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
    // Allow Enter/Space on a keyboard-focused SVG node/pin/component to probe or edit directly
    const focused = e.target !== this.box ? e.target : null;
    if (focused && (e.key === 'Enter' || e.key === ' ')) {
      const fNet = focused.getAttribute?.('data-net') || focused.getAttribute?.('data-wire-net');
      const fPart = focused.getAttribute?.('data-part');
      const fPin = focused.getAttribute?.('data-pin');
      if (fNet) {
        e.preventDefault();
        if (e.shiftKey && this.probe) this.probe({kind: 'net', net: fNet, sig: `v(${fNet})`}, {additive: true});
        else if (focused.hasAttribute('data-net')) this.toggle(`v(${fNet})`);
        else if (this.probe) this.probe({kind: 'net', net: fNet, sig: `v(${fNet})`}, {additive: false});
        else this.toggle(`v(${fNet})`);
        this.#announce(`Probed node ${fNet}`);
        return;
      }
      if (fPin) {
        e.preventDefault();
        const [pName, pIdx] = fPin.split(' ');
        const pinObj = this.map?.pins.find(p => p.el.name === pName && p.i === Number(pIdx));
        if (pinObj && pinObj.net !== '0') {
          if (this.probe) this.probe({kind: 'net', net: pinObj.net, sig: `v(${pinObj.net})`}, {additive: e.shiftKey});
          else this.toggle(`v(${pinObj.net})`);
          this.#announce(`Probed ${pName.toUpperCase()} pin ${Number(pIdx) + 1} on node ${pinObj.net}`);
        }
        return;
      }
      if (fPart) {
        e.preventDefault();
        this.picked = {part: fPart};
        if (e.key === 'Enter') this.askValue(fPart);
        else {
          const partObj = this.map?.parts.find(p => p.el.name === fPart);
          if (partObj && this.probe) this.probe(this.#partProbeTarget(partObj.el), {additive: e.shiftKey});
        }
        return;
      }
    }
    const plain = !e.metaKey && !e.ctrlKey && !e.altKey, k = e.key.toLowerCase();
    const act = (e.metaKey || e.ctrlKey) && k === 'z' && !e.shiftKey ? () => this.undo() : !plain ? null : {
      delete: () => this.remove(), backspace: () => this.remove(), r: () => this.rotate(), f: () => this.flip(), g: () => this.ground(),
      enter: this.picked?.part && (() => this.askValue(this.picked.part)),
      escape: () => { this.picked = this.tool = this.drag = null; this.#clearHover(); this.#draw(); },
    }[k];
    if (act) { e.preventDefault(); act(); }
  }

  #clearHover() {
    if (!this.hoveredNet && !this.hoveredPart) { this.#hideTip(); return; }
    this.hoveredNet = null;
    this.hoveredPart = null;
    this.#applyHoverHighlight();
    this.#hideTip();
    this.hover?.(null);
  }

  #hideTip() {
    if (this.tip) {
      this.tip.style.display = 'none';
      this.tip.setAttribute('aria-hidden', 'true');
    }
  }

  #showTipAtSvgPoint(svgX, svgY, html) {
    if (!this.tip || !this.svg) return;
    this.tip.innerHTML = html;
    this.tip.style.display = 'block';
    this.tip.setAttribute('aria-hidden', 'false');
    const ctm = this.svg.getScreenCTM();
    if (!ctm) return;
    const pt = new DOMPoint(svgX, svgY).matrixTransform(ctm);
    const home = this.box.getBoundingClientRect();
    const tw = this.tip.offsetWidth || 210, th = this.tip.offsetHeight || 68;
    let lx = pt.x - home.left + 14;
    let ly = pt.y - home.top - th - 10;
    if (lx + tw > home.width - 6) lx = Math.max(6, pt.x - home.left - tw - 12);
    if (ly < 6) ly = Math.min(home.height - th - 6, pt.y - home.top + 16);
    this.tip.style.left = `${Math.round(lx)}px`;
    this.tip.style.top = `${Math.round(ly)}px`;
  }

  #applyHoverHighlight() {
    if (!this.svg) return;
    const hNet = this.hoveredNet;
    const hPart = this.hoveredPart;
    this.svg.querySelectorAll('[data-wire-vis]').forEach(p => {
      const match = hNet && p.getAttribute('data-wire-vis') === hNet;
      p.setAttribute('stroke', match ? '#ffffff' : '#777');
      p.setAttribute('stroke-width', match ? '2.35' : '1.25');
    });
    this.svg.querySelectorAll('[data-net-rect]').forEach(r => {
      const net = r.getAttribute('data-net-rect');
      const off = this.hidden?.has(`v(${net})`);
      const match = hNet === net;
      r.setAttribute('stroke', match ? '#ffffff' : (off ? '#222' : '#555'));
      r.setAttribute('stroke-width', match ? '1.6' : '1');
    });
    this.svg.querySelectorAll('[data-part]').forEach(g => {
      const match = hPart === g.getAttribute('data-part');
      g.style.filter = match ? 'drop-shadow(0 0 5px rgba(255,255,255,0.55))' : '';
    });
  }

  #netPopoverHtml(net, pinCtx = null) {
    if (net === '0') {
      return `<div style="color:#fff;font-weight:700">⏚ GROUND (NODE 0)</div><div style="color:#a1a1aa">Reference potential · 0.000 V</div>`;
    }
    const sig = `v(${net})`;
    const dcV = this.op?.values?.[sig];
    const st = this.stats?.[sig];
    const connPins = (this.map?.pins || []).filter(p => p.net === net).map(p => {
      const role = PIN_ROLES[p.el.kind]?.[p.i];
      return `${p.el.name.toUpperCase()}.${role ? role[0] : p.i + 1}`;
    });
    const head = pinCtx
      ? `${escHtml(pinCtx.el.name.toUpperCase())} pin ${pinCtx.i + 1}${PIN_ROLES[pinCtx.el.kind]?.[pinCtx.i] ? ` (${PIN_ROLES[pinCtx.el.kind][pinCtx.i]})` : ''} → <span style="color:#fff">${escHtml(net)}</span>`
      : `PROBE NODE <span style="color:#fff">${escHtml(sig)}</span>`;
    const rows = [];
    if (Number.isFinite(dcV)) rows.push(`DC <b style="color:#fff">${fmtShort(dcV, 'V')}</b>`);
    if (st?.vpp !== undefined) rows.push(`Vpp <b style="color:#fff">${fmtShort(st.vpp, 'V')}</b> · [${fmtShort(st.min, 'V')}, ${fmtShort(st.max, 'V')}]`);
    else if (st?.peakDb !== undefined) rows.push(`Peak <b style="color:#fff">${st.peakDb.toFixed(1)} dB</b> @ ${fmtShort(st.fPeak, 'Hz')}`);
    return [
      `<div style="color:#a1a1aa;font-weight:700;margin-bottom:2px">${head}</div>`,
      rows.length ? `<div style="color:#d4d4d8">${rows.join(' · ')}</div>` : '',
      connPins.length ? `<div style="color:#71717a;font-size:9.8px;margin-top:2px">Nets: ${escHtml(connPins.slice(0, 6).join(' · '))}</div>` : '',
      `<div style="color:#888;font-size:9.5px;margin-top:3px;border-top:1px solid #222;padding-top:2px">Click to probe · Shift+Click +channel</div>`,
    ].join('');
  }

  #partPopoverHtml(el) {
    const type = this.deck?.models?.[el.model]?.type ?? '';
    const isZener = el.kind === 'D' && (this.deck?.models?.[el.model]?.params?.bv ?? 0) > 0;
    const kindLbl = isZener ? 'Zener diode' : (type ? `${type.toUpperCase()} ${KIND_NAMES[el.kind] || el.kind}` : (KIND_NAMES[el.kind] || el.kind));
    const valStr = valueOf(this.text, el.name);
    const d = this.op?.devices?.[el.name] ?? {};
    const pinTerms = (el.nodes || []).map((n, i) => {
      const role = PIN_ROLES[el.kind]?.[i];
      const nv = n === '0' ? 0 : this.op?.values?.[`v(${n})`];
      return `${role ? role[0].toUpperCase() + ':' : ''}${n}${Number.isFinite(nv) ? `(${fmtShort(nv, 'V')})` : ''}`;
    });
    const metrics = [];
    if (el.nodes?.length === 2 && this.op?.values) {
      const va = el.nodes[0] === '0' ? 0 : this.op.values[`v(${el.nodes[0]})`];
      const vb = el.nodes[1] === '0' ? 0 : this.op.values[`v(${el.nodes[1]})`];
      if (Number.isFinite(va) && Number.isFinite(vb)) metrics.push(`ΔV=<b style="color:#fff">${fmtShort(va - vb, 'V')}</b>`);
    }
    for (const [k, unit] of Object.entries({i: 'A', vgs: 'V', vds: 'V', vbe: 'V', vce: 'V', gm: 'S', gd: 'S'})) {
      if (d[k] !== undefined) metrics.push(`${k.length > 1 ? k : k.toUpperCase()}=<b style="color:#fff">${fmtShort(d[k], unit)}</b>`);
    }
    if (d.p !== undefined) metrics.push(`P=<b style="color:#fff">${fmtShort(Math.abs(d.p), 'W')}</b>`);
    return [
      `<div style="display:flex;justify-content:space-between;gap:8px;margin-bottom:2px"><b style="color:#fff">${escHtml(el.name.toUpperCase())} · ${escHtml(kindLbl)}</b><span style="color:#a1a1aa">${escHtml(valStr)}</span></div>`,
      pinTerms.length ? `<div style="color:#a1a1aa;font-size:10px">${escHtml(pinTerms.join('  '))}</div>` : '',
      metrics.length ? `<div style="color:#d4d4d8;margin-top:2px">${metrics.join(' · ')}</div>` : '',
      `<div style="color:#888;font-size:9.5px;margin-top:3px;border-top:1px solid #222;padding-top:2px">Click: probe · Dbl-click: edit · R/F: orient</div>`,
    ].join('');
  }

  #partAriaLabel(el) {
    const type = this.deck?.models?.[el.model]?.type ?? '';
    const isZener = el.kind === 'D' && (this.deck?.models?.[el.model]?.params?.bv ?? 0) > 0;
    const kindLbl = isZener ? 'Zener diode' : (type ? `${type.toUpperCase()} ${KIND_NAMES[el.kind] || el.kind}` : (KIND_NAMES[el.kind] || el.kind));
    const valStr = valueOf(this.text, el.name);
    const d = this.op?.devices?.[el.name] ?? {};
    const parts = [`${kindLbl} ${el.name.toUpperCase()}`, valStr ? `value ${valStr}` : '', `nodes ${(el.nodes || []).join(', ')}`];
    if (d.i !== undefined) parts.push(`current ${fmtShort(d.i, 'A')}`);
    if (d.p !== undefined) parts.push(`power ${fmtShort(Math.abs(d.p), 'W')}`);
    if (d.gm !== undefined) parts.push(`gm ${fmtShort(d.gm, 'S')}`);
    parts.push('Space to probe on oscilloscope, Enter to edit value');
    return parts.filter(Boolean).join(', ');
  }

  #netAriaLabel(net) {
    if (net === '0') return 'Ground reference node 0, 0 volts';
    const sig = `v(${net})`, v = this.op?.values?.[sig], st = this.stats?.[sig];
    const conn = (this.map?.pins || []).filter(p => p.net === net).map(p => p.el.name.toUpperCase());
    const parts = [`Electrical node ${net}`];
    if (Number.isFinite(v)) parts.push(`DC ${fmtShort(v, 'V')}`);
    if (st?.vpp !== undefined) parts.push(`peak-to-peak ${fmtShort(st.vpp, 'V')}`);
    if (conn.length) parts.push(`connects ${conn.join(', ')}`);
    parts.push(this.hidden?.has(sig) ? 'trace hidden, activate to probe' : 'probed on oscilloscope');
    return parts.join(', ');
  }

  #hint(at) {
    const pin = this.#pinAt(at), part = !pin && this.#partAt(at), wire = !pin && !part && this.#wireAt(at), rail = !pin && !part && !wire && this.#symbolAt(at);
    this.box.style.cursor = pin ? 'crosshair' : part ? 'pointer' : (wire || rail) ? 'pointer' : '';
    const nextNet = pin ? pin.net : (wire || rail || null);
    const nextPart = part ? part.el.name : null;

    if (nextNet !== this.hoveredNet || nextPart !== this.hoveredPart) {
      this.hoveredNet = nextNet;
      this.hoveredPart = nextPart;
      this.#applyHoverHighlight();
      if (nextNet && nextNet !== '0') this.hover?.({kind: 'net', net: nextNet, sig: `v(${nextNet})`});
      else if (part) this.hover?.(this.#partProbeTarget(part.el));
      else this.hover?.(null);
    }

    if (pin) {
      this.#showTipAtSvgPoint(pin.x, pin.y, this.#netPopoverHtml(pin.net, pin));
    } else if (part) {
      this.#showTipAtSvgPoint(part.at.x, part.at.y, this.#partPopoverHtml(part.el));
    } else if (wire || rail) {
      this.#showTipAtSvgPoint(at[0], at[1], this.#netPopoverHtml(wire || rail));
    } else {
      this.#hideTip();
    }

    const say = pin
      ? `${pin.el.name.toUpperCase()} pin ${pin.i + 1}, net ${pin.net} · click to probe · drag to wire`
      : part
        ? this.#describe(part.el)
        : (wire || rail)
          ? `net ${wire || rail} · click to probe on scope · Shift+Click to add channel · Delete to cut`
          : '';
    if (say !== this.said) this.say(this.said = say);
  }

  #describe(el) {
    const d = this.op?.devices?.[el.name] ?? {}, show = {v: 'V', vgs: 'V', vds: 'V', vbe: 'V', vce: 'V', i: 'A', gm: 'S'};
    let msg = `${el.name.toUpperCase()} ${valueOf(this.text, el.name)}`;
    for (const [k, unit] of Object.entries(show)) if (d[k] !== undefined) msg += ` · ${k.length > 1 ? k : k.toUpperCase()}=${fmtShort(d[k], unit)}`;
    if (d.p !== undefined) msg += ` · P=${fmtShort(Math.abs(d.p), 'W')}`;
    return `${msg} · click to probe · double-click to edit`;
  }

  #pose({x, y, r, m}) { return `translate(${x},${y}) rotate(${r})${m ? ' scale(1,-1)' : ''}`; }

  #draw() {
    const {map, deck, box} = this, [x0, y0, right, y1] = map.box, x1 = right + 40, w = Math.max(440, x1 - x0 + 110), h = Math.max(240, y1 - y0 + 110);
    this.svg?.remove();
    const partCount = map.parts.length, netCount = map.nets.size;
    const svg = this.svg = elSvg('svg', {
      viewBox: `${(x0 + x1 - w) / 2} ${(y0 + y1 - h) / 2} ${w} ${h}`,
      width: '100%',
      height: '100%',
      role: 'group',
      'aria-roledescription': 'Interactive SPICE circuit schematic',
      'aria-label': `Circuit schematic with ${partCount} components and ${netCount} electrical nodes. Point or Tab to inspect and probe on oscilloscope.`,
    });
    svg.append(
      elSvg('title', {}, `SPICE Circuit Schematic (${partCount} components, ${netCount} nodes)`),
      elSvg('desc', {}, 'Point or Tab across wires, pins, and components to inspect live operating-point telemetry and preview or lock waveforms on the CRT oscilloscope.'),
    );
    svg.style.cssText = 'display:block;background:#000;user-select:none;touch-action:none;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    const wires = elSvg('g', {role: 'group', 'aria-label': 'Electrical nets and wiring'}),
          parts = elSvg('g', {role: 'group', 'aria-label': 'Circuit components'}),
          labels = elSvg('g', {role: 'group', 'aria-label': 'Node voltage probes and component labels'}),
          pick = this.picked;
    svg.append(wires, parts, labels, this.band = elSvg('path', {...WIRE, stroke: '#fff', 'stroke-dasharray': '4 3', 'aria-hidden': 'true'}));
    box.prepend(svg);

    const coupled = new Set((deck.topElements ?? deck.elements).filter(e => e.kind === 'K').flatMap(e => [e.ref, e.ref2]));
    const busy = map.parts.map(p => p.box), free = b => busy.every(q => b[2] <= q[0] || q[2] <= b[0] || b[3] <= q[1] || q[3] <= b[1]);
    const label = (x, y, text, anchor, more = {}) => {
      const t = elSvg('text', {x, y, fill: '#aaa', 'font-size': '9.5', 'text-anchor': anchor, 'aria-hidden': 'true', ...HALO, ...more}, text);
      labels.append(t);
      const wide = 5.8 * text.length, a = anchor === 'middle' ? x - wide / 2 : anchor === 'end' ? x - wide : x;
      busy.push([a, y - 9, a + wide, y + 2]);
      return t;
    };

    for (const {el, at, box: [a, b, c, d]} of map.parts) {
      const type = deck.models[el.model]?.type ?? '', on = pick?.part === el.name;
      const isZener = el.kind === 'D' && (deck.models[el.model]?.params?.bv ?? 0) > 0;
      const ariaDesc = this.#partAriaLabel(el);
      const g = elSvg('g', {
        transform: this.#pose(at),
        'data-part': el.name,
        role: 'button',
        tabindex: '0',
        'aria-roledescription': isZener ? 'Zener diode' : (KIND_NAMES[el.kind] || 'Component'),
        'aria-label': ariaDesc,
        'aria-selected': String(Boolean(on)),
        'aria-describedby': 'schem-inspector-tip',
      });
      g.style.outline = 'none';
      g.append(elSvg('title', {}, ariaDesc));
      g.addEventListener('focus', () => {
        this.hoveredNet = null; this.hoveredPart = el.name;
        this.#applyHoverHighlight();
        this.#showTipAtSvgPoint(at.x, at.y, this.#partPopoverHtml(el));
        this.hover?.(this.#partProbeTarget(el));
      });
      g.addEventListener('blur', () => this.#clearHover());

      if (on) wires.append(elSvg('rect', {x: a - 5, y: b - 5, width: c - a + 10, height: d - b + 10, fill: '#101010', stroke: '#fff', 'stroke-width': '0.8', 'stroke-dasharray': '3 3', 'aria-hidden': 'true'}));
      if ('MQJ'.includes(el.kind)) drawTransistor(g, el, type.startsWith('p'));
      else if (el.kind === 'X') {
        const amp = /opamp|amp|comp/i.test(el.model) && el.nodes.length === 3, H = (d - b) / 2;
        g.append(elSvg(amp ? 'polygon' : 'rect', {...(amp ? {points: `-26,${-H - 4} -26,${H + 4} 26,0`} : {x: -26, y: -H, width: 52, height: 2 * H}), fill: '#080808', stroke: '#fff', 'stroke-width': '1.4'}));
        for (const p of map.pins) if (p.el === el) { const s = p.i < Math.ceil(el.nodes.length / 2) ? -1 : 1; wires.append(elSvg('path', {...WIRE, d: `M ${p.x} ${p.y} L ${p.x - 14 * p.out[0]} ${p.y - 14 * p.out[1]}`, 'data-side': s, 'aria-hidden': 'true'})); }
      } else drawTwoTermSymbol(g, el.kind, isZener, el.kind === 'L' && coupled.has(el.name), el.wave?.kind || (el.acMag ? 'sin' : 'dc'), el.nodes.length > 2);
      parts.append(g);
      const value = 'RCLEGFH'.includes(el.kind) ? ` ${fmtShort(el.val) || '0'}` : 'VI'.includes(el.kind) && !el.wave ? ` ${fmtShort(el.val, el.kind === 'V' ? 'V' : 'A')}` : '', name = el.name.toUpperCase() + value;
      if (el.kind === 'X') label(at.x - 4, at.y + 3, name, 'middle', {fill: '#fff', stroke: 'none'});
      else if ('MQJ'.includes(el.kind)) label(c + 4, at.y - 9, name, 'start');
      else if (at.r % 180) label(c + 5, at.y + 3, name, 'start');
      else label(at.x, b - 4, name, 'middle');
    }

    for (const p of map.tags) {
      const {x, y, out: [u, v]} = p, turned = `translate(${x},${y}) rotate(${(Math.atan2(-u, v) * 180) / Math.PI})`;
      const railG = elSvg('g', {
        'data-rail': p.net,
        role: 'img',
        'aria-roledescription': p.net === '0' ? 'Ground reference' : 'Supply rail',
        'aria-label': this.#netAriaLabel(p.net),
      });
      railG.append(elSvg('title', {}, this.#netAriaLabel(p.net)));
      if (p.net === '0') railG.append(elSvg('path', {...WIRE, transform: turned, stroke: '#888', d: 'M 0 0 V 6 M -9 6 H 9 M -5.5 10 H 5.5 M -2 14 H 2'}));
      else {
        railG.append(elSvg('path', {...WIRE, transform: turned, stroke: '#bbb', 'data-wire-vis': p.net, d: map.rails.has(p.net) ? 'M 0 0 V 6 M -10 6 H 10' : 'M 0 0 V 8'}));
        label(x + 14 * u, y + (v ? (v < 0 ? -10 : 18) : 3), p.net.toUpperCase(), u ? (u < 0 ? 'end' : 'start') : 'middle', {fill: '#bbb'});
      }
      wires.append(railG);
    }

    for (const [net, ways] of map.nets) {
      const {runs: lines, dots} = runs(ways);
      const netDesc = this.#netAriaLabel(net);
      const netG = elSvg('g', {
        'data-wire-net': net,
        role: 'button',
        tabindex: '0',
        'aria-roledescription': 'Electrical node',
        'aria-label': netDesc,
        'aria-pressed': String(!this.hidden?.has(`v(${net})`)),
        'aria-describedby': 'schem-inspector-tip',
      });
      netG.style.outline = 'none';
      netG.append(elSvg('title', {}, netDesc));
      for (const [a, b, c, d] of lines) {
        // Wide invisible pointer target so thin schematic wires are effortless to point at and probe
        netG.append(elSvg('path', {d: `M ${a} ${b} L ${c} ${d}`, fill: 'none', stroke: 'transparent', 'stroke-width': '13'}));
        netG.append(elSvg('path', {...WIRE, 'data-wire-vis': net, d: `M ${a} ${b} L ${c} ${d}`}));
      }
      for (const [x, y] of dots) netG.append(elSvg('circle', {cx: x, cy: y, r: 2.5, fill: '#ccc'}));
      if (lines.length) {
        const [a, b, c, d] = lines[0];
        netG.addEventListener('focus', () => {
          this.hoveredNet = net; this.hoveredPart = null;
          this.#applyHoverHighlight();
          this.#showTipAtSvgPoint((a + c) / 2, (b + d) / 2, this.#netPopoverHtml(net));
          if (net !== '0') this.hover?.({kind: 'net', net, sig: `v(${net})`});
        });
        netG.addEventListener('blur', () => this.#clearHover());
      }
      wires.append(netG);
      this.#pill(net, lines, busy, free, labels);
    }

    if (pick?.wire) for (const [a, b, c, d] of pick.wire.steps) wires.append(elSvg('path', {...WIRE, stroke: '#fff', 'stroke-width': '2.6', d: `M ${a} ${b} L ${c} ${d}`, 'aria-hidden': 'true'}));

    for (const p of map.pins) {
      const on = pick?.pin && pick.pin.el.name === p.el.name && pick.pin.i === p.i;
      const roleName = PIN_ROLES[p.el.kind]?.[p.i];
      const nv = p.net === '0' ? 0 : this.op?.values?.[`v(${p.net})`];
      const pinAria = `${p.el.name.toUpperCase()} pin ${p.i + 1}${roleName ? ` (${roleName})` : ''}, connected to node ${p.net}${Number.isFinite(nv) ? `, DC ${fmtShort(nv, 'V')}` : ''}`;
      const c = elSvg('circle', {
        cx: p.x, cy: p.y, r: on ? 4 : 2.1,
        fill: on ? '#fff' : '#a1a1aa',
        'data-pin': `${p.el.name} ${p.i}`,
        role: 'button',
        tabindex: '0',
        'aria-roledescription': 'Component terminal',
        'aria-label': pinAria,
        'aria-describedby': 'schem-inspector-tip',
      });
      c.style.outline = 'none';
      c.append(elSvg('title', {}, pinAria));
      c.addEventListener('focus', () => {
        this.hoveredNet = p.net; this.hoveredPart = null;
        this.#applyHoverHighlight();
        this.#showTipAtSvgPoint(p.x, p.y, this.#netPopoverHtml(p.net, p));
        if (p.net !== '0') this.hover?.({kind: 'net', net: p.net, sig: `v(${p.net})`});
      });
      c.addEventListener('blur', () => this.#clearHover());
      parts.append(c);
    }
    this.#applyHoverHighlight();
  }

  // A net's name and voltage pill; clicking probes/toggles its trace on the oscilloscope.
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
    const ariaLbl = `Probe ${sig}${Number.isFinite(v) ? `, DC ${fmtShort(v, 'V')}` : ''}`;
    const g = elSvg('g', {
      'data-net': net,
      role: 'button',
      tabindex: '0',
      'aria-roledescription': 'Node voltage probe',
      'aria-label': ariaLbl,
      'aria-pressed': String(!off),
      'aria-describedby': 'schem-inspector-tip',
    });
    const rect = elSvg('rect', {
      x: x - w / 2, y: y - 7.5, width: w, height: 15, rx: 2,
      fill: off ? '#050505' : '#111',
      stroke: off ? '#222' : '#555',
      'stroke-width': '1',
      'data-net-rect': net,
    });
    g.style.cursor = 'pointer';
    g.style.outline = 'none';
    g.append(elSvg('title', {}, ariaLbl), rect, elSvg('text', {x, y: y + 3.2, fill: off ? '#666' : '#f4f4f5', 'font-size': '9.5', 'text-anchor': 'middle', 'aria-hidden': 'true'}, text));
    g.addEventListener('click', e => {
      if (e.shiftKey && this.probe) this.probe({kind: 'net', net, sig}, {additive: true});
      else this.toggle(sig);
    });
    const onEnter = () => {
      this.hoveredNet = net; this.hoveredPart = null;
      this.#applyHoverHighlight();
      this.#showTipAtSvgPoint(x, y, this.#netPopoverHtml(net));
      this.hover?.({kind: 'net', net, sig});
      this.say(this.said = `Node ${net}: DC = ${Number.isFinite(v) ? `${v.toFixed(5)} V` : '—'} (click to probe · Shift+Click +channel)`);
    };
    g.addEventListener('mouseenter', onEnter);
    g.addEventListener('focus', onEnter);
    g.addEventListener('mouseleave', () => this.#clearHover());
    g.addEventListener('blur', () => this.#clearHover());
    into.append(g);
  }
}
