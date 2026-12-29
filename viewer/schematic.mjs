// Auto-layout monochrome IEEE circuit schematic renderer (SVG on #000).
// Turns any parsed SPICE deck (deck.topElements || deck.elements) into an interactive
// schematic with click-to-probe node badges and live .op voltage / current / power readouts.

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
  }
}

function drawGround(svg, x, y) {
  svg.appendChild(elSvg('path', {
    d: `M ${x} ${y} L ${x} ${y + 6} M ${x - 9} ${y + 6} L ${x + 9} ${y + 6} M ${x - 5.5} ${y + 10} L ${x + 5.5} ${y + 10} M ${x - 2} ${y + 14} L ${x + 2} ${y + 14}`,
    fill: 'none', stroke: '#888', 'stroke-width': '1.3',
  }));
}

function drawRailCap(svg, x, y, label) {
  svg.appendChild(elSvg('path', {d: `M ${x} ${y} L ${x} ${y - 6} M ${x - 12} ${y - 6} L ${x + 12} ${y - 6}`, fill: 'none', stroke: '#bbb', 'stroke-width': '1.5'}));
  svg.appendChild(elSvg('text', {x, y: y - 10, fill: '#bbb', 'font-size': '9.5', 'text-anchor': 'middle', 'font-family': 'inherit'}, label.toUpperCase()));
}

export function renderSchematic(container, deck, opResult, hiddenSigs, onToggleNode, onHoverInfo) {
  container.innerHTML = '';
  if (!deck) return;
  const elems = (deck.topElements || deck.elements).filter(e => e.kind !== 'K');
  const coupledSet = new Set();
  for (const e of (deck.topElements || deck.elements)) if (e.kind === 'K') { coupledSet.add(e.ref); coupledSet.add(e.ref2); }

  // Identify DC power rails (DC-only V source tied to '0' with name vdd/vcc/vss/vee or pure DC supply feeding >=2 branches)
  const rails = new Set();
  const stimNodes = new Set();
  for (const e of elems) {
    if (e.kind === 'V' && (e.nodes[0] === '0' || e.nodes[1] === '0')) {
      const other = e.nodes[0] === '0' ? e.nodes[1] : e.nodes[0];
      const isRailName = /^(vdd|vcc|vss|vee|vp|vn|vbias|sup)/i.test(other) || /^(vdd|vcc|vss|vee)/i.test(e.name);
      if (isRailName && !e.wave && !e.acMag) rails.add(other);
      else stimNodes.add(other);
    } else if ((e.kind === 'V' || e.kind === 'I') && (e.wave || e.acMag)) {
      for (const n of e.nodes) if (n !== '0') stimNodes.add(n);
    }
  }

  const sigNodes = [];
  for (const e of elems) {
    for (const n of e.nodes) {
      if (n !== '0' && !rails.has(n) && !sigNodes.includes(n)) sigNodes.push(n);
    }
  }
  if (!sigNodes.length) {
    for (const r of rails) sigNodes.push(r);
    rails.clear();
  }

  // Topological BFS layering from stimulus nodes -> output nodes
  const adj = Object.fromEntries(sigNodes.map(n => [n, new Set()]));
  for (const e of elems) {
    const sn = e.nodes.filter(n => sigNodes.includes(n));
    for (let i = 0; i < sn.length; i++) for (let j = i + 1; j < sn.length; j++) {
      adj[sn[i]].add(sn[j]); adj[sn[j]].add(sn[i]);
    }
  }
  const layer = {};
  const queue = [];
  for (const n of sigNodes) if (stimNodes.has(n) || /^(in|vin|ac_p|p|src)/i.test(n)) { layer[n] = 0; queue.push(n); }
  if (!queue.length && sigNodes.length) { layer[sigNodes[0]] = 0; queue.push(sigNodes[0]); }
  while (queue.length) {
    const u = queue.shift();
    for (const v of adj[u]) if (!(v in layer)) { layer[v] = layer[u] + 1; queue.push(v); }
  }
  let maxL = Math.max(0, ...Object.values(layer));
  for (const n of sigNodes) if (!(n in layer)) layer[n] = ++maxL;
  // Nudge explicit 'out'/'vout' to rightmost column if connected
  for (const n of sigNodes) if (/^(out|vout)$/i.test(n) && maxL > 0) layer[n] = Math.max(layer[n], maxL);

  const cols = {};
  for (const n of sigNodes) { const c = layer[n]; (cols[c] = cols[c] || []).push(n); }
  const colKeys = Object.keys(cols).map(Number).sort((a, b) => a - b);

  const X_STEP = 148, Y_STEP = 108, PAD_X = 94, PAD_Y = 82;
  const maxRows = Math.max(1, ...colKeys.map(k => cols[k].length));
  const width = Math.max(440, PAD_X * 2 + Math.max(1, colKeys.length - 1) * X_STEP + 70);
  const height = Math.max(240, PAD_Y * 2 + (maxRows - 1) * Y_STEP + 84);

  const pos = {};
  colKeys.forEach((ck, ci) => {
    const arr = cols[ck];
    const yStart = height / 2 - ((arr.length - 1) * Y_STEP) / 2 - 8;
    arr.forEach((n, ri) => {
      pos[n] = {x: PAD_X + ci * X_STEP, y: yStart + ri * Y_STEP};
    });
  });

  const svg = elSvg('svg', {viewBox: `0 0 ${width} ${height}`, width: '100%', height: '100%'});
  svg.style.background = '#000';
  svg.style.fontFamily = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

  const wiresG = elSvg('g');
  const partsG = elSvg('g');
  const nodesG = elSvg('g');
  svg.append(wiresG, partsG, nodesG);

  const shuntCountDown = {}, shuntCountUp = {}, pairCount = {};
  const opVals = opResult?.values || {};
  const devMap = opResult?.devices || {};

  function attachHover(g, el) {
    g.style.cursor = 'pointer';
    g.addEventListener('mouseenter', () => {
      const d = devMap[el.name];
      let msg = `${el.name.toUpperCase()} (${el.kind})`;
      if (el.val) msg += ` = ${fmtShort(el.val)}`;
      if (el.model) msg += ` [${el.model}]`;
      if (d) {
        if (d.v !== undefined) msg += ` · V=${fmtShort(d.v, 'V')}`;
        if (d.vgs !== undefined) msg += ` · Vgs=${fmtShort(d.vgs, 'V')} Vds=${fmtShort(d.vds, 'V')}`;
        if (d.vbe !== undefined) msg += ` · Vbe=${fmtShort(d.vbe, 'V')} Vce=${fmtShort(d.vce, 'V')}`;
        if (d.i !== undefined) msg += ` · I=${fmtShort(d.i, 'A')}`;
        if (d.gm !== undefined) msg += ` · gm=${fmtShort(d.gm, 'S')}`;
        if (d.p !== undefined) msg += ` · P=${fmtShort(Math.abs(d.p), 'W')}`;
      }
      onHoverInfo?.(msg);
    });
    g.addEventListener('mouseleave', () => onHoverInfo?.(''));
  }

  for (const el of elems) {
    // Skip pure rail DC supply Vdd -> 0 (already drawn as rail T-bars)
    if (el.kind === 'V' && ((rails.has(el.nodes[0]) && el.nodes[1] === '0') || (rails.has(el.nodes[1]) && el.nodes[0] === '0'))) {
      continue;
    }

    if ('RCLDVI'.includes(el.kind) || 'EGFH'.includes(el.kind)) {
      const [n1, n2] = el.nodes;
      const isZener = el.kind === 'D' && (deck.models[el.model]?.params?.bv ?? 0) > 0;
      const isCoupled = el.kind === 'L' && coupledSet.has(el.name);
      const wKind = el.wave?.kind || (el.acMag ? 'sin' : 'dc');

      // Case A: Shunt to Ground ('0')
      if ((n1 === '0' || n2 === '0') && pos[n1 === '0' ? n2 : n1]) {
        const sig = n1 === '0' ? n2 : n1;
        const p = pos[sig];
        const idx = shuntCountDown[sig] = (shuntCountDown[sig] || 0);
        shuntCountDown[sig]++;
        const dx = idx === 0 ? (el.kind === 'V' || el.kind === 'I' ? -44 : 0) : (idx % 2 === 1 ? 36 : -36) * Math.ceil(idx / 2);
        const cx = p.x + dx, cy = p.y + 42;
        wiresG.appendChild(elSvg('path', {d: `M ${p.x} ${p.y} L ${cx} ${p.y} L ${cx} ${cy - 30}`, fill: 'none', stroke: '#555', 'stroke-width': '1.2'}));
        const g = elSvg('g', {transform: `translate(${cx},${cy}) rotate(${n1 === '0' ? -90 : 90})`});
        drawTwoTermSymbol(g, el.kind, isZener, isCoupled, wKind);
        attachHover(g, el);
        partsG.appendChild(g);
        drawGround(wiresG, cx, cy + 30);
        const lbl = `${el.name.toUpperCase()}${el.val && el.kind !== 'V' ? ' ' + fmtShort(el.val) : ''}`;
        partsG.appendChild(elSvg('text', {x: cx + 14, y: cy + 3, fill: '#888', 'font-size': '9.5'}, lbl));
        continue;
      }

      // Case B: Pull-up to Power Rail
      if ((rails.has(n1) || rails.has(n2)) && pos[rails.has(n1) ? n2 : n1]) {
        const rail = rails.has(n1) ? n1 : n2, sig = rails.has(n1) ? n2 : n1;
        const p = pos[sig];
        const idx = shuntCountUp[sig] = (shuntCountUp[sig] || 0);
        shuntCountUp[sig]++;
        const dx = idx * 36;
        const cx = p.x + dx, cy = p.y - 42;
        wiresG.appendChild(elSvg('path', {d: `M ${p.x} ${p.y} L ${cx} ${p.y} L ${cx} ${cy + 30}`, fill: 'none', stroke: '#555', 'stroke-width': '1.2'}));
        const g = elSvg('g', {transform: `translate(${cx},${cy}) rotate(${rails.has(n1) ? 90 : -90})`});
        drawTwoTermSymbol(g, el.kind, isZener, isCoupled, wKind);
        attachHover(g, el);
        partsG.appendChild(g);
        drawRailCap(wiresG, cx, cy - 30, rail);
        const lbl = `${el.name.toUpperCase()}${el.val ? ' ' + fmtShort(el.val) : ''}`;
        partsG.appendChild(elSvg('text', {x: cx + 12, y: cy + 3, fill: '#888', 'font-size': '9.5'}, lbl));
        continue;
      }

      // Case C: Inter-node branch between pos[n1] and pos[n2]
      if (pos[n1] && pos[n2]) {
        const p1 = pos[n1], p2 = pos[n2];
        const key = [n1, n2].sort().join('--');
        const kIdx = pairCount[key] = (pairCount[key] || 0);
        pairCount[key]++;
        const off = kIdx === 0 ? 0 : (kIdx % 2 === 1 ? -26 : 26) * Math.ceil(kIdx / 2);
        const ang = Math.atan2(p2.y - p1.y, p2.x - p1.x);
        const nx = -Math.sin(ang) * off, ny = Math.cos(ang) * off;
        const mx = (p1.x + p2.x) / 2 + nx, my = (p1.y + p2.y) / 2 + ny;
        const ux = Math.cos(ang), uy = Math.sin(ang);
        const sx1 = mx - ux * 30, sy1 = my - uy * 30, sx2 = mx + ux * 30, sy2 = my + uy * 30;
        wiresG.appendChild(elSvg('path', {
          d: `M ${p1.x} ${p1.y} L ${p1.x + nx} ${p1.y + ny} L ${sx1} ${sy1} M ${sx2} ${sy2} L ${p2.x + nx} ${p2.y + ny} L ${p2.x} ${p2.y}`,
          fill: 'none', stroke: '#555', 'stroke-width': '1.2',
        }));
        const g = elSvg('g', {transform: `translate(${mx},${my}) rotate(${(ang * 180) / Math.PI})`});
        drawTwoTermSymbol(g, el.kind, isZener, isCoupled, wKind);
        attachHover(g, el);
        partsG.appendChild(g);
        const lbl = `${el.name.toUpperCase()}${el.val && !'VI'.includes(el.kind) ? ' ' + fmtShort(el.val) : ''}`;
        partsG.appendChild(elSvg('text', {x: mx, y: my - 13, fill: '#999', 'font-size': '9.5', 'text-anchor': 'middle'}, lbl));
      }
    } else if (el.kind === 'M' || el.kind === 'Q' || el.kind === 'J') {
      // 3-terminal transistor symbol placed cleanly between gate/base (left) and drain/collector-source/emitter (right)
      const [nTop, nCtrl, nBot] = el.nodes; // D/C, G/B, S/E
      const pCtrl = pos[nCtrl];
      const pTop = pos[nTop], pBot = pos[nBot];
      const refX = pTop ? pTop.x : pBot ? pBot.x : (pCtrl ? pCtrl.x + 64 : width / 2);
      const refY = pTop && pBot ? (pTop.y + pBot.y) / 2 : pCtrl ? pCtrl.y : (pTop ? pTop.y + 28 : height / 2);
      const isP = (deck.models[el.model]?.type || '').startsWith('p');
      const tx = refX - 24, ty = refY + (isP && pTop && !pBot ? -24 : 0);

      // Connect Gate/Base, Drain/Collector, Source/Emitter
      if (pCtrl) wiresG.appendChild(elSvg('path', {d: `M ${pCtrl.x} ${pCtrl.y} L ${tx - 16} ${ty}`, fill: 'none', stroke: '#555', 'stroke-width': '1.2'}));
      const topTermY = ty - 16, botTermY = ty + 16;
      if (nTop === '0') drawGround(wiresG, tx + 6, topTermY - 16);
      else if (rails.has(nTop)) drawRailCap(wiresG, tx + 6, topTermY, nTop);
      else if (pTop) wiresG.appendChild(elSvg('path', {d: `M ${tx + 6} ${topTermY} L ${pTop.x} ${pTop.y}`, fill: 'none', stroke: '#555', 'stroke-width': '1.2'}));

      if (nBot === '0') drawGround(wiresG, tx + 6, botTermY);
      else if (rails.has(nBot)) drawRailCap(wiresG, tx + 6, botTermY, nBot);
      else if (pBot) wiresG.appendChild(elSvg('path', {d: `M ${tx + 6} ${botTermY} L ${pBot.x} ${pBot.y}`, fill: 'none', stroke: '#555', 'stroke-width': '1.2'}));

      const g = elSvg('g', {transform: `translate(${tx},${ty})`});
      g.appendChild(elSvg('circle', {cx: 0, cy: 0, r: 15, fill: '#060606', stroke: '#444', 'stroke-width': '1'}));
      if (el.kind === 'Q') {
        g.appendChild(elSvg('path', {
          d: 'M -16 0 L -5 0 M -5 -9 L -5 9 M -5 -5 L 6 -16 M -5 5 L 6 16',
          fill: 'none', stroke: '#fff', 'stroke-width': '1.5',
        }));
        // Emitter arrow
        g.appendChild(elSvg('polygon', {points: isP ? '-3,6 2,7 0,11' : '6,16 1,14 4,11', fill: '#fff'}));
      } else {
        // MOSFET / JFET
        g.appendChild(elSvg('path', {
          d: `M -16 0 L ${isP && el.kind === 'M' ? -11 : -7} 0 M -7 -9 L -7 9 M -3 -10 L -3 10 M -3 -8 L 6 -8 L 6 -16 M -3 8 L 6 8 L 6 16`,
          fill: 'none', stroke: '#fff', 'stroke-width': '1.4',
        }));
        if (isP && el.kind === 'M') g.appendChild(elSvg('circle', {cx: -9, cy: 0, r: 2, fill: '#000', stroke: '#fff', 'stroke-width': '1.2'}));
      }
      attachHover(g, el);
      partsG.appendChild(g);
      partsG.appendChild(elSvg('text', {x: tx + 18, y: ty + 3, fill: '#aaa', 'font-size': '9.5'}, el.name.toUpperCase()));
    } else if (el.kind === 'X') {
      // Subcircuit IC / Op-Amp symbol
      const pts = el.nodes.map(n => pos[n]).filter(Boolean);
      const cx = pts.length ? pts.reduce((s, p) => s + p.x, 0) / pts.length : width / 2;
      const cy = pts.length ? pts.reduce((s, p) => s + p.y, 0) / pts.length : height / 2;
      for (const p of pts) wiresG.appendChild(elSvg('path', {d: `M ${p.x} ${p.y} L ${cx} ${cy}`, fill: 'none', stroke: '#444', 'stroke-width': '1.1', 'stroke-dasharray': '3 2'}));
      const g = elSvg('g', {transform: `translate(${cx},${cy})`});
      if (/opamp|amp|comp/i.test(el.model)) {
        g.appendChild(elSvg('polygon', {points: '-22,-18 -22,18 22,0', fill: '#080808', stroke: '#fff', 'stroke-width': '1.5'}));
      } else {
        g.appendChild(elSvg('rect', {x: -26, y: -16, width: 52, height: 32, fill: '#080808', stroke: '#fff', 'stroke-width': '1.4'}));
      }
      g.appendChild(elSvg('text', {x: 0, y: 3, fill: '#fff', 'font-size': '9', 'text-anchor': 'middle'}, el.name.toUpperCase()));
      attachHover(g, el);
      partsG.appendChild(g);
    }
  }

  // Draw interactive Node Junction Dots & Click-to-Probe Voltage Pills
  for (const n of sigNodes) {
    const p = pos[n];
    if (!p) continue;
    const sigKey = `v(${n})`;
    const isOff = hiddenSigs.has(sigKey);
    const vOp = opVals[sigKey];
    const label = Number.isFinite(vOp) ? `${n} · ${fmtShort(vOp, 'V')}` : n;
    const pillW = Math.max(36, label.length * 6.1 + 12);

    const ng = elSvg('g');
    ng.style.cursor = 'pointer';
    ng.appendChild(elSvg('circle', {cx: p.x, cy: p.y, r: 3.2, fill: isOff ? '#444' : '#fff'}));
    const rect = elSvg('rect', {
      x: p.x - pillW / 2, y: p.y - 23, width: pillW, height: 15, rx: 2,
      fill: isOff ? '#050505' : '#111', stroke: isOff ? '#222' : '#666', 'stroke-width': '1',
    });
    const txt = elSvg('text', {
      x: p.x, y: p.y - 12.5, fill: isOff ? '#666' : '#f4f4f5',
      'font-size': '9.5', 'text-anchor': 'middle',
    }, label);
    ng.append(rect, txt);
    ng.addEventListener('click', () => onToggleNode?.(sigKey));
    ng.addEventListener('mouseenter', () => {
      rect.setAttribute('stroke', '#fff');
      onHoverInfo?.(`Node ${n}: DC = ${Number.isFinite(vOp) ? vOp.toFixed(5) + ' V' : '—'} (click to toggle trace)`);
    });
    ng.addEventListener('mouseleave', () => {
      rect.setAttribute('stroke', isOff ? '#222' : '#666');
      onHoverInfo?.('');
    });
    nodesG.appendChild(ng);
  }

  container.appendChild(svg);
}
