// The analog-digital bridge: a Verilog design in owaveform's event-driven 4-state kernel, and the ports that join
// it to ospice's solver. The solver takes a step, and until() runs the design over the same stretch of time. If the
// design does something the solver has to know about, the step is taken again to end exactly there. The design
// itself never goes back in time.
import {Kernel, MAPPED_PRIMITIVES, elaborate, emitMappedVerilog, optimize, parse, synthesize, techmap} from './owaveform.mjs';

// The design after synthesis, as 4-input LUTs and flip-flops.
export function toLut4(verilog, top) {
  const net = techmap(optimize(synthesize(elaborate(parse(verilog), top))));
  return {verilog: emitMappedVerilog(net) + MAPPED_PRIMITIVES, luts: net.luts.length, ffs: net.ffs.length, muls: net.muls.length};
}

export function openDigital(deck, nodeIdx) {
  const spec = deck.digital, mapped = spec.map === 'lut4' ? toLut4(spec.verilog, spec.top) : null;
  const design = elaborate(parse(mapped ? mapped.verilog : spec.verilog), spec.top);
  if (design.processes.some(p => p.kind === 'freerun')) throw new Error(`${spec.top} makes its own clock with #delays; ospice drives the clock from .digital`);
  const kernel = new Kernel(design, {trace: false}), S = kernel.S, half = 0.5 / spec.clk;
  const the = (name, dir) => {
    const s = S[name];
    if (!s) throw new Error(`${spec.top} has no port ${name}`);
    if (dir && s.dir !== dir) throw new Error(`${name} of ${spec.top} is not an ${dir}`);
    if (s.wide) throw new Error(`${name} of ${spec.top} is wider than 32 bits`);
    return s;
  };
  const bitOf = ({name, bit}) => {
    const s = the(name), b = bit ?? 0;
    if (bit === null && s.width > 1) throw new Error(`${name} is ${s.width} bits wide: say which, as in ${name}[0]`);
    if (b >= s.width) throw new Error(`${name} has no bit ${b}`);
    return () => ((s.zmask >>> b) & 1 ? 'z' : (s.xmask >>> b) & 1 ? 'x' : (s.value >>> b) & 1 ? '1' : '0');
  };
  const node = n => { if (!(n in nodeIdx)) throw new Error(`no node ${n} for a digital port`); return nodeIdx[n]; };
  const elem = Object.fromEntries(deck.elements.map(e => [e.name, e]));
  const clkName = ['clk', 'clock'].find(n => S[n]), rstName = ['rst', 'reset', 'rst_n', 'resetn'].find(n => S[n]);
  if (!clkName) throw new Error(`${spec.top} has no clk port`);
  const active = rstName?.endsWith('n') ? 0 : 1;

  const ins = spec.a2d.map(p => ({...p, sig: the(p.port.name, 'input'), at: node(p.node), minus: p.minus === '0' ? -1 : node(p.minus), level: 'x', trigger: p.on ? bitOf(p.on) : null, was: 'x', due: false}));
  const outs = spec.d2a.map(p => ({...p, read: bitOf(p.port), source: elem[p.source], series: elem[p.series], level: 'x'}));
  const driven = new Set([clkName, rstName, ...ins.map(p => p.sig.name)]);
  const idle = Object.entries(S).filter(([n, s]) => s.dir === 'input' && !n.includes('.') && !driven.has(n)).map(([n]) => n);
  if (idle.length) throw new Error(`nothing drives ${idle.join(', ')} of ${spec.top}`);

  const watched = Object.entries(S).filter(([n, s]) => !n.includes('.') && !s.wide && (s.dir === 'input' || s.dir === 'output'));
  const changes = Object.fromEntries(watched.map(([n]) => [n, []])), seen = new Map();
  const note = t => { for (const [n, s] of watched) { const key = `${s.value},${s.xmask}`; if (seen.get(n) !== key) { seen.set(n, key); changes[n].push([t, s.value, s.xmask]); } } };
  // One more bit of a port, the rest as they are.
  const write = (s, bit, level) => { const m = 1 << bit, x = level === 'x'; kernel.writeSignal(s, ((s.value & ~m) | (level === '1' ? m : 0)) >>> 0, ((s.xmask & ~m) | (x ? m : 0)) >>> 0); };
  const volts = (p, x) => x[p.at] - (p.minus < 0 ? 0 : x[p.minus]);

  let edge = 1, done = 0, pending = false;                // edge: the next half period of the clock; odd ones rise
  // Runs what the last write set off, and says whether the solver has to stop here.
  const settle = t => {
    kernel.run(kernel.time);
    note(t); done = t;
    for (const p of ins) if (p.trigger) { const now = p.trigger(); if (now === '1' && p.was !== '1') p.due = pending = true; p.was = now; }
    for (const o of outs) if (o.read() !== o.level) pending = true;
    return pending;
  };
  const schmitt = (p, v) => (v >= p.vih ? '1' : v <= p.vil ? '0' : p.level);
  const drive = (o, t, ramp) => {
    const level = o.read(), to = level === '1' ? o.hi : level === '0' ? o.lo : level === 'z' ? null : o.x;
    const from = o.source.wave ? hold(o.source.wave.args, t) : to ?? o.x;
    o.level = level; o.series.val = to === null ? 1e12 : o.rout;                 // z lets go of the node
    if (to === null) return t;
    const end = ramp && to !== from ? t + o.tr * Math.min(1, Math.abs((to - from) / ((o.hi - o.lo) || 1))) : t;
    o.source.wave = {kind: 'pwl', args: end > t ? [t, from, end, to] : [t, to]};
    return end;
  };

  return {
    // What each port of the bridge read or drove, at each output time: 0, 1, 1/2 for x or z, or a converter's volts.
    traces(time) {
      const out = {}, list = [...ins.map(p => [p, p.on ? v => p.lo + (v / 2 ** p.shift) * (p.hi - p.lo) / 2 ** p.bits : null]), ...outs.map(o => [o, null])];
      for (const [{port}, volts] of list) {
        const log = changes[port.name], bit = port.bit ?? 0, ys = new Float64Array(time.length);
        for (let i = 0, k = 0; i < time.length; i++) { while (k + 1 < log.length && log[k + 1][0] <= time[i]) k++; const [, v, x] = log[k]; ys[i] = volts ? volts(v) : (x >>> bit) & 1 ? 0.5 : (v >>> bit) & 1; }
        out[`d(${port.name}${port.bit === null ? '' : `[${port.bit}]`})`] = ys;
      }
      return out;
    },
    changes, mapped, clk: spec.clk, warnings: kernel.warnings,
    // Time zero: the clock low and reset held.
    start() {
      kernel.writeSignal(S[clkName], 0);
      if (rstName) kernel.writeSignal(S[rstName], active);
      settle(0);
      for (const o of outs) drive(o, 0, false);
      pending = false;
    },
    // The first solution is known: comparators and converters take their first reading.
    begin(x) {
      for (const p of ins) if (!p.on) write(p.sig, p.port.bit ?? 0, p.level = schmitt(p, volts(p, x))); else kernel.writeSignal(p.sig, 0);
      settle(0);
      return this.land(0, x);
    },
    // Runs the design over (t0, t1], where at(t) is the solution. Returns when the solver has to stop, or null.
    until(t0, t1, at) {
      while (!pending) {
        const from = Math.max(t0, done), tick = edge * half;
        if (from >= t1) return null;
        let next = tick <= t1 ? tick : Infinity, port = null;
        const until = Math.min(t1, tick), xa = at(from), xb = at(until);
        for (const p of ins) {
          if (p.on || schmitt(p, volts(p, xb)) === p.level) continue;
          let a = from, b = until;
          if (schmitt(p, volts(p, xa)) !== p.level) b = a;
          for (let i = 0; i < 40 && b - a > 1e-6 * (until - from); i++) { const m = (a + b) / 2; if (schmitt(p, volts(p, at(m))) !== p.level) b = m; else a = m; }
          if (b <= next) { next = b; port = p; }
        }
        if (next === Infinity) { done = t1; return null; }
        if (port) {
          kernel.time = Math.max(kernel.time, edge - 1);
          write(port.sig, port.port.bit ?? 0, port.level = schmitt(port, volts(port, at(next))));
        } else {
          kernel.time = edge;
          if (rstName && edge === 2 * spec.reset) kernel.writeSignal(S[rstName], 1 - active);
          kernel.writeSignal(S[clkName], edge & 1);
          edge++;
        }
        settle(next);
      }
      return Math.max(done, t0);
    },
    // The solver has stopped at t with solution x. Returns the times of the corners that follow.
    land(t, x) {
      const corners = [];
      for (let turn = 0; pending && turn < 100; turn++) {
        pending = false;
        for (const p of ins) if (p.due) {
          p.due = false;
          const full = 2 ** p.bits, code = Math.max(0, Math.min(full - 1, Math.floor((volts(p, x) - p.lo) / (p.hi - p.lo) * full)));
          kernel.writeSignal(p.sig, (code * 2 ** p.shift) >>> 0);
          settle(t);
        }
        for (const o of outs) if (o.read() !== o.level) { const end = drive(o, t, true); if (end > t) corners.push(end); }
        pending = ins.some(p => p.due);
      }
      return corners;
    },
  };
}

// A ramp's value at t.
function hold([t0, v0, t1 = t0, v1 = v0], t) { return t >= t1 ? v1 : t <= t0 ? v0 : v0 + (v1 - v0) * (t - t0) / (t1 - t0); }
