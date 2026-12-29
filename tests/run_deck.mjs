// Read a SPICE deck on stdin, solve it with the browser engine, print each analysis as JSON.
import fs from 'node:fs';
import {simulate} from '../viewer/spice.mjs';

const r = simulate(fs.readFileSync(0, 'utf8'));
const arrays = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, Array.from(v)]));
const out = {op: Object.fromEntries(Object.entries(r.op.values).map(([k, v]) => [k, [v]]))};
if (r.dc) {                                                // the curves of a nested sweep end to end, as ngspice has them
  const curves = r.dc.curves ?? [r.dc];
  out.dc = {x: curves.flatMap(() => Array.from(r.dc.sweep)), v: Object.fromEntries(Object.keys(curves[0].traces).map(k => [k, curves.flatMap(c => Array.from(c.traces[k]))]))};
}
if (r.tran) out.tran = {x: Array.from(r.tran.time), v: arrays(r.tran.traces)};
if (r.ac) out.ac = {x: Array.from(r.ac.freq), re: arrays(r.ac.re), im: arrays(r.ac.im)};
if (r.noise) out.noise = {x: Array.from(r.noise.freq), v: {onoise: Array.from(r.noise.onoise), inoise: Array.from(r.noise.inoise)}};
process.stdout.write(JSON.stringify(out));
