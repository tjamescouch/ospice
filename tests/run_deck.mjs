// Read a SPICE deck on stdin, solve it with the browser engine, print each analysis as JSON.
import fs from 'node:fs';
import {simulate} from '../viewer/spice.mjs';

const r = simulate(fs.readFileSync(0, 'utf8'));
const arrays = o => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, Array.from(v)]));
const out = {op: Object.fromEntries(Object.entries(r.op.values).map(([k, v]) => [k, [v]]))};
if (r.dc) out.dc = {x: Array.from(r.dc.sweep), v: arrays(r.dc.traces)};
if (r.tran) out.tran = {x: Array.from(r.tran.time), v: arrays(r.tran.traces)};
if (r.ac) out.ac = {x: Array.from(r.ac.freq), re: arrays(r.ac.re), im: arrays(r.ac.im)};
if (r.noise) out.noise = {x: Array.from(r.noise.freq), v: {onoise: Array.from(r.noise.onoise), inoise: Array.from(r.noise.inoise)}};
process.stdout.write(JSON.stringify(out));
