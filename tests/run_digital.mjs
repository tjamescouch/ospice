// For test_digital.py. In: a deck on stdin. Out: JSON.
import fs from 'node:fs';
import {simulate, useDigital} from '../viewer/spice.mjs';
import {openDigital} from '../viewer/digital.mjs';

useDigital(openDigital);
let out;
try {
  const t0 = performance.now(), {tran} = simulate(fs.readFileSync(0, 'utf8'));
  out = {time: [...tran.time], traces: Object.fromEntries(Object.entries(tran.traces).map(([k, v]) => [k, [...v]])), digital: tran.digital, steps: tran.steps, rejected: tran.rejected, ms: performance.now() - t0};
} catch (e) { out = {error: e.message, stack: e.stack}; }
console.log(JSON.stringify(out));
