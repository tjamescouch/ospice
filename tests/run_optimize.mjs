// For test_optimize.py. In: {do, text, ...} on stdin. Out: JSON.
import fs from 'node:fs';
import {parseDeck, simulate} from '../viewer/spice.mjs';
import {Problem, lbfgsb} from '../viewer/optimize.mjs';
import {setValues} from '../viewer/deckedit.mjs';

const {do: what, text, u, values} = JSON.parse(fs.readFileSync(0, 'utf8'));
const jobs = {
  optimize: () => { const r = simulate(text); return {optimize: r.optimize, db: r.ac && Array.from(r.ac.magDb['v(out)']), freq: r.ac && Array.from(r.ac.freq)}; },
  measure: () => new Problem(parseDeck(text)).measure(u, true, true),
  edit: () => setValues(text, values),
  bounded: () => {
    const w = [1, 30, 900], want = [0.3, -2, 5];                   // the last two sit outside the box
    const {x} = lbfgsb(v => [w.reduce((a, c, i) => a + c * (v[i] - want[i]) ** 2, 0) + (v[0] - v[1]) ** 4,
      Float64Array.from(w, (c, i) => 2 * c * (v[i] - want[i]) + [4, -4, 0][i] * (v[0] - v[1]) ** 3)], [0.9, 0.9, 0.9], [-1, -1, -1], [1, 1, 1]);
    return Array.from(x);
  },
};
let out;
try { out = jobs[what](); } catch (e) { out = {error: e.message}; }
process.stdout.write(JSON.stringify(out));
