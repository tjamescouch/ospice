// PLAN.md 2.3: a 500-node RC/MOS mesh solves .op + .ac (31 frequencies) in under 50 ms in Node.
// The limit is on the best run after warm-up; the first run also pays for compiling the engine.
import {simulate} from '../viewer/spice.mjs';
import {mesh} from './mesh_deck.mjs';

const LIMIT_MS = 50;
const time = deck => Array.from({length: 12}, () => { const t = performance.now(); simulate(deck); return performance.now() - t; });
for (const n of [500, 2000]) {
  const ms = time(mesh(n, ['.op', '.ac dec 5 1e3 1e9'])), best = Math.min(...ms);
  console.log(`${n} nodes: first run ${ms[0].toFixed(1)} ms, best of ${ms.length} ${best.toFixed(1)} ms`);
  if (n === 500 && !(best < LIMIT_MS)) { console.error(`over the ${LIMIT_MS} ms limit`); process.exitCode = 1; }
}
