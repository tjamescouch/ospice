// Runs .optimize and .mc away from the page's thread. In: {text} or {text, mc: true}.
// Out: {step} or {progress} while it works, then {deck, result}, {mc} or {error}.
import {parseDeck} from './spice.mjs';
import {optimize} from './optimize.mjs';
import {Trials, beyondGpu, defaultMc, monteCarlo, openGpu} from './mc.mjs';

const WITHOUT_GPU = 256;                                  // trials for the double-precision engine alone

onmessage = async ({data}) => {
  let shown = 0;
  const often = message => { const now = performance.now(); if (now - shown > 100) { shown = now; postMessage(message); } };
  try {
    let deck = parseDeck(data.text);
    if (!data.mc) { postMessage(optimize(deck, step => often({step}))); return; }
    if (deck.optimize) ({deck} = optimize(deck));         // the spread is around the sized circuit
    const device = await openGpu().catch(() => null), mc = deck.mc ?? defaultMc(deck);
    const given = !!deck.mc;
    if (!device || beyondGpu(new Trials(deck))) deck.mc = {...mc, trials: Math.min(mc.trials, WITHOUT_GPU)};
    postMessage({mc: {...await monteCarlo(deck, device, {onProgress: progress => often({progress})}), given, asked: mc.trials}});
  } catch (e) { postMessage({error: e.message}); }
};
