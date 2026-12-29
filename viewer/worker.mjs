// Runs .optimize away from the page's thread. In: {text}. Out: {step}, then {deck, result} or {error}.
import {parseDeck} from './spice.mjs';
import {optimize} from './optimize.mjs';

onmessage = ({data}) => {
  let shown = 0;
  try {
    postMessage(optimize(parseDeck(data.text), step => {
      const now = performance.now();
      if (now - shown > 100) { shown = now; postMessage({step}); }
    }));
  } catch (e) { postMessage({error: e.message}); }
};
