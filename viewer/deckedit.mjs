// Change values inside a netlist's text and leave everything else, comments and spacing included, as it is.

const SUFFIXES = [[1e12, 't'], [1e9, 'g'], [1e6, 'meg'], [1e3, 'k'], [1, ''], [1e-3, 'm'], [1e-6, 'u'], [1e-9, 'n'], [1e-12, 'p'], [1e-15, 'f']];

// Six digits, with a SPICE suffix: 4700 -> 4.7k
export function spiceNumber(v) {
  const a = Math.abs(v);
  if (a === 0) return '0';
  const [scale, suffix] = SUFFIXES.find(([s]) => a >= s * 0.9999995) ?? SUFFIXES[SUFFIXES.length - 1];
  return Number((v / scale).toPrecision(6)) + suffix;
}

// Every top-level element: its name and its tokens as {at, end, text}, continuation lines included.
function elements(text) {
  const out = [];
  let at = 0, first = true, depth = 0, open = null;
  for (const raw of text.split('\n')) {
    const code = raw.split(/[;$]/)[0], lead = code.trimStart(), tokens = [...code.matchAll(/[^\s=]+|=/g)].map(m => ({at: at + m.index, end: at + m.index + m[0].length, text: m[0]}));
    const title = first && !/^[*.RCLKVIDMJQEGFHX]/i.test(lead);
    if (/^\.end\s*$/i.test(lead)) break;
    if (lead && !title && lead[0] !== '*') {
      if (lead[0] === '+') {
        if (tokens[0].text === '+') tokens.shift(); else { tokens[0].at++; tokens[0].text = tokens[0].text.slice(1); }
        open?.tokens.push(...tokens);
      } else {
        open = null;
        if (/^\.subckt\b/i.test(lead)) depth++;
        else if (/^\.ends\b/i.test(lead)) depth--;
        else if (lead[0] !== '.' && depth === 0) out.push(open = {name: tokens[0].text.toLowerCase(), tokens});
      }
    }
    at += raw.length + 1; first = false;
  }
  return out;
}

const VALUE_AT = {R: 3, C: 3, L: 3, K: 3, E: 5, G: 5, F: 4, H: 4};

// Set values by part name (r1, vdd, m1.w). Returns the new text and the names it could not find a place for.
export function setValues(text, values) {
  const found = elements(text), edits = [], missing = [];
  for (const [name, v] of Object.entries(values)) {
    const el = found.find(e => e.name === name), cut = name.lastIndexOf('.'), mos = el ? null : found.find(e => e.name === name.slice(0, cut) && e.name[0] === 'm');
    const num = spiceNumber(v), swap = t => edits.push([t.at, t.end, num]), after = (t, s) => edits.push([t.end, t.end, s]);
    if (mos) {
      const T = mos.tokens, k = T.findIndex((t, i) => t.text.toLowerCase() === name.slice(cut + 1) && T[i + 1]?.text === '=');
      if (k >= 0) swap(T[k + 2]); else after(T[T.length - 1], ` ${name.slice(cut + 1).toUpperCase()}=${num}`);
    } else if (el && 'vi'.includes(name[0])) {
      const T = el.tokens, dc = T.findIndex((t, i) => i > 2 && t.text.toLowerCase() === 'dc');
      const spot = dc >= 0 ? T[dc + (T[dc + 1]?.text === '=' ? 2 : 1)] : /^[-+.\d{]/.test(T[3]?.text ?? '') ? T[3] : null;
      if (spot) swap(spot); else after(T[2], ` DC ${num}`);
    } else if (el && el.tokens[VALUE_AT[name[0].toUpperCase()]]) swap(el.tokens[VALUE_AT[name[0].toUpperCase()]]);
    else missing.push(name);
  }
  for (const [a, b, s] of edits.sort((p, q) => q[0] - p[0])) text = text.slice(0, a) + s + text.slice(b);
  return {text, missing};
}
