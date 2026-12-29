// Expressions of B sources: arithmetic on v(node), v(a,b), i(source), time and numbers, with exact derivatives.
//
//   const e = parse('min(max(v(in), -12), 12)', params);
//   const [value, slopes] = evaluate(e, (kind, name) => ..., time);    // slopes: Map of 'v:node' or 'i:source' to d value
//
// src/expr.py is the same in Python. Functions, grouping (2^3^2 is 64) and x/0 are ngspice's.
const TOKEN = /\s*(?:((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z]*)|([a-z_][\w.#]*)|(\*\*|&&|\|\||[<>=!]=|<>|[-+*/^()<>?:,!]))/y;
export const PROBE = '([vi])\\s*\\(\\s*([^\\s,()]+)\\s*(?:,\\s*([^\\s,()]+)\\s*)?\\)';
const PROBE_AT = new RegExp(`\\s*${PROBE}`, 'y');
const SUFFIX = [['meg', 1e6], ['mil', 25.4e-6], ['t', 1e12], ['g', 1e9], ['k', 1e3], ['m', 1e-3], ['u', 1e-6], ['n', 1e-9], ['p', 1e-12], ['f', 1e-15]];
const BINARY = [['||'], ['&&'], ['==', '!=', '<>'], ['<', '>', '<=', '>='], ['+', '-'], ['*', '/']];
const exp = x => Math.exp(Math.min(x, 700));
// Each function of one argument with its derivative.
const FN1 = {
  abs: [Math.abs, Math.sign], sqrt: [Math.sqrt, x => 0.5 / Math.max(1e-150, Math.sqrt(x))], exp: [exp, exp],
  ln: [Math.log, x => 1 / x], log: [Math.log, x => 1 / x], log10: [Math.log10, x => 1 / (x * Math.LN10)],
  sin: [Math.sin, Math.cos], cos: [Math.cos, x => -Math.sin(x)], tan: [Math.tan, x => 1 + Math.tan(x) ** 2], atan: [Math.atan, x => 1 / (1 + x * x)],
  sinh: [Math.sinh, Math.cosh], cosh: [Math.cosh, Math.sinh], tanh: [Math.tanh, x => 1 - Math.tanh(x) ** 2],
  sgn: [Math.sign, () => 0], u: [x => 0.5 + 0.5 * Math.sign(x), () => 0], uramp: [x => Math.max(0, x), x => +(x > 0)],
};
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

export function parse(text, params = {}) {
  const s = text.trim().toLowerCase(), toks = [];
  for (let at = 0; at < s.length;) {
    PROBE_AT.lastIndex = TOKEN.lastIndex = at;
    let m = PROBE_AT.exec(s);
    if (m) { toks.push(['probe', {op: 'probe', kind: m[1], a: m[2], b: m[3] ?? null}]); at = PROBE_AT.lastIndex; continue; }
    m = TOKEN.exec(s);
    if (!m) throw new Error(`Cannot parse the expression '${text}' at '${s.slice(at, at + 12)}'`);
    if (m[1]) toks.push(['num', Number(m[1]) * (SUFFIX.find(([k]) => m[2].startsWith(k))?.[1] ?? 1)]);
    else toks.push(m[3] ? ['name', m[3]] : ['op', m[4]]);
    at = TOKEN.lastIndex;
  }
  toks.push(['end', '']);
  let pos = 0;
  const take = (...ops) => (toks[pos][0] === 'op' && ops.includes(toks[pos][1]) ? toks[pos++][1] : null);
  const need = op => { if (!take(op)) throw new Error(`Cannot parse the expression '${text}': it needs a '${op}'`); };
  const ternary = () => {
    const c = binary(0);
    if (!take('?')) return c;
    const a = ternary();
    need(':');
    return {op: '?', args: [c, a, ternary()]};
  };
  const binary = level => {
    if (level === BINARY.length) return unary();
    let left = binary(level + 1);
    for (let op; (op = take(...BINARY[level]));) left = {op, args: [left, binary(level + 1)]};
    return left;
  };
  const unary = () => (take('-') ? {op: 'neg', args: [unary()]} : take('!') ? {op: '!', args: [unary()]} : take('+') ? unary() : power());
  const power = () => { let left = atom(); while (take('^', '**')) left = {op: '^', args: [left, exponent()]}; return left; };
  const exponent = () => (take('-') ? {op: 'neg', args: [exponent()]} : atom());
  const atom = () => {
    const [kind, v] = toks[pos];
    if (kind === 'num' || kind === 'probe') { pos++; return v; }
    if (take('(')) { const e = ternary(); need(')'); return e; }
    if (kind !== 'name') throw new Error(`Cannot parse the expression '${text}': it is incomplete`);
    pos++;
    if (!take('(')) {
      if (v === 'time') return {op: 'time'};
      if (own(params, v)) return Number(params[v]);
      if (v === 'pi' || v === 'e') return v === 'pi' ? Math.PI : Math.E;
      throw new Error(`Unknown name '${v}' in the expression '${text}'`);
    }
    const args = [ternary()];
    while (take(',')) args.push(ternary());
    need(')');
    if (((v === 'min' || v === 'max') && args.length === 2) || (own(FN1, v) && args.length === 1)) return {op: v, args};
    if (v === 'pow' && args.length === 2) return {op: '^', args};
    throw new Error(`Unsupported function ${v}() with ${args.length} arguments in the expression '${text}'`);
  };
  const e = ternary();
  if (toks[pos][0] !== 'end') throw new Error(`Cannot parse the expression '${text}' past '${toks[pos][1]}'`);
  return e;
}

// Every probe {kind: 'v' or 'i', a, b} that the expression reads.
export const probes = e => (typeof e === 'number' ? [] : e.op === 'probe' ? [e] : (e.args ?? []).flatMap(probes));

const NONE = new Map();
const mix = (a, da, b, db) => {
  const out = new Map();
  for (const [k, d] of da) out.set(k, a * d);
  for (const [k, d] of db) out.set(k, (out.get(k) ?? 0) + b * d);
  return out;
};

export function evaluate(e, read, time) {
  if (typeof e === 'number') return [e, NONE];
  const {op, args} = e;
  if (op === 'time') return [time, NONE];
  if (op === 'probe') {
    const {kind, a, b} = e;
    if (b === null) return [read(kind, a), new Map([[`${kind}:${a}`, 1]])];
    return [read(kind, a) - read(kind, b), a === b ? NONE : new Map([[`${kind}:${a}`, 1], [`${kind}:${b}`, -1]])];
  }
  if (op === '?') return evaluate(args[evaluate(args[0], read, time)[0] !== 0 ? 1 : 2], read, time);
  const [x, dx] = evaluate(args[0], read, time);
  if (op === 'neg') return [-x, mix(-1, dx, 0, NONE)];
  if (op === '!') return [+(x === 0), NONE];
  const real = (v, what) => { if (!Number.isFinite(v)) throw new RangeError(`${what} in a B source`); return v; };
  if (own(FN1, op)) {
    const [f, slope] = FN1[op], y = real(f(x), `${op}(${x})`);
    return [y, dx.size ? mix(real(slope(x), `slope of ${op}(${x})`), dx, 0, NONE) : NONE];
  }
  const [y0, dy] = evaluate(args[1], read, time);
  let y = y0, v, a, b;
  if (op === 'min') return x <= y ? [x, dx] : [y, dy];
  if (op === 'max') return x >= y ? [x, dx] : [y, dy];
  switch (op) {
    case '==': return [+(x === y), NONE];
    case '!=': case '<>': return [+(x !== y), NONE];
    case '<': return [+(x < y), NONE];
    case '>': return [+(x > y), NONE];
    case '<=': return [+(x <= y), NONE];
    case '>=': return [+(x >= y), NONE];
    case '&&': return [+(x !== 0 && y !== 0), NONE];
    case '||': return [+(x !== 0 || y !== 0), NONE];
    case '+': [v, a, b] = [x + y, 1, 1]; break;
    case '-': [v, a, b] = [x - y, 1, -1]; break;
    case '*': [v, a, b] = [x * y, y, x]; break;
    case '/': y = y || 1e-32; [v, a, b] = [x / y, 1 / y, -x / (y * y)]; break;
    default:                                              // a negative base has no real power in general: ngspice then raises its magnitude
      v = Number.isInteger(y) ? x ** y : Math.abs(x) ** y;
      a = x ? (y * v) / x : +(y === 1); b = x && dy.size ? v * Math.log(Math.abs(x)) : 0;
  }
  return [real(v, `${x} ${op} ${y}`), mix(a, dx, b, dy)];
}
