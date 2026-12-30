// Expressions of B sources: arithmetic on v(node), v(a,b), i(source), time and numbers, with exact derivatives.
//
//   const e = parse('min(max(v(in), -12), 12)', params);
//   const [value, slopes] = evaluate(e, (kind, name) => ..., time);    // slopes: Map of 'v:node' or 'i:source' to d value
//
// And of {expressions} and .param, whose names and numbers are known before anything runs: number('2 * r + 1k', params).
// src/expr.py is the same in Python. Functions, grouping (2^3^2 is 64) and corner cases are ngspice's, which differ between the two.
// if() and limit() are LTspice's and PSpice's, where those agree.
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
  asin: [Math.asin, x => 1 / Math.sqrt(1 - x * x)], acos: [Math.acos, x => -1 / Math.sqrt(1 - x * x)], asinh: [Math.asinh, x => 1 / Math.sqrt(1 + x * x)],
  acosh: [Math.acosh, x => 1 / Math.sqrt(x * x - 1)], atanh: [Math.atanh, x => 1 / (1 - x * x)], floor: [Math.floor, () => 0], ceil: [Math.ceil, () => 0],
  nint: [x => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; }, () => 0],                 // a half goes to the even one
  sgn: [Math.sign, () => 0], u: [x => 0.5 + 0.5 * Math.sign(x), () => 0], uramp: [x => Math.max(0, x), x => +(x > 0)],
};
const own = (o, k) => Object.prototype.hasOwnProperty.call(o, k);

// What only an {expression} has.
const CONSTANT = {int: [Math.trunc, () => 0], sqr: [x => x * x, x => 2 * x], arctan: FN1.atan};

// The value of an {expression} or of a .param.
export function number(text, params = {}) {
  const read = (kind, name) => { throw new Error(`Unsupported: '${text}' reads ${kind}(${name}), but a parameter is one number`); };
  try { return evaluate(parse(text, params, true), read, 0)[0]; } catch (e) {
    if (!(e instanceof RangeError)) throw e;
    throw new Error(`Cannot parse '${text}': ${e.message.replace(' in a B source', '')} has no value`);
  }
}

// .func name(a, b) {body}, as [the key it goes under, 'name()', and {args, body}]. The names that a parser is given have it so.
export function func(line) {
  const m = line.match(/^\.func\s+([a-z_]\w*)\s*\(([^()]*)\)\s*=?\s*(.+)$/i), args = m ? m[2].toLowerCase().trim().split(/[\s,]+/).filter(Boolean) : [];
  if (!m || !args.every(a => /^[a-z_]\w*$/.test(a)) || new Set(args).size < args.length) throw new Error(`Cannot parse .func, which is .func name(a, b) {expression}: ${line}`);
  if (/^[vi]$/i.test(m[1])) throw new Error(`Unsupported: ${m[1]}() reads the circuit and cannot be a .func: ${line}`);
  return [`${m[1].toLowerCase()}()`, {args, body: m[3]}];
}

// names is an object, or a function that gives a parameter's value or undefined.
// given: what the arguments of a .func stand for, in its body. within: the functions being worked out.
export function parse(text, names = {}, constant = false, given = {}, within = []) {
  const s = text.replace(/'([^']*)'/g, '($1)').replaceAll('{', '(').replaceAll('}', ')').trim().toLowerCase(), toks = [];
  const lookup = typeof names === 'function' ? names : k => (own(names, k) ? (k.endsWith('()') ? names[k] : Number(names[k])) : undefined);
  for (let at = 0; at < s.length;) {
    PROBE_AT.lastIndex = TOKEN.lastIndex = at;
    let m = PROBE_AT.exec(s);
    const hidden = m && [m[2], m[3]].find(n => n !== undefined && own(given, n));
    if (hidden) throw new Error(`Unsupported: ${within.at(-1)} reads ${m[0].trim()}, but its argument ${hidden} cannot name a node or a source`);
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
    for (let op; (op = take(...BINARY[level]));) left = {op: op === '/' && constant ? 'div' : op, args: [left, binary(level + 1)]};
    return left;
  };
  const unary = () => (take('-') ? {op: 'neg', args: [unary()]} : take('!') ? {op: '!', args: [unary()]} : take('+') ? unary() : power());
  const power = () => { let left = atom(); while (take('^', '**')) left = {op: '^', args: [constant ? {op: 'abs', args: [left]} : left, exponent()]};       // {(-2)^3} is 8 in ngspice
    return left; };
  const exponent = () => (take('-') ? {op: 'neg', args: [exponent()]} : atom());
  const atom = () => {
    const [kind, v] = toks[pos];
    if (kind === 'num' || kind === 'probe') { pos++; return v; }
    if (take('(')) { const e = ternary(); need(')'); return e; }
    if (kind !== 'name') throw new Error(`Cannot parse the expression '${text}': it is incomplete`);
    pos++;
    if (!take('(')) {
      if (own(given, v)) return given[v];
      if (v === 'time' && !constant) return {op: 'time'};
      const known = lookup(v);
      if (known !== undefined) return known;
      if (v === 'pi' || v === 'e') return v === 'pi' ? Math.PI : Math.E;
      throw new Error(`Unknown name '${v}' in the expression '${text}'`);
    }
    const args = [], called = `${v}()`, f = lookup(called);
    if (!take(')')) {
      do args.push(ternary()); while (take(','));
      need(')');
    }
    if (f) {
      if (args.length !== f.args.length) throw new Error(`Unsupported: ${called} takes ${f.args.length} arguments, not ${args.length}, in the expression '${text}'`);
      if (within.includes(called)) throw new Error(`Unsupported: .func ${called} calls itself`);
      return parse(f.body, names, constant, Object.fromEntries(f.args.map((a, i) => [a, args[i]])), [...within, called]);
    }
    if (((v === 'min' || v === 'max') && args.length === 2) || ((own(FN1, v) || (constant && own(CONSTANT, v))) && args.length === 1)) return {op: v, args};
    if (v === 'if' && args.length === 3) {
      if (!boolean(args[0])) throw new Error(`Unsupported: the condition of if() in '${text}' is no comparison, and simulators differ on which numbers are true: write it as one, such as v(a) > 0.5`);
      return {op: '?', args};
    }
    if (v === 'limit' && args.length === 3) {
      const [lo, hi] = args.slice(1).map(fixed);
      if (lo === null || hi === null) throw new Error(`Unsupported: a bound of limit() in '${text}' is no fixed number, and simulators differ where the lower one is above the upper: write min(max(x, lower), upper)`);
      if (lo > hi) throw new Error(`Unsupported: limit() in '${text}' has its lower bound ${lo} above its upper bound ${hi}, where simulators differ`);
      return {op: 'min', args: [{op: 'max', args: [args[0], lo]}, hi]};
    }
    if (v === 'limit' && args.length === 2) throw new Error(`Unsupported: limit() with 2 arguments in '${text}' is a random number in ngspice and is not defined elsewhere`);
    if (v === 'ternary_fcn' && args.length === 3) return {op: '?', args};
    if (v === 'pwr' && args.length === 2) {
      const size = {op: '^', args: [{op: 'abs', args: [args[0]]}, args[1]]};
      return constant ? size : {op: '*', args: [{op: 'sgn', args: [args[0]]}, size]};
    }
    if (v === 'pow' && args.length === 2) return {op: '^', args};
    throw new Error(`Unsupported function ${v}() with ${args.length} arguments in the expression '${text}'`);
  };
  const e = ternary();
  if (toks[pos][0] !== 'end') throw new Error(`Cannot parse the expression '${text}' past '${toks[pos][1]}'`);
  return e;
}

// Every probe {kind: 'v' or 'i', a, b} that the expression reads.
export const probes = e => (typeof e === 'number' ? [] : e.op === 'probe' ? [e] : (e.args ?? []).flatMap(probes));

const reads = e => typeof e !== 'number' && (e.op === 'probe' || e.op === 'time' || e.args.some(reads));
// The value of an expression that reads nothing, else null.
const fixed = e => {
  if (reads(e)) return null;
  try { return evaluate(e, () => NaN, NaN)[0]; } catch (err) { if (err instanceof RangeError) return null; throw err; }
};
// Whether e is true or false alike where any number but 0 is true (ngspice) and where one above 0.5 is (LTspice).
const boolean = e => {
  if (!reads(e)) { const v = fixed(e); return v !== null && (v === 0 || v > 0.5); }
  if (['&&', '||', '!'].includes(e.op)) return e.args.every(boolean);
  return ['==', '!=', '<>', '<', '>', '<=', '>='].includes(e.op) || (e.op === '?' && e.args.slice(1).every(boolean));
};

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
  if (own(FN1, op) || own(CONSTANT, op)) {
    const [f, slope] = FN1[op] ?? CONSTANT[op], y = real(f(x), `${op}(${x})`);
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
    case 'div': [v, a, b] = [x / y, 0, 0]; break;
    case '/': y = y || 1e-32; [v, a, b] = [x / y, 1 / y, -x / (y * y)]; break;
    default:                                              // a negative base has no real power in general: ngspice then raises its magnitude
      v = Number.isInteger(y) ? x ** y : Math.abs(x) ** y;
      a = x ? (y * v) / x : +(y === 1); b = x && dy.size ? v * Math.log(Math.abs(x)) : 0;
  }
  return [real(v, `${x} ${op} ${y}`), mix(a, dx, b, dy)];
}
