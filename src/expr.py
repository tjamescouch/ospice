"""Expressions of B sources: arithmetic on v(node), v(a,b), i(source), time and numbers, with exact derivatives.

    e = parse("min(max(v(in), -12), 12)", params)
    value, slopes = evaluate(e, lambda kind, name: ..., time)     # slopes: {("v", node) or ("i", source): d value}

viewer/expr.mjs is the same in JavaScript.
"""
from __future__ import annotations

import math
import re
from typing import Any, Callable

TOKEN = re.compile(r"\s*(?:((?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)([a-z]*)|([a-z_][\w.#]*)|(\*\*|&&|\|\||[<>=!]=|<>|[-+*/^()<>?:,!]))", re.I)
PROBE = re.compile(r"\s*([vi])\s*\(\s*([^\s,()]+)\s*(?:,\s*([^\s,()]+)\s*)?\)", re.I)
SUFFIX = (("meg", 1e6), ("mil", 25.4e-6), ("t", 1e12), ("g", 1e9), ("k", 1e3), ("m", 1e-3), ("u", 1e-6), ("n", 1e-9), ("p", 1e-12), ("f", 1e-15))
BINARY = [["||"], ["&&"], ["==", "!=", "<>"], ["<", ">", "<=", ">="], ["+", "-"], ["*", "/"]]
_sign = lambda x: float((x > 0.0) - (x < 0.0))
_exp = lambda x: math.exp(min(x, 700.0))
# Each function of one argument with its derivative.
FN1: dict[str, tuple[Callable[[float], float], Callable[[float], float]]] = {
    "abs": (abs, _sign), "sqrt": (math.sqrt, lambda x: 0.5 / max(1e-150, math.sqrt(x))),
    "exp": (_exp, _exp), "ln": (math.log, lambda x: 1.0 / x), "log": (math.log, lambda x: 1.0 / x),
    "log10": (math.log10, lambda x: 1.0 / (x * math.log(10.0))),
    "sin": (math.sin, math.cos), "cos": (math.cos, lambda x: -math.sin(x)), "tan": (math.tan, lambda x: 1.0 + math.tan(x) ** 2),
    "atan": (math.atan, lambda x: 1.0 / (1.0 + x * x)), "sinh": (math.sinh, math.cosh), "cosh": (math.cosh, math.sinh),
    "tanh": (math.tanh, lambda x: 1.0 - math.tanh(x) ** 2), "sgn": (_sign, lambda x: 0.0),
    "u": (lambda x: 0.5 + 0.5 * _sign(x), lambda x: 0.0), "uramp": (lambda x: max(0.0, x), lambda x: float(x > 0.0)),
}


def parse(text: str, params: dict[str, float]) -> Any:
    toks: list[tuple[str, Any]] = []
    at, s = 0, text.strip().lower()
    while at < len(s):
        if m := PROBE.match(s, at):
            toks.append(("probe", ("probe", *m.groups())))
            at = m.end()
            continue
        m = TOKEN.match(s, at)
        if not m:
            raise ValueError(f"Cannot parse the expression {text!r} at {s[at:at + 12]!r}")
        if m.group(1):
            toks.append(("num", float(m.group(1)) * next((v for k, v in SUFFIX if m.group(2).startswith(k)), 1.0)))
        else:
            toks.append(("name", m.group(3)) if m.group(3) else ("op", m.group(4)))
        at = m.end()
    toks.append(("end", ""))
    pos = 0

    def take(*ops: str) -> str | None:
        nonlocal pos
        if toks[pos][0] == "op" and toks[pos][1] in ops:
            pos += 1
            return toks[pos - 1][1]
        return None

    def need(op: str) -> None:
        if not take(op):
            raise ValueError(f"Cannot parse the expression {text!r}: it needs a {op!r}")

    def ternary() -> Any:
        c = binary(0)
        if not take("?"):
            return c
        a = ternary()
        need(":")
        return ("?", c, a, ternary())

    def binary(level: int) -> Any:
        if level == len(BINARY):
            return unary()
        left = binary(level + 1)
        while op := take(*BINARY[level]):
            left = (op, left, binary(level + 1))
        return left

    def unary() -> Any:
        if take("-"):
            return ("neg", unary())
        if take("!"):
            return ("!", unary())
        return unary() if take("+") else power()

    def power() -> Any:
        left = atom()                # from the left, as in ngspice: 2^3^2 is 64
        while take("^", "**"):
            left = ("^", left, exponent())
        return left

    def exponent() -> Any:
        return ("neg", exponent()) if take("-") else atom()

    def atom() -> Any:
        nonlocal pos
        kind, v = toks[pos]
        if kind in ("num", "probe"):
            pos += 1
            return v
        if take("("):
            e = ternary()
            need(")")
            return e
        if kind != "name":
            raise ValueError(f"Cannot parse the expression {text!r}: it is incomplete")
        pos += 1
        if not take("("):
            if v == "time":
                return ("time",)
            if v in params:
                return float(params[v])
            if v in ("pi", "e"):
                return getattr(math, v)
            raise ValueError(f"Unknown name {v!r} in the expression {text!r}")
        args = [ternary()]
        while take(","):
            args.append(ternary())
        need(")")
        if v in ("min", "max") and len(args) == 2 or v in FN1 and len(args) == 1:
            return (v, *args)
        if v == "pow" and len(args) == 2:
            return ("^", *args)
        raise ValueError(f"Unsupported function {v}() with {len(args)} arguments in the expression {text!r}")

    e = ternary()
    if toks[pos][0] != "end":
        raise ValueError(f"Cannot parse the expression {text!r} past {toks[pos][1]!r}")
    return e


def probes(e: Any) -> list[tuple[str, str, str | None]]:
    """Every (v or i, name, second node) that the expression reads."""
    if not isinstance(e, tuple):
        return []
    return [e[1:]] if e[0] == "probe" else [p for a in e[1:] for p in probes(a)]


Slopes = dict[tuple[str, str], float]


def evaluate(e: Any, read: Callable[[str, str], float], time: float) -> tuple[float, Slopes]:
    if not isinstance(e, tuple):
        return e, {}
    op, *args = e
    if op == "time":
        return time, {}
    if op == "probe":
        kind, a, b = args
        if b is None:
            return read(kind, a), {(kind, a): 1.0}
        return read(kind, a) - read(kind, b), {(kind, a): 1.0, (kind, b): -1.0} if a != b else {}
    if op == "?":
        return evaluate(args[1] if evaluate(args[0], read, time)[0] != 0.0 else args[2], read, time)
    x, dx = evaluate(args[0], read, time)
    if op == "neg":
        return -x, {k: -d for k, d in dx.items()}
    if op == "!":
        return float(x == 0.0), {}
    if op in FN1:
        f, slope = FN1[op]
        try:
            y, g = f(x), slope(x) if dx else 0.0
        except (ValueError, ZeroDivisionError, OverflowError) as err:
            raise ArithmeticError(f"{op}({x:g}) in a B source") from err
        return y, {k: g * d for k, d in dx.items()}
    y, dy = evaluate(args[1], read, time)
    if op == "min":
        return (x, dx) if x <= y else (y, dy)
    if op == "max":
        return (x, dx) if x >= y else (y, dy)
    if op in ("==", "!=", "<>", "<", ">", "<=", ">=", "&&", "||"):
        return float({"==": x == y, "!=": x != y, "<>": x != y, "<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y,
                      "&&": x != 0.0 and y != 0.0, "||": x != 0.0 or y != 0.0}[op]), {}
    try:
        if op in "+-":
            v, a, b = (x + y, 1.0, 1.0) if op == "+" else (x - y, 1.0, -1.0)
        elif op == "*":
            v, a, b = x * y, y, x
        elif op == "/":
            y = y or 1e-32        # as in ngspice
            v, a, b = x / y, 1.0 / y, -x / (y * y)
        else:                    # a negative base has no real power in general: ngspice then raises its magnitude
            v = x ** y if y == round(y) else abs(x) ** y
            a, b = (y * v / x if x else float(y == 1.0)), v * math.log(abs(x)) if x and dy else 0.0
    except (ZeroDivisionError, OverflowError) as err:
        raise ArithmeticError(f"{x:g} {op} {y:g} in a B source") from err
    return v, {k: a * dx.get(k, 0.0) + b * dy.get(k, 0.0) for k in {**dx, **dy}}
