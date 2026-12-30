"""{expressions}, .param cards and parameters of subcircuits, held to ngspice in both engines."""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent / "corpus"))
import corpus
import ospice

VALUES = """2^3^2 2**3**2 -2^2 2^-1 (-2)^3 (-2)^0.5 pow(-2,3) pwr(-2,3) 7/2 10k 1.5kohm 1e3u 2*3+4 2-3-4 8/2/2 3-2^2 2*-3 log(10) ln(10) log10(100) exp(1)
int(-2.7) nint(2.5) nint(3.5) floor(-2.5) ceil(2.2) min(1,2) max(1,2) sgn(-3) abs(-2) sqr(3) sqrt(2) 1>2?5:6 1>0?2>1?7:8:9 1<2 1<=1 1==1 1!=2 1<>2 1&&0 1||0 !1 ternary_fcn(1,2,3)
sin(1) cos(1) tan(1) asin(.5) acos(.5) atan(1) arctan(1) sinh(1) cosh(1) tanh(1) asinh(1) acosh(2) atanh(.5) {3} a a*{a-1} b c d""".split()
CELL = ".subckt S p R=1k K={R*2}\nR1 p q {R}\nR2 q 0 K\n.ends\nV1 a 0 3\nR0 a b 1k\n"
RUNS = {
    "values": ".param a=4 b='a*2' c = b+a d={b + a}\n" + "\n".join(f"V{i} n{i} 0 {{{e}}}" for i, e in enumerate(VALUES)) + "\n.op",
    "in any order": ".param b={a*2}\nV1 a 0 {b}\nR1 a 0 {r}\n.param a=3 r='b*1k'\n.op",
    "the last of two": ".param a=3\nV1 a 0 {a}\nR1 a 0 1k\n.param a=5\n.op",
    "without brackets": ".param rr=3k v = 2\nV1 a 0 v\nR1 a b rr\nR2 b 0 1k\n.op",
    "in every kind of place": ".param t=1m f=1k i=1e-14 w=10u\nV1 a 0 DC {t*1k} AC {t*2k} SIN(0 {t*1000} {f})\nR1 a b {1/t} TC1={t}\nC1 b 0 {t/10k} IC={t*100}\nD1 b 0 DM\n.model DM D(IS={i*2} N={1+t} RS = '2*5')\n"
        "M1 b b 0 0 MM W={w*2} L=w\n.model MM NMOS(VTO={t*700} KP=20u)\nE1 e 0 a b {f/500}\nR2 e 0 {f}\n.ac dec 3 {f/10} {f*10}\n.tran 20u 2m",
    "in a B source": ".param a=-2 g=3m\nV1 a 0 3\nR9 a 0 1k\nB1 b 0 V={a}*V(a)+{a*3}\nR1 b 0 1\nB2 c 0 V=3-a^2\nR2 c 0 1\nG1 d 0 VALUE={g*v(a)}\nR3 d 0 1\nE1 e 0 POLY(1) a 0 {a} {a*2}\nR4 e 0 1\n.op",
    "functions of a B source": "V1 a 0 -2.6\nV2 b 0 .4\n" + "\n".join(f"B{i} o{i} 0 V={e}\nR{i} o{i} 0 1k" for i, e in enumerate(
        "pwr(v(a),3) pwr(v(a),2) nint(v(a)) floor(v(a)) ceil(v(a)) ternary_fcn(v(a)>0,1,2) asin(v(b)) acos(v(b)) asinh(v(a)) atanh(v(b))".split())) + "\n.op\n.dc V2 -.5 .5 .1",
    # In a .dc sweep ngspice's time is the value swept, so it is compared with 9.
    "if and limit": ".param a=4 on=1\n" + "\n".join(f"V{i} n{i} 0 {{{e}}}" for i, e in enumerate(
        "limit(5,1,3) limit(0,1,3) limit(2,1,3) limit(1-5,-2,-1) limit(a,a,a) if(a>3,5,6) if(a<3,5,6) if(on,5,6) if(0,5,6) if(!on,a-1,a-2)*2 if(a>3&&a<5,if(a==4,7,8),9) IF(a>3||0,1,2)".split()))
        + "\nVs s 0 SIN(0 3 1k)\n" + "\n".join(f"B{i} o{i} 0 V={e}\nR{i} o{i} 0 1k" for i, e in enumerate(
        "limit(v(s),-1,2) 1-limit(v(s)-1,-a/2,on) if(v(s)>1,1,v(s)) if(v(s)>1&&time<9,2-v(s),v(s))*2 LIMIT(IF(v(s)<0,v(s)/2,v(s)),-1,1)".split()))
        + "\n.op\n.dc Vs -3.03 3 .1\n.tran 10u 1m",
    "functions": ".param g=7 x=9 z={f(1+2)}\nV1 a 0 3\nR0 a 0 1k\nV2 b 0 {f(2)+f(f(3))}\n.func f(x) {x*2}\n.func s(x, y) = {x-y}\n.func n() 'g'\n.func p(x) x**3+z\n.func max(a,b) {a-b}\n.func limit(q,l,h) {min(max(q,-l),h)}\n"
        "V3 c 0 {2*s(1,1-3)+n()}\nV4 d 0 {p(-2)}\nB5 e 0 V=2*s(1,1-v(a))+n()*p(-2)\nB6 f 0 V=max(v(a),f(x))\nB7 h 0 V=s(max(v(a),1),limit(1,2,3))\n.op\n.dc V1 -2 2 .5",
    "functions in subcircuits": ".param k=1\n.func f(x) {x*k}\n.func r(x) {x*v(c)}\nVc c 0 10\nBt t 0 V=r(1)\n.subckt S p k=2 m={f(3)}\nVq q 0 {f(3)+m}\nVc c 0 5\nB1 p 0 V=r(2)+f(1)\n.ends\n"
        ".subckt I q\nVi q 0 {f(3)}\n.ends\n.subckt O p\n.func f(x) {x*20}\n.subckt N q\nVn q 0 {f(3)}\n.ends\nX1 p I\nX2 n2 N\nR2 n2 0 1\n.ends\nX1 b S\nR1 b 0 1\nX2 o O\nR2 o 0 1\nV9 z 0 {f(3)}\nR9 z 0 1\n.op",
    "a subcircuit's own": CELL + "X1 b S\n.op",
    "one of them given": CELL + "X1 b S R=2k\n.op",
    "the other given": CELL + "X1 b S K = 5k\n.op",
    "given as an expression": ".param z=2k\n" + CELL + "X1 b S R={z * 2}\nX2 a S R=z K='z+1'\n.op",
    "given under its own name": ".param R=3k\n" + CELL + "X1 b S R={R}\n.op",
    "PARAMS:": CELL.replace("p R", "p PARAMS: R") + "X1 b S PARAMS: R=2k\n.op",
    ".param in one": ".param g=4k\n.subckt S p\n.param h={g*2} g=2k\nR1 p 0 {h}\n.ends\nV1 a 0 3\nR0 a b 1k\nX1 b S\nR9 a 0 {g}\n.op",
    "one inside another": ".subckt I p w=1k\nR1 p 0 {w}\n.ends\n.subckt O p w=3k\nX1 p I w={w*2}\nX2 p I\n.ends\nV1 a 0 3\nR0 a b 1k\nX1 b O\nX2 a O w=5k\n.op",
    "defined inside another": ".subckt O p\n.subckt I q\nR1 q 0 2k\n.ends I\nX1 p I\n.ends O\nV1 a 0 3\nR0 a b 1k\nX1 b O\n.op",
    "one name, three subcircuits": ".subckt L p\nR1 p 0 1k\n.ends\n.subckt T p\nX1 p L\n.ends\n.subckt P p\n.subckt L p\nR1 p 0 3k\n.ends\nX1 p L\n.ends\n.subckt Q p\n.subckt L p\nR1 p 0 5k\n.ends\nX1 p T\n.ends\n"
        "V1 a 0 3\nRb a b 1k\nX1 b P\nRc a c 1k\nX2 c T\nRd a d 1k\nX3 d Q\nRe a e 1k\nX4 e L\n.op",
    "tabs and spaces": ".subckt\tS   p\t  r=1k   k=2\nR1 p 0 {r*k}\n.ends\nV1 a 0 3\nR0 a b 1k\nX1    b\t S \t r=2k    k=3\n.op",
    "a model of each": ".subckt S p i=1e-14\nD1 p 0 DD\nQ1 p p 0 QQ\n.model DD D(IS={i})\n.model QQ NPN(IS={i/10} BF='i*1e16')\n.ends\nV1 a 0 3\nR0 a b 1k\nX1 b S\nR2 a c 1k\nX2 c S i=1e-10\n.op",
    "a model that hides one outside": ".model DD D(IS=1e-9)\n.subckt S p\nD1 p 0 DD\n.model DD D(IS=1e-14)\n.ends\nV1 a 0 3\nR0 a b 1k\nX1 b S\nR2 a c 1k\nD2 c 0 DD\n.op",
}


@pytest.mark.parametrize("what", RUNS)
def test_against_ngspice(what):
    for engine, r in corpus.judge(f"* {what}\n{RUNS[what]}\n.end\n").items():
        assert r["status"] == "ok", (engine, r["status"], r["detail"], r["ratio"])


BASE = "V1 a 0 1\nR1 a b 1k\n"
REFUSED = [
    ("R2 b 0 {nosuch}", "nosuch"), ("R2 b 0 {1/0}", "1/0"), ("R2 b 0 {sqrt(-1)}", "sqrt"), ("R2 b 0 {v(a)}", "v(a)"), ("R2 b 0 {time}", "time"), ("R2 b 0 {2 3}", "2 3"), ("R2 b 0 {1", "close"), ("R2 b 0 {1}k", "}k"),
    ("R2 b 0 {agauss(1,1,1)}", "agauss"), ("R2 b 0 {limit(5,1)}", "random"), ("B2 b 0 V=limit(v(a),1)", "random"),
    # Where LTspice and PSpice differ: 1 is below both bounds, and LTspice calls only what is above 0.5 true.
    ("R2 b 0 {limit(1,3,2)}", "above"), ("B2 b 0 V=limit(v(a),3,2)", "above"), ("B2 b 0 V=limit(v(a),0,v(a))", "fixed"), ("B2 b 0 V=limit(v(a),0,time)", "fixed"),
    ("B2 b 0 V=if(v(a),5,6)", "comparison"), ("B2 b 0 V=if(v(a) && v(a)>1,5,6)", "comparison"), ("R2 b 0 {if(0.3,5,6)}", "comparison"), ("R2 b 0 {if(-1,5,6)}", "comparison"), ("R2 b 0 {if(1,2)}", "if()"),
    (".param a={b} b={a}\nR2 b 0 1", "itself"), (".param a={nosuch}\nR2 b 0 1", "nosuch"), (".param 5\nR2 b 0 1", ".param"),
    (".param a=1 b = a + 1\nR2 b 0 1", "brackets"), (".param f(x)={x}\nR2 b 0 1", ".param"), (".subckt S p R=1k\nR1 p 0 {R}\n.ends\nX1 b S W=2k", "w"), (".subckt S p\nR1 p 0 {W}\n.ends\nX1 b S", "W"),
    (".func f(x) {x}\nR2 b 0 {f(1,2)}", "1 arguments"), (".func f(x) {x}\n.func f(x) {x+1}\nR2 b 0 {f(1)}", "twice"), (".func f(x) {x>0?f(x-1):1}\nR2 b 0 {f(3)}", "itself"), (".func f x\nR2 b 0 1", ".func"), (".func f(x,x) {x}\nR2 b 0 1", ".func"),
    (".func f(b) {v(b)*2}\nB2 c 0 V=f(3)", "cannot name a node"), (".func v(x) {x}\nR2 b 0 1", "v()"), (".func f(x) {nosuch*x}\nR2 b 0 {f(1)}", "nosuch"), (".subckt S p\n.func f(x) {x*2}\nR1 p 0 1k\n.ends\nX1 b S\nR2 b 0 {f(1)}", "f()"),
    (".subckt S p\nR1 p 0 1k\n.ends\n.subckt S p\nR1 p 0 2k\n.ends\nX1 b S", "twice"), (".ends\nR2 b 0 1", ".ends"), (".subckt S p\nR2 b 0 1", ".ends"), ("X1 b S", "'s'"),
]


@pytest.mark.parametrize("card,names", REFUSED)
def test_refused_by_name(card, names):
    for engine, command in corpus.ENGINES.items():
        status, detail, _ = corpus.engine(command, f"* refused\n{BASE}{card}\n.op\n.end\n")
        assert status == "refused" and names.lower() in detail.lower(), (engine, status, detail)


@pytest.mark.parametrize("engine", corpus.ENGINES)
def test_a_model_may_go_on_without_a_plus(engine):
    split = "t\nV1 a 0 3\nR1 a b 1k\n.model DD D(\nIS=1e-12 N=1.5\nRS=10\n)\nD1 b 0 DD\n.op\n.end\n"
    joined = split.replace("(\n", "(").replace("1.5\n", "1.5 ").replace("10\n)", "10)")
    got = [corpus.engine(corpus.ENGINES[engine], d) for d in (split, joined)]
    assert got[0][0] == "ok" and got[0][2]["op"][1] == got[1][2]["op"][1]
    # A bracket that is never closed does not take the next part with it.
    assert corpus.engine(corpus.ENGINES[engine], split.replace("\n)", ""))[2]["op"][1] == got[1][2]["op"][1]
