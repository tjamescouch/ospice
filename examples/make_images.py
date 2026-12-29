"""Generate the ospice example gallery decks, READMEs, and monochrome CRT oscilloscope PNGs.

    python examples/make_images.py
"""
from __future__ import annotations

import pathlib
import sys
import urllib.parse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import optimize  # noqa: E402
import ospice    # noqa: E402

FILES_DIR = ROOT / "examples" / "files"

EXAMPLES = [
    {
        "id": "bridge_zener",
        "title": "Full-Wave Diode Bridge + 5.1 V Zener Regulator",
        "analysis": ".tran",
        "summary": "Four Shockley rectifier diodes (`sel/devices.sel`) feed a 33 uF filter capacitor and a reverse-breakdown 5.1 V Zener shunt regulator (`BV=5.1 IBV=2m`), holding `v(out)` rock-steady under load.",
        "deck": """* Full-Wave Diode Bridge + 5.1V Zener Shunt Regulator
Vin ac_p ac_n SIN(0 9.5 120)
Rsrc ac_p n1 10
Rgnd ac_n 0 0.01
D1 n1 rect DRECT
D2 0 ac_n DRECT
D3 ac_n rect DRECT
D4 0 n1 DRECT
Cfilt rect 0 33u
Rreg rect out 180
Dz 0 out DZ5V1
Rload out 0 1.5k
.model DRECT D(IS=1e-14 N=1.05 CJO=12p)
.model DZ5V1 D(IS=1e-14 N=1.02 BV=5.1 IBV=2m)
.tran 80u 25m
.end
""",
    },
    {
        "id": "mos_curves",
        "title": "NMOS Output Curve-Tracer Family",
        "analysis": "2D .dc",
        "summary": "Nested 2D `.dc` sweep across `Vds` (0 to 4 V) and `Vgs` (1.1 to 2.7 V) tracing triode-to-saturation drain current curves with channel-length modulation (`LAMBDA=0.04`).",
        "deck": """* NMOS I_D vs V_DS Curve Tracer Family (2D Nested .DC Sweep)
Vds drain 0 DC 3.0
Vgs gate 0 DC 2.5
Mn drain gate 0 0 NMOS1 W=20u L=1u
.model NMOS1 NMOS(VTO=0.7 KP=160u LAMBDA=0.04)
.dc Vds 0 4.0 0.08 Vgs 1.1 2.7 0.4
.end
""",
    },
    {
        "id": "ring_osc",
        "title": "3-Stage CMOS Subcircuit Ring Oscillator",
        "analysis": ".tran + .ic",
        "summary": "Three hierarchical `.subckt INV` stages with gate-drain overlap capacitances self-start from `.ic` and settle into a rail-to-rail GHz limit cycle.",
        "deck": """* 3-Stage CMOS Subcircuit Ring Oscillator (Self-Starting via .IC)
.subckt INV in out vdd
Mp out in vdd vdd PM W=20u L=1u
Mn out in 0 0 NM W=10u L=1u
.ends
Vdd vdd 0 DC 3.3
X1 n1 n2 vdd INV
X2 n2 n3 vdd INV
X3 n3 n1 vdd INV
C1 n1 0 35f
C2 n2 0 35f
C3 n3 0 35f
.model NM NMOS(VTO=0.6 KP=190u LAMBDA=0.02 CGS=12f CGD=6f)
.model PM PMOS(VTO=-0.6 KP=95u LAMBDA=0.02 CGS=16f CGD=8f)
.ic V(n1)=0.2 V(n2)=3.1
.tran 0.03n 8n
.end
""",
    },
    {
        "id": "bjt_amp",
        "title": "2N3904 Common-Emitter Audio Amplifier",
        "analysis": ".tran",
        "summary": "Gummel-Poon NPN 2N3904 common-emitter voltage amplifier with emitter bypass capacitor (`Ce=47u`), boosting a 35 mV 2 kHz input sine wave to a high-gain inverted output swing.",
        "deck": """* Gummel-Poon 2N3904 Common-Emitter Audio Amplifier
Vcc vcc 0 DC 12
Vin in 0 SIN(0 0.035 2k)
Rs in nb_in 600
Cin nb_in base 4.7u
R1 vcc base 47k
R2 base 0 10k
Rc vcc out 3.9k
Re emit 0 1k
Ce emit 0 47u
Q1 out base emit Q2N3904
.model Q2N3904 NPN(IS=6.734f BF=220 BR=4 VAF=74 CJE=4.5p CJC=3.5p TF=0.3n)
.tran 6u 2.0m
.end
""",
    },
    {
        "id": "rlc_noise",
        "title": "RLC Resonant Bandpass & Adjoint Thermal Noise",
        "analysis": ".ac + .noise",
        "summary": "Small-signal Bode response and exact adjoint MNA transpose (`J^T lambda = e_out`) Johnson thermal noise spectral density around resonance.",
        "deck": """* Series-Resonant RLC Bandpass Filter (.AC Bode + Adjoint Noise)
Vin in 0 DC 1.0 AC 1 0
L1 in mid 2.5m
C1 mid out 1.013u
Rload out 0 45
.ac dec 60 100 100k
.noise v(out) Vin dec 60 100 100k
.end
""",
    },
    {
        "id": "cheby_opt",
        "title": "Differentiable 4th-Order Chebyshev Filter Sizing",
        "analysis": ".optimize + .ac",
        "summary": "Two Sallen-Key active filter stages automatically sized by `.optimize` (L-BFGS-B over adjoint sensitivities) to hit a 1 kHz, 1 dB-ripple Chebyshev passband and -48.4 dB stopband.",
        "deck": """* Two Sallen-Key stages sized into a 1 kHz Chebyshev low-pass with 1 dB of ripple
Vin in 0 DC 0 AC 1
R1 in a 10k
R2 a b 10k
C1 a s 10n
C2 b 0 10n
E1 s 0 b s 1e6
R3 s c 10k
R4 c d 10k
C3 c out 10n
C4 d 0 10n
E2 out 0 d out 1e6
.optimize C1(100p..1u) C2(100p..1u) C3(100p..1u) C4(100p..1u)
+ target ac_db(v(out), 300)=0.868328 ac_db(v(out), 600)=0.266144
+ ac_db(v(out), 900)=0.940304 ac_db(v(out), 1k)=0
+ ac_db(v(out), 1.5k)=-20.58337 ac_db(v(out), 3k)=-48.355313
.ac dec 40 10 100k
.end
""",
    },
]


def style_crt_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#030405")
    for sp in ax.spines.values():
        sp.set_color("#2c2f36")
        sp.set_linewidth(1.0)
    ax.grid(True, which="major", color="#191b1f", linewidth=0.8)
    ax.grid(True, which="minor", color="#111216", linewidth=0.5, linestyle=":")
    ax.tick_params(colors="#71717a", labelsize=7.5)
    ax.xaxis.label.set_color("#a1a1aa")
    ax.yaxis.label.set_color("#a1a1aa")
    ax.title.set_color("#f4f4f5")


def plot_phosphor(ax: plt.Axes, x: np.ndarray, y: np.ndarray, color: str = "#ffffff", ls: str = "-", lw: float = 1.4, label: str | None = None) -> None:
    ax.plot(x, y, color=color, linestyle=ls, linewidth=lw * 3.2, alpha=0.14)
    ax.plot(x, y, color=color, linestyle=ls, linewidth=lw * 1.8, alpha=0.32)
    ax.plot(x, y, color=color, linestyle=ls, linewidth=lw, alpha=0.96, label=label)


def main() -> None:
    FILES_DIR.mkdir(parents=True, exist_ok=True)
    for ex in EXAMPLES:
        d = FILES_DIR / ex["id"]
        d.mkdir(parents=True, exist_ok=True)
        deck_text = ex["deck"].strip() + "\n"
        (d / f"{ex['id']}.cir").write_text(deck_text)

        fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=160)
        fig.patch.set_facecolor("#000000")
        style_crt_ax(ax)

        if ex["id"] == "cheby_opt":
            from dataclasses import replace
            parsed0 = ospice.parse_deck(deck_text)
            sized_deck, _ = optimize.optimize(parsed0)
            res = ospice.simulate(replace(sized_deck, optimize=None))
            res0 = ospice.simulate(replace(parsed0, optimize=None))
            ac0, ac1 = res0["ac"], res["ac"]
            db0 = 20.0 * np.log10(np.maximum(1e-30, np.abs(ac0["traces"]["v(out)"])))
            db1 = 20.0 * np.log10(np.maximum(1e-30, np.abs(ac1["traces"]["v(out)"])))
            ax.set_xscale("log")
            plot_phosphor(ax, ac0["freq"], db0, color="#71717a", ls="--", lw=1.1, label="unsized")
            plot_phosphor(ax, ac1["freq"], db1, color="#ffffff", lw=1.5, label="sized (.optimize)")
            ax.set_ylim(-60, 6)
            ax.set_xlabel("Frequency (Hz)", fontsize=8)
            ax.set_ylabel("Gain (dB)", fontsize=8)
            ax.legend(frameon=False, fontsize=7.5, labelcolor="#d4d4d8")
        else:
            res = ospice.simulate(deck_text)
            p = res["primary"]
            if ex["id"] == "bridge_zener":
                t_ms = np.asarray(p["time"]) * 1e3
                plot_phosphor(ax, t_ms, p["traces"]["v(ac_p)"], color="#71717a", ls="--", lw=1.0, label="v(ac_p)")
                plot_phosphor(ax, t_ms, p["traces"]["v(rect)"], color="#a1a1aa", lw=1.2, label="v(rect)")
                plot_phosphor(ax, t_ms, p["traces"]["v(out)"], color="#ffffff", lw=1.6, label="v(out) 5.1V")
                ax.set_xlabel("Time (ms)", fontsize=8)
                ax.set_ylabel("Voltage (V)", fontsize=8)
                ax.legend(frameon=False, fontsize=7.2, labelcolor="#d4d4d8", loc="lower right")
            elif ex["id"] == "mos_curves":
                xs = np.asarray(p["sweep"])
                for idx, c in enumerate(p["curves"]):
                    lum = int(125 + 130 * idx / max(1, len(p["curves"]) - 1))
                    col = f"#{lum:02x}{lum:02x}{lum:02x}"
                    id_ma = -np.asarray(c["traces"]["i(vds)"]) * 1e3
                    plot_phosphor(ax, xs, id_ma, color=col, lw=1.35)
                ax.set_xlabel("V_DS (V)", fontsize=8)
                ax.set_ylabel("I_D (mA)", fontsize=8)
            elif ex["id"] == "ring_osc":
                t_ns = np.asarray(p["time"]) * 1e9
                plot_phosphor(ax, t_ns, p["traces"]["v(n1)"], color="#ffffff", lw=1.45, label="v(n1)")
                plot_phosphor(ax, t_ns, p["traces"]["v(n2)"], color="#a1a1aa", ls="--", lw=1.2, label="v(n2)")
                plot_phosphor(ax, t_ns, p["traces"]["v(n3)"], color="#71717a", ls=":", lw=1.1, label="v(n3)")
                ax.set_xlabel("Time (ns)", fontsize=8)
                ax.set_ylabel("Voltage (V)", fontsize=8)
            elif ex["id"] == "bjt_amp":
                t_ms = np.asarray(p["time"]) * 1e3
                plot_phosphor(ax, t_ms, np.asarray(p["traces"]["v(in)"]) * 20.0 + 6.5, color="#71717a", ls="--", lw=1.1, label="20×v(in) + 6.5V")
                plot_phosphor(ax, t_ms, p["traces"]["v(out)"], color="#ffffff", lw=1.5, label="v(out)")
                ax.set_xlabel("Time (ms)", fontsize=8)
                ax.set_ylabel("Voltage (V)", fontsize=8)
                ax.legend(frameon=False, fontsize=7.2, labelcolor="#d4d4d8", loc="lower right")
            elif ex["id"] == "rlc_noise":
                ac = res["ac"]
                db = 20.0 * np.log10(np.maximum(1e-30, np.abs(ac["traces"]["v(out)"])))
                ax.set_xscale("log")
                plot_phosphor(ax, ac["freq"], db, color="#ffffff", lw=1.5, label="|H(jω)| dB")
                ax.set_xlabel("Frequency (Hz)", fontsize=8)
                ax.set_ylabel("Magnitude (dB)", fontsize=8)

        ax.set_title(f"{ex['id']}  ({ex['analysis']})", fontsize=8.8, pad=7, fontfamily="monospace")
        fig.tight_layout(pad=0.9)
        png_path = d / f"{ex['id']}.png"
        fig.savefig(png_path, facecolor="#000000")
        plt.close(fig)

        live_url = "https://tjamescouch.github.io/ospice/#deck=" + urllib.parse.quote(deck_text)
        readme = (
            f"# {ex['title']}\n\n"
            f"{ex['summary']}\n\n"
            f"**[Open in the ospice CRT oscilloscope]({live_url})**\n\n"
            f"![{ex['title']}]({ex['id']}.png)\n\n"
            f"```spice\n{deck_text}```\n"
        )
        (d / "README.md").write_text(readme)
        print(f"wrote {png_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
