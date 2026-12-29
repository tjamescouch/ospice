# NMOS Output Curve-Tracer Family

Nested 2D `.dc` sweep across `Vds` (0 to 4 V) and `Vgs` (1.1 to 2.7 V) tracing triode-to-saturation drain current curves with channel-length modulation (`LAMBDA=0.04`).

**[Open in the ospice CRT oscilloscope](https://tjamescouch.github.io/ospice/#deck=%2A%20NMOS%20I_D%20vs%20V_DS%20Curve%20Tracer%20Family%20%282D%20Nested%20.DC%20Sweep%29%0AVds%20drain%200%20DC%203.0%0AVgs%20gate%200%20DC%202.5%0AMn%20drain%20gate%200%200%20NMOS1%20W%3D20u%20L%3D1u%0A.model%20NMOS1%20NMOS%28VTO%3D0.7%20KP%3D160u%20LAMBDA%3D0.04%29%0A.dc%20Vds%200%204.0%200.08%20Vgs%201.1%202.7%200.4%0A.end%0A)**

![NMOS Output Curve-Tracer Family](mos_curves.png)

```spice
* NMOS I_D vs V_DS Curve Tracer Family (2D Nested .DC Sweep)
Vds drain 0 DC 3.0
Vgs gate 0 DC 2.5
Mn drain gate 0 0 NMOS1 W=20u L=1u
.model NMOS1 NMOS(VTO=0.7 KP=160u LAMBDA=0.04)
.dc Vds 0 4.0 0.08 Vgs 1.1 2.7 0.4
.end
```
