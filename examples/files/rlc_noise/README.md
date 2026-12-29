# RLC Resonant Bandpass & Adjoint Thermal Noise

Small-signal Bode response and exact adjoint MNA transpose (`J^T lambda = e_out`) Johnson thermal noise spectral density around resonance.

**[Open in the ospice CRT oscilloscope](https://tjamescouch.github.io/ospice/#deck=%2A%20Series-Resonant%20RLC%20Bandpass%20Filter%20%28.AC%20Bode%20%2B%20Adjoint%20Noise%29%0AVin%20in%200%20DC%201.0%20AC%201%200%0AL1%20in%20mid%202.5m%0AC1%20mid%20out%201.013u%0ARload%20out%200%2045%0A.ac%20dec%2060%20100%20100k%0A.noise%20v%28out%29%20Vin%20dec%2060%20100%20100k%0A.end%0A)**

![RLC Resonant Bandpass & Adjoint Thermal Noise](rlc_noise.png)

```spice
* Series-Resonant RLC Bandpass Filter (.AC Bode + Adjoint Noise)
Vin in 0 DC 1.0 AC 1 0
L1 in mid 2.5m
C1 mid out 1.013u
Rload out 0 45
.ac dec 60 100 100k
.noise v(out) Vin dec 60 100 100k
.end
```
