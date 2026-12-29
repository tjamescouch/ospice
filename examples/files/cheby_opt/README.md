# Differentiable 4th-Order Chebyshev Filter Sizing

Two Sallen-Key active filter stages automatically sized by `.optimize` (L-BFGS-B over adjoint sensitivities) to hit a 1 kHz, 1 dB-ripple Chebyshev passband and -48.4 dB stopband.

**[Open in the ospice CRT oscilloscope](https://tjamescouch.github.io/ospice/#deck=%2A%20Two%20Sallen-Key%20stages%20sized%20into%20a%201%20kHz%20Chebyshev%20low-pass%20with%201%20dB%20of%20ripple%0AVin%20in%200%20DC%200%20AC%201%0AR1%20in%20a%2010k%0AR2%20a%20b%2010k%0AC1%20a%20s%2010n%0AC2%20b%200%2010n%0AE1%20s%200%20b%20s%201e6%0AR3%20s%20c%2010k%0AR4%20c%20d%2010k%0AC3%20c%20out%2010n%0AC4%20d%200%2010n%0AE2%20out%200%20d%20out%201e6%0A.optimize%20C1%28100p..1u%29%20C2%28100p..1u%29%20C3%28100p..1u%29%20C4%28100p..1u%29%0A%2B%20target%20ac_db%28v%28out%29%2C%20300%29%3D0.868328%20ac_db%28v%28out%29%2C%20600%29%3D0.266144%0A%2B%20ac_db%28v%28out%29%2C%20900%29%3D0.940304%20ac_db%28v%28out%29%2C%201k%29%3D0%0A%2B%20ac_db%28v%28out%29%2C%201.5k%29%3D-20.58337%20ac_db%28v%28out%29%2C%203k%29%3D-48.355313%0A.ac%20dec%2040%2010%20100k%0A.end%0A)**

![Differentiable 4th-Order Chebyshev Filter Sizing](cheby_opt.png)

```spice
* Two Sallen-Key stages sized into a 1 kHz Chebyshev low-pass with 1 dB of ripple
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
```
