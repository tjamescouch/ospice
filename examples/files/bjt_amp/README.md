# 2N3904 Common-Emitter Audio Amplifier

Gummel-Poon NPN 2N3904 common-emitter voltage amplifier with emitter bypass capacitor (`Ce=47u`), boosting a 35 mV 2 kHz input sine wave to a high-gain inverted output swing.

**[Open in the ospice CRT oscilloscope](https://tjamescouch.github.io/ospice/#deck=%2A%20Gummel-Poon%202N3904%20Common-Emitter%20Audio%20Amplifier%0AVcc%20vcc%200%20DC%2012%0AVin%20in%200%20SIN%280%200.035%202k%29%0ARs%20in%20nb_in%20600%0ACin%20nb_in%20base%204.7u%0AR1%20vcc%20base%2047k%0AR2%20base%200%2010k%0ARc%20vcc%20out%203.9k%0ARe%20emit%200%201k%0ACe%20emit%200%2047u%0AQ1%20out%20base%20emit%20Q2N3904%0A.model%20Q2N3904%20NPN%28IS%3D6.734f%20BF%3D220%20BR%3D4%20VAF%3D74%20CJE%3D4.5p%20CJC%3D3.5p%20TF%3D0.3n%29%0A.tran%206u%202.0m%0A.end%0A)**

![2N3904 Common-Emitter Audio Amplifier](bjt_amp.png)

```spice
* Gummel-Poon 2N3904 Common-Emitter Audio Amplifier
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
```
