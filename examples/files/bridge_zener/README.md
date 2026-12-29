# Full-Wave Diode Bridge + 5.1 V Zener Regulator

Four Shockley rectifier diodes (`sel/devices.sel`) feed a 33 uF filter capacitor and a reverse-breakdown 5.1 V Zener shunt regulator (`BV=5.1 IBV=2m`), holding `v(out)` rock-steady under load.

**[Open in the ospice CRT oscilloscope](https://tjamescouch.github.io/ospice/#deck=%2A%20Full-Wave%20Diode%20Bridge%20%2B%205.1V%20Zener%20Shunt%20Regulator%0AVin%20ac_p%20ac_n%20SIN%280%209.5%20120%29%0ARsrc%20ac_p%20n1%2010%0ARgnd%20ac_n%200%200.01%0AD1%20n1%20rect%20DRECT%0AD2%200%20ac_n%20DRECT%0AD3%20ac_n%20rect%20DRECT%0AD4%200%20n1%20DRECT%0ACfilt%20rect%200%2033u%0ARreg%20rect%20out%20180%0ADz%200%20out%20DZ5V1%0ARload%20out%200%201.5k%0A.model%20DRECT%20D%28IS%3D1e-14%20N%3D1.05%20CJO%3D12p%29%0A.model%20DZ5V1%20D%28IS%3D1e-14%20N%3D1.02%20BV%3D5.1%20IBV%3D2m%29%0A.tran%2080u%2025m%0A.end%0A)**

![Full-Wave Diode Bridge + 5.1 V Zener Regulator](bridge_zener.png)

```spice
* Full-Wave Diode Bridge + 5.1V Zener Shunt Regulator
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
```
