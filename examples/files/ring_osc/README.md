# 3-Stage CMOS Subcircuit Ring Oscillator

Three hierarchical `.subckt INV` stages with gate-drain overlap capacitances self-start from `.ic` and settle into a rail-to-rail GHz limit cycle.

**[Open in the ospice CRT oscilloscope](https://tjamescouch.github.io/ospice/#deck=%2A%203-Stage%20CMOS%20Subcircuit%20Ring%20Oscillator%20%28Self-Starting%20via%20.IC%29%0A.subckt%20INV%20in%20out%20vdd%0AMp%20out%20in%20vdd%20vdd%20PM%20W%3D20u%20L%3D1u%0AMn%20out%20in%200%200%20NM%20W%3D10u%20L%3D1u%0A.ends%0AVdd%20vdd%200%20DC%203.3%0AX1%20n1%20n2%20vdd%20INV%0AX2%20n2%20n3%20vdd%20INV%0AX3%20n3%20n1%20vdd%20INV%0AC1%20n1%200%2035f%0AC2%20n2%200%2035f%0AC3%20n3%200%2035f%0A.model%20NM%20NMOS%28VTO%3D0.6%20KP%3D190u%20LAMBDA%3D0.02%20CGS%3D12f%20CGD%3D6f%29%0A.model%20PM%20PMOS%28VTO%3D-0.6%20KP%3D95u%20LAMBDA%3D0.02%20CGS%3D16f%20CGD%3D8f%29%0A.ic%20V%28n1%29%3D0.2%20V%28n2%29%3D3.1%0A.tran%200.03n%208n%0A.end%0A)**

![3-Stage CMOS Subcircuit Ring Oscillator](ring_osc.png)

```spice
* 3-Stage CMOS Subcircuit Ring Oscillator (Self-Starting via .IC)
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
```
