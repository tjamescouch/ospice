# The ospice example gallery

[ospice](../README.md) is a browser-native analog SPICE circuit simulator and monochrome CRT oscilloscope written on top of [Selection Calculus (`sel`)](https://github.com/tjamescouch/sel). Every nonlinear semiconductor device in [`sel/devices.sel`](../sel/devices.sel) is written once as current and charge equations and differentiated symbolically to stamp the Modified Nodal Analysis Jacobian.

Every example below is a self-contained SPICE deck (`<name>.cir`), solved by [`src/ospice.py`](../src/ospice.py) and drawn in monochrome phosphor by [`examples/make_images.py`](make_images.py). Click any tile for the netlist, waveform, and a direct `#deck=` link that opens the live circuit in the browser oscilloscope.

```sh
python examples/make_images.py    # solve every example deck and regenerate all PNGs
```

## At a glance

<table>
<tr>
<td align="center" width="240"><a href="files/bridge_zener/README.md"><img src="files/bridge_zener/bridge_zener.png" width="220"><br><sub><b>bridge_zener</b> · .tran</sub></a></td>
<td align="center" width="240"><a href="files/mos_curves/README.md"><img src="files/mos_curves/mos_curves.png" width="220"><br><sub><b>mos_curves</b> · 2D .dc</sub></a></td>
<td align="center" width="240"><a href="files/ring_osc/README.md"><img src="files/ring_osc/ring_osc.png" width="220"><br><sub><b>ring_osc</b> · .tran + .ic</sub></a></td>
</tr>
<tr>
<td align="center" width="240"><a href="files/bjt_amp/README.md"><img src="files/bjt_amp/bjt_amp.png" width="220"><br><sub><b>bjt_amp</b> · 2N3904 .tran</sub></a></td>
<td align="center" width="240"><a href="files/rlc_noise/README.md"><img src="files/rlc_noise/rlc_noise.png" width="220"><br><sub><b>rlc_noise</b> · .ac + .noise</sub></a></td>
<td align="center" width="240"><a href="files/cheby_opt/README.md"><img src="files/cheby_opt/cheby_opt.png" width="220"><br><sub><b>cheby_opt</b> · .optimize</sub></a></td>
</tr>
</table>
