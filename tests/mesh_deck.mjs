// An n-node RC/MOS mesh: a grid of resistors, a capacitor at every node, a MOS load at every fourth.
export function mesh(n, cards) {
  const w = Math.ceil(Math.sqrt(n)), at = i => (i === 0 ? 'in' : `n${i}`), out = ['* RC/MOS mesh', 'V1 in 0 DC 3 AC 1'];
  for (let i = 0; i < n; i++) {
    if (i % w !== w - 1 && i + 1 < n) out.push(`Rx${i} ${at(i)} ${at(i + 1)} ${1000 + 37 * (i % 11)}`);
    if (i + w < n) out.push(`Ry${i} ${at(i)} ${at(i + w)} ${1500 + 53 * (i % 7)}`);
    if (i) out.push(`C${i} ${at(i)} 0 ${(1 + (i % 5) / 5).toFixed(1)}e-13`);
    if (i % 4 === 1) out.push(`M${i} ${at(i)} ${at(Math.max(0, i - 1))} 0 0 NM W=2u L=1u`);
  }
  return [...out, '.model NM NMOS(VTO=0.6 KP=2e-4 LAMBDA=0.02)', ...cards, '.end'].join('\n');
}
