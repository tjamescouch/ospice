// What viewer/digital.mjs uses of owaveform, bundled into one file that a page can import.
export {parse} from '@owaveform/grammar';
export {elaborate, Kernel} from '@owaveform/kernel';
export {synthesize, optimize, techmap, emitMappedVerilog, MAPPED_PRIMITIVES} from '@owaveform/synth';
