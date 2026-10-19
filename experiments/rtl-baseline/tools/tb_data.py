"""Write a model's testbench vectors from its golden (experiments/benchmarks/<model>/golden/).

    python tools/tb_data.py <model> <out_dir>

Writes <out_dir>/test_input.dat (one input beat per line) and <out_dir>/expected_core.dat (one output
beat per line), hex, lane i at bits [w*i +: w]. These are the same golden outputs the HLS flows check
against, so a passing RTL baseline is bit-exact with them.
"""
import json
import sys
from pathlib import Path

import numpy as np

GOLDEN = Path(__file__).resolve().parents[2] / 'benchmarks'

# model -> (input lane width, input frac bits, input lanes per beat, output lane width, output lanes per beat)
FORMATS = {
    'mlp':         (8, 4, 64, 15, 8),     # one 64-wide vector in, 8 results out, one beat each
    'cnn':         (8, 4, 4, 15, 6),      # one pixel (4 channels) per beat, 144 beats; 6 results out
    'transformer': (8, 7, 16, 13, 16),    # one token row per beat, 16 beats each way
}


def pack(codes, width):
    word = 0
    for i, c in enumerate(codes):
        word |= (int(c) & ((1 << width) - 1)) << (i * width)
    return f'{word:0{(len(codes) * width + 3) // 4}x}'


def write(model, out):
    in_w, in_frac, in_lanes, out_w, out_lanes = FORMATS[model]
    g = GOLDEN / model / 'golden'
    x = np.load(g / 'inputs.npy')
    y = np.load(g / 'outputs_code.npy')          # integer output codes
    xc = x.reshape(len(x), -1) * (1 << in_frac)
    if not np.array_equal(xc, np.round(xc)):
        raise ValueError(f'{model}: inputs are not on the fixed<{in_w},{in_w - in_frac}> grid')
    xc = xc.astype(np.int64).reshape(-1, in_lanes)
    yc = y.reshape(-1, out_lanes)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'test_input.dat').write_text(''.join(pack(r, in_w) + '\n' for r in xc))
    (out / 'expected_core.dat').write_text(''.join(pack(r, out_w) + '\n' for r in yc))
    return len(x)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in FORMATS:
        sys.exit(f'usage: tb_data.py {{{",".join(FORMATS)}}} <out_dir>')
    print(f'{write(*sys.argv[1:])} frames -> {sys.argv[2]}')
