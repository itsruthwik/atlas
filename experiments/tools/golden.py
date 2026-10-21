#!/usr/bin/env python3
"""Golden outputs of the experiments designs: the only place that runs a Keras model.

Each design's golden output is its HGQ2 model's eager output on make_test_inputs(),
model(x, training=False), which is what HGQ2's own bit-exactness reference
(hgq.utils.trace_minmax(..., return_results=True)) computes. It is stored in
experiments/benchmarks/<design>/golden/ (golden/<M>x<K>x<N>/ per shape for the gemm design): inputs.npy, outputs.npy, outputs_code.npy (the outputs as integer
codes value * 2^frac_bits, the form the testbenches' tb_data/*.raw files are compared in) and
meta.json (frac_bits and a fingerprint of the model and inputs). The flow runner (atlas_example.py) only
loads it; when the model or inputs change the golden goes stale and the runner asks for this script.

    .venv/bin/python experiments/tools/golden.py                  # write missing or stale goldens
    .venv/bin/python experiments/tools/golden.py --check          # report current / stale / missing
    .venv/bin/python experiments/tools/golden.py --refresh        # rewrite all
    .venv/bin/python experiments/tools/golden.py --designs mlp,cnn

Not used: hgq trace_minmax (raises inside QMultiHeadAttention.call with the installed HGQ2; equals the
eager call elsewhere) and model.predict() (TF graph execution is not bit-exact for every HGQ model).
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]      # experiments/


def model_fingerprint(model, x):
    """sha256 over the model's layers (class and config, in order), weights and the test inputs.
    Reads the model, never runs it. Names are left out: Keras numbers unnamed layers from a
    per-process counter, so they differ between runs."""
    def strip_names(c):
        if isinstance(c, dict):
            return {k: strip_names(v) for k, v in c.items() if k != 'name'}
        if isinstance(c, (list, tuple)):
            return [strip_names(v) for v in c]
        return c

    h = hashlib.sha256()
    for layer in model.layers:
        h.update(type(layer).__name__.encode())
        h.update(json.dumps(strip_names(layer.get_config()), sort_keys=True, default=str).encode())
    for w in model.get_weights():
        h.update(np.ascontiguousarray(w).tobytes())
    for xi in (x if isinstance(x, (list, tuple)) else [x]):   # a multi-input model takes a list
        h.update(np.ascontiguousarray(xi).tobytes())
    return h.hexdigest()


def golden_dir(design):
    """benchmarks/<design>/golden/, or golden/<subdir>/ for a design with several shapes
    (golden_subdir() names the current one)."""
    d = Path(design.__file__).resolve().parent / 'golden'
    return d / design.golden_subdir() if hasattr(design, 'golden_subdir') else d


def golden_state(design, model, x):
    """'current', 'stale' or 'missing' for the design's stored golden against model and x."""
    meta_f = golden_dir(design) / 'meta.json'
    if not meta_f.exists():
        return 'missing'
    meta = json.loads(meta_f.read_text())
    if 'frac_bits' not in meta or not (golden_dir(design) / 'outputs_code.npy').exists():
        return 'stale'      # written before integer codes were stored
    return 'current' if meta.get('fingerprint') == model_fingerprint(model, x) else 'stale'


def keras_reference(model, x):
    """The golden output: the HGQ2 model's eager output."""
    return np.asarray(model(x, training=False))


def to_codes(y, max_frac=32):
    """(codes, frac_bits): y as int64 integer codes y * 2^frac_bits, at the smallest frac_bits that
    holds every value exactly. The model's output is a fixed-point quantizer's, so this always
    exists; a value that is not on any grid up to max_frac raises rather than being rounded."""
    y = np.asarray(y, dtype=np.float64)
    for f in range(max_frac + 1):
        s = y * 2.0 ** f
        if np.array_equal(s, np.round(s)):
            return s.astype(np.int64), f
    raise ValueError(f'golden outputs are not on a fixed-point grid of <= {max_frac} fractional bits')


def write_golden(design, model, x):
    gdir = golden_dir(design)
    gdir.mkdir(parents=True, exist_ok=True)
    y = keras_reference(model, x)
    codes, frac = to_codes(y)
    if isinstance(x, (list, tuple)):
        for i, xi in enumerate(x):
            np.save(gdir / f'inputs_{i}.npy', xi)
    else:
        np.save(gdir / 'inputs.npy', x)
    np.save(gdir / 'outputs.npy', y)
    np.save(gdir / 'outputs_code.npy', codes)
    (gdir / 'meta.json').write_text(json.dumps({
        'design': design.NAME, 'fingerprint': model_fingerprint(model, x),
        'method': 'eager model(x, training=False)', 'frac_bits': frac,
        'inputs_shape': [list(np.shape(xi)) for xi in x] if isinstance(x, (list, tuple)) else list(np.shape(x)),
        'outputs_shape': list(y.shape)}, indent=1) + '\n')
    return y


def load_design(path):
    spec = importlib.util.spec_from_file_location(Path(path).parent.name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--check', action='store_true', help='report status, write nothing')
    ap.add_argument('--refresh', action='store_true', help='rewrite every golden')
    ap.add_argument('--designs', help='comma-separated design names (default: all)')
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT.parent))
    only = set(a.designs.split(',')) if a.designs else None
    for bdir in sorted(p for p in ROOT.glob('benchmarks/*') if p.is_dir()):
        if only and bdir.name not in only:
            continue
        # one script per design is enough: the Vitis and Catapult scripts share the model
        scripts = sorted(bdir.glob('*_vitis.py')) or sorted(bdir.glob('*_catapult.py'))
        if not scripts:
            continue
        m = load_design(scripts[0])
        for shape in getattr(m, 'GOLDEN_SHAPES', [None]):
            if shape is not None:
                m.M, m.K, m.N = shape
            label = m.NAME + (f' {m.golden_subdir()}' if shape is not None else '')
            model, x = m.build_model(), m.make_test_inputs()
            state = golden_state(m, model, x)
            if a.check:
                print(f'{label:20s} {state}')
                continue
            if state != 'current' or a.refresh:
                y = write_golden(m, model, x)
                print(f'{label:20s} {state} -> written, outputs {y.shape}')
            else:
                print(f'{label:20s} current')

if __name__ == '__main__':
    main()
