#!/usr/bin/env python3
"""An 8-bit, bias-free MLP on NL-DPE crossbars through the ATLAS flow (docs/atlas_support.md in nl-dpe-fpl).

    x(96) -> fc1(160) -relu-> fc2(48) -relu-> fc3(10)

The target is `nldpe`; its knobs Rows and Cols give the crossbar size R x C (ATLAS_CONFIG below). At 128 x 64: fc1
has K = 96 <= 128 and N = 160 > 64, so 1 x 3 crossbars and relu1 fused into their ACAMs; fc2 has K = 160 > 128, so
2 x 1 crossbars and relu2 in soft logic; fc3 takes one crossbar. With --M > 1 one model input is M rows, and every
GEMM is a multi-pass GEMM [M, K, N]; its tiles do not change.

    cd atlas
    .venv/bin/python example/nldpe/mlp.py                  # the annotated graph (convert; no code, no EDA tool)
    .venv/bin/python example/nldpe/mlp.py --check          # then the graph check: the NL-DPE simulator against the oracle
    .venv/bin/python example/nldpe/mlp.py --csim           # the HLS code and the IP package; then both checks, in C
    .venv/bin/python example/nldpe/mlp.py --rtl            # then the RTL check: each GEMM's core in Icarus
    .venv/bin/python example/nldpe/mlp.py --R 256 --C 128 --M 4 --out-dir <folder>
    .venv/bin/python example/nldpe/mlp.py --save <file.keras>     # the model alone, for a config-file run

The same flow from a config file: run_atlas_flow.py --config example/configs/nldpe/mlp/config-files/<file>.yml
"""
import argparse
import sys
from pathlib import Path

# Find the ATLAS repo root (holds run_atlas_flow.py) by searching upward — no fixed depth.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents
                            if (p / 'run_atlas_flow.py').exists())))
from run_atlas_flow import run_atlas_flow  # noqa: E402
from nldpe.models import mlp  # noqa: E402

HLS_CONFIG = {'Model': {'Strategy': 'GEMM'}}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--R', type=int, default=128, help='the rows of one crossbar (default: %(default)s)')
    ap.add_argument('--C', type=int, default=64, help='the columns of one crossbar (default: %(default)s)')
    ap.add_argument('--M', type=int, default=1, help='the rows of one model input (default: %(default)s)')
    ap.add_argument('--check', action='store_true', help='then the graph check on the simulator against the oracle')
    ap.add_argument('--csim', action='store_true',
                    help='write the HLS code and the IP package; then the graph check and the C simulation check')
    ap.add_argument('--rtl', action='store_true',
                    help='as --csim, then the RTL check: each core around gemm_top in Icarus against the simulator')
    ap.add_argument('--save', metavar='FILE', help='save the Keras model to FILE (.keras) and stop')
    ap.add_argument('--out-dir', default=None,
                    help='output directory (default: outputs/<script name>, relative to cwd)')
    args = ap.parse_args()
    args.csim |= args.rtl

    model = mlp([96, 160, 48, 10], rows=args.M)
    if args.save:
        model.save(args.save)
        sys.exit(0)

    atlas_config = {'Model': {'Target': 'nldpe', 'Rows': args.R, 'Cols': args.C}}
    out_dir = args.out_dir or str(Path('outputs') / f'nldpe_{Path(__file__).stem}')
    graph = run_atlas_flow(model, out_dir, hls_config=HLS_CONFIG, atlas_config=atlas_config,
                           io_type='io_stream', backend='Catapult',
                           stop_after_convert=not args.csim, stop_after_package=args.csim)
    ok = True
    if args.check or args.csim:
        from nldpe import graph_check
        ok = graph_check.run(graph)
    if args.csim and ok:
        from nldpe import csim_check
        ok = csim_check.run(graph)
    if args.rtl and ok:
        from nldpe import rtl_check
        ok = rtl_check.run(graph)
    sys.exit(0 if ok else 1)
