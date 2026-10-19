#!/usr/bin/env python3
"""VTR place and route of the cnn tensor_slice design on the tensor_slice fabric.

Uses the repo's vtr/run_vtr.py flow (`iverilog -E -DSYNTHESIS` preprocess, then VTR); the tensor slices
map to the fabric's tensor-slice hard block.

    VTR_ROOT must be set (or pass --vtr-root).
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[6]   # <ROOT>/experiments/rtl-baseline/benchmarks/<model>/<arch>/impl/<this file>
HERE = Path(__file__).resolve().parent
RTL = HERE.parent / "rtl"
sys.path.insert(0, str(ROOT / "vtr"))
import run_vtr as rv  # noqa: E402


def src(name):
    """A design source: the design's own rtl/, else the shared hard-block models in common/."""
    p = HERE.parent / "rtl" / name
    return p if p.exists() else COMMON / name

RTLB = ROOT / "experiments" / "rtl-baseline"
COMMON = RTLB / "common"
OUT = RTLB / "runs" / "cnn" / "tensor_slice" / "vtr"   # default run dir (--out)

CORE_SOURCES = [
    "cnn_prims.v",
    "cnn_stages.v",
    "gemm_conv1_core.v",
    "gemm_conv2_core.v",
    "gemm_dense_core.v",
    "tensor_slice_int8_atlas.v",
]


def run_manual(vtr_root, run_dir=None):
    run_dir = Path(run_dir or OUT)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    for s in CORE_SOURCES:
        shutil.copy(src(s), run_dir / s)
    design_v = rv.preprocess(src("myproject.v"), run_dir / "myproject.v")
    rv.run_vtr(design_v, run_dir, vtr_root, top="myproject",
               arch=rv.ARCH_BY_TARGET["tensor_slice"])
    return rv.extract_results(run_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", choices=["manual"], default="manual",
                    help="only 'manual' is supported for this design")
    p.add_argument("--vtr-root", default=None)
    p.add_argument("--out", default=None, help=f"run dir (default {OUT})")
    args = p.parse_args()
    import os
    vtr_root = args.vtr_root or os.environ.get("VTR_ROOT")
    if not vtr_root:
        p.error("set VTR_ROOT or pass --vtr-root")
    res = run_manual(vtr_root, args.out)
    print(rv.format_results("manual", res))


if __name__ == "__main__":
    main()
