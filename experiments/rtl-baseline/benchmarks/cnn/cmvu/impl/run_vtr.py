#!/usr/bin/env python3
"""VTR place and route of the cnn cmvu design on the cmvu fabric.

Uses the repo's vtr/run_vtr.py flow. The cmvu blocks map to the fabric's cmvu hard block through the
blackbox stub in common/ (cmvu_mode1_vtr_blackbox.sv, plus the soft cmvu_regbank.sv); the behavioural
models cmvu_mode1.sv and cmvu_w_mem.sv are simulation only and are left out of the run dir.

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
OUT = RTLB / "runs" / "cnn" / "cmvu" / "vtr"   # default run dir (--out)

CORE_SOURCES = [
    "gemm_conv1_core.sv",
    "gemm_conv2_core.sv",
    "gemm_dense_core.sv",
    "cnn_prims.v",
    "cnn_stages.v",
    "cmvu_regbank.sv",
    "cmvu_mode1_vtr_blackbox.sv",
]

CORE_MODULE_FILES = ("gemm_conv1_core.sv", "gemm_conv2_core.sv", "gemm_dense_core.sv")


def run_manual(vtr_root, run_dir=None):
    run_dir = Path(run_dir or OUT)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    for s in CORE_SOURCES:
        shutil.copy(src(s), run_dir / s)
    design_v = rv.preprocess(src("myproject.v"), run_dir / "myproject.v")
    for name in CORE_MODULE_FILES:
        f = run_dir / name
        text = f.read_text()
        stripped = text.replace(
            "cmvu_mode1 #(.CASCADE_EN(1'b0)) u_blk_r0_c0",
            "cmvu_mode1 /* #(.CASCADE_EN(1'b0)) */ u_blk_r0_c0")
        stripped, g = rv._CMVU_ICG_GATE.subn(
            r"\1wire gclk = clk;  // VTR: clock gate removed (no clock-enable pin on the hard block)",
            stripped)
        stripped, e = rv._CMVU_ICG_SAMPLE.subn(r"always @(posedge clk)\1", stripped)
        if stripped != text:
            f.write_text(stripped)
            print(f"    [run_vtr.py] {name}: stripped {g} ICG gate, {e} falling-edge sample")
    rv.run_vtr(design_v, run_dir, vtr_root, top="myproject", arch=rv.CMVU_ARCH)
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
