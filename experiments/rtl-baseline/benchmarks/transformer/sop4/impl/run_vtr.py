#!/usr/bin/env python3
"""VTR place and route of the transformer sop4 design on the sop4 fabric.

Uses the repo's vtr/run_vtr.py flow. Each int_sop_accum_4 block maps to a dsp_top hard block through the
blackbox stub in common/; the behavioural model (simulation only) is left out of the run dir. Sources
are preprocessed with `iverilog -E -DSYNTHESIS`: hard-block parameter overrides are commented out, and
the falling-edge clock-gate sample register and gated clock are replaced by the plain clock (VPR has no
falling-edge latch; the gate does not change the block's area or paths).

    VTR_ROOT must be set (or pass --vtr-root).
"""
import argparse
import os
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
OUT = RTLB / "runs" / "transformer" / "sop4" / "vtr"   # default run dir (--out)
CORES = ("gemm_mha_query_core.sv", "gemm_mha_key_core.sv", "gemm_mha_value_core.sv",
         "gemm_mha_QK_h0_core.sv", "gemm_mha_QK_h1_core.sv", "gemm_mha_aV_h0_core.sv", "gemm_mha_aV_h1_core.sv",
         "gemm_mha_attention_output_core.sv", "gemm_ffn1_core.sv", "gemm_ffn2_core.sv")


def run_manual(vtr_root, run_dir=None):
    run_dir = Path(run_dir or OUT)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    shutil.copy(src("int_sop_accum_4_vtr_blackbox.sv"), run_dir)
    for core in CORES:
        rv.preprocess(src(core), run_dir / core)
    for f in ("tf_prims.v", "tf_stages.v", "softmax_roms.v"):      # run_vtr picks up every source in the run dir
        shutil.copy(src(f), run_dir / f)
    design_v = rv.preprocess(src("myproject.v"), run_dir / "myproject.v")
    rv.run_vtr(design_v, run_dir, vtr_root, top="myproject", arch=rv.SOP4_ARCH)
    return rv.extract_results(run_dir)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", choices=["manual"], default="manual",
                   help="only 'manual' is supported for this design")
    p.add_argument("--vtr-root", default=None)
    p.add_argument("--out", default=None, help=f"run dir (default {OUT})")
    args = p.parse_args()
    vtr_root = args.vtr_root or os.environ.get("VTR_ROOT")
    if not vtr_root:
        p.error("set VTR_ROOT or pass --vtr-root")
    res = run_manual(vtr_root, args.out)
    print(rv.format_results("manual", res))


if __name__ == "__main__":
    main()
