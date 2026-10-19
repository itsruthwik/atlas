#!/usr/bin/env python3
"""VTR place and route of the transformer cmvu design on the cmvu fabric.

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
OUT = RTLB / "runs" / "transformer" / "cmvu" / "vtr"   # default run dir (--out)

# Sources for VTR: the cores and stages, cmvu_regbank.sv (soft logic) and the cmvu blackbox stub, which
# parmys maps to the fabric's cmvu block. The behavioural cmvu_mode1.sv / cmvu_w_mem.sv are left out:
# they would define the same module as the stub.
CORE_SOURCES = [
    "gemm_mha_query_core.sv",
    "gemm_mha_key_core.sv",
    "gemm_mha_value_core.sv",
    "gemm_mha_QK_h0_core.sv",
    "gemm_mha_QK_h1_core.sv",
    "gemm_mha_aV_h0_core.sv",
    "gemm_mha_aV_h1_core.sv",
    "gemm_mha_attention_output_core.sv",
    "gemm_ffn1_core.sv",
    "gemm_ffn2_core.sv",
    "mha_prims.v",
    "mha_stages.v",
    "tf_stages.v",
    "tf_softmax_tables.v",
    "cmvu_regbank.sv",
    "cmvu_mode1_vtr_blackbox.sv",
]
CORE_SV = [c for c in CORE_SOURCES if c.startswith("gemm_")]


def run_manual(vtr_root, run_dir=None):
    run_dir = Path(run_dir or OUT)
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    for s in CORE_SOURCES:
        shutil.copy(src(s), run_dir / s)
    design_v = rv.preprocess(src("myproject.v"), run_dir / "myproject.v")
    # rv.preprocess strips hard-block parameter overrides and the falling-edge clock-gate sample only in
    # the top file; the cmvu instances live in the core files, so strip them there too (a pb_type has no
    # parameters, and VPR only supports rising-edge latches).
    for name in CORE_SV:
        f = run_dir / name
        text = f.read_text()
        stripped = text.replace(
            "cmvu_mode1 #(.CASCADE_EN(1'b0))",
            "cmvu_mode1 /* #(.CASCADE_EN(1'b0)) */")   # every row's c0 block overrides it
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
