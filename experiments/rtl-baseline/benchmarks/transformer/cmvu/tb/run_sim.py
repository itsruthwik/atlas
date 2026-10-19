#!/usr/bin/env python3
"""Simulate the transformer cmvu design (Vivado XSim).

  run_sim.py [--mode correctness|long_bp|perf|all] [--vectors N]

  correctness  random input stalls + random output backpressure, every output beat compared
               bit-exact (full bus) against tb_data; fails if backpressure was never seen
  long_bp      the same, plus a 300-cycle output-backpressure stretch once a quarter of the
               frames are out; fails if the stretch did not stall the output for >= 200 cycles
  perf         no stalls; dumps a handshake-tap VCD (tools/metrics.py --gen-tap) and computes
               cold / queued / interval / batch from it with tools/metrics.py

Golden vectors: written into each build dir by tools/tb_data.py from the model golden. Results
(per-mode verdicts under "verification", the perf metrics under "sim") are merged into
<out>/results.json. Build directories live under <out> (default runs/transformer/cmvu/). Needs Vivado (xvlog/xelab/xsim) on PATH;
the repo-root .venv python runs tools/metrics.py (it imports run_atlas_flow).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAR = HERE.parent                       # the variant directory
ROOT = HERE.parents[5]                  # repo root (<ROOT>/experiments/rtl-baseline/benchmarks/<model>/<arch>/tb)
RTLB = ROOT / "experiments" / "rtl-baseline"
TOOLS = RTLB / "tools"
COMMON = RTLB / "common"
OUT = RTLB / "runs" / "transformer" / "cmvu"   # default output dir (--out)
VENV_PY = ROOT / ".venv" / "bin" / "python"

# Compute-core and design sources, relative to rtl/ (package files first).
SV_SOURCES = ["cmvu_mode1.sv", "cmvu_w_mem.sv", "cmvu_regbank.sv",
              "gemm_mha_query_core.sv", "gemm_mha_key_core.sv", "gemm_mha_value_core.sv",
              "gemm_mha_QK_h0_core.sv", "gemm_mha_QK_h1_core.sv", "gemm_mha_aV_h0_core.sv", "gemm_mha_aV_h1_core.sv",
              "gemm_mha_attention_output_core.sv", "gemm_ffn1_core.sv", "gemm_ffn2_core.sv"]
V_SOURCES = ["mha_prims.v", "mha_stages.v", "tf_stages.v", "tf_softmax_tables.v", "myproject.v"]
DEFINES = ["__ICARUS__"]          # always passed to xvlog
STREAMS = ["transformer_bn_in_rsc", "layer34_out_rsc"]          # stream base names at the top level (input first)
PIN_SFX = ("vld", "rdy")              # (valid, ready) pin suffixes
PATTERN = r"(.+)_(vld|rdy)$"          # signal-name regex handed to metrics.py
CLK_NS = 2.0                    # testbench clock period (cycle counts do not depend on it)
IN_BEATS = OUT_BEATS = 16     # beats per frame at the top level (one row per beat)
UNISIMS = False          # link the Xilinx simulation libraries and glbl


def src(name):
    """A design source: the design's own rtl/, else the shared hard-block models in common/."""
    p = VAR / "rtl" / name
    return p if p.exists() else COMMON / name


def run(cmd, cwd, log):
    with open(log, "a") as fh:
        fh.write("$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        return subprocess.run([str(c) for c in cmd], cwd=cwd, stdout=fh,
                              stderr=subprocess.STDOUT).returncode


def build_and_run(mode, vectors):
    build = OUT / "sim" / mode
    if build.exists():
        shutil.rmtree(build)
    build.mkdir(parents=True)
    subprocess.run([str(VENV_PY), str(TOOLS / "tb_data.py"), "transformer", str(build / "tb_data")], check=True,
                   stdout=subprocess.DEVNULL)
    for dat in (VAR / "rtl").glob("*.dat"):     # weight ROM images read with relative $readmemh paths
        shutil.copy(dat, build / dat.name)
    log = build / "transcript.log"
    log.write_text("")
    defines = [x for d in DEFINES for x in ("-d", d)]
    if mode == "perf":
        defines += ["-d", "PERF=1"]
    if mode == "long_bp":
        defines += ["-d", "LONG_BP=1"]
    if vectors is not None:
        defines += ["-d", f"TB_VECTORS={vectors}"]
    if mode == "perf" and vectors is None:
        vectors = 1024   # beats (64 frames x 16)
    top = ["tb"]
    ok = True
    ok &= run(["xvlog", "-sv", *defines, *[src(s) for s in SV_SOURCES]], build, log) == 0 if SV_SOURCES else True
    ok &= run(["xvlog", *defines, *[src(s) for s in V_SOURCES], HERE / "tb.v"], build, log) == 0
    if UNISIMS:
        glbl = Path(shutil.which("xvlog")).resolve().parents[1] / "data" / "verilog" / "src" / "glbl.v"
        ok &= run(["xvlog", glbl], build, log) == 0
        top.append("glbl")
    if mode == "perf":
        tap = build / "hs_tap.v"
        cmd = [VENV_PY, TOOLS / "metrics.py", "--gen-tap", tap, "--dut", "tb.dut", "--clk-path", "tb.clk",
               "--valid-sfx", PIN_SFX[0], "--ready-sfx", PIN_SFX[1]]
        for s in STREAMS:
            cmd += ["--stream", s]
        ok &= run(cmd, build, log) == 0
        ok &= run(["xvlog", tap], build, log) == 0
        top.append("hs_tap")
    if not ok:
        raise SystemExit(f"{mode}: compile failed, see {log}")
    elab = ["xelab", "--nolog", "--timescale", "1ns/1ps", "-s", "snap", *top]
    if UNISIMS:
        elab[4:4] = ["-L", "unisims_ver", "-L", "unimacro_ver", "-L", "secureip"]
    if run(elab, build, log) != 0:
        raise SystemExit(f"{mode}: xelab failed, see {log}")
    if run(["xsim", "snap", "-runall", "-log", "sim.log"], build, log) != 0:
        raise SystemExit(f"{mode}: xsim failed, see {log}")
    text = (build / "sim.log").read_text()
    verdict = [l for l in text.splitlines() if l.startswith(("PASS", "FAIL"))]
    bad = "Fatal" in text or "ERROR:" in text or "MISMATCH" in text or "WATCHDOG" in text
    passed = bool(verdict) and verdict[-1].startswith("PASS") and not bad
    print(f"{mode}: {verdict[-1] if verdict else 'FAIL: no verdict'}" + ('' if passed else '  [FAILED]'))
    sim = None
    if passed and mode == "perf":
        r = subprocess.run([str(VENV_PY), str(TOOLS / "metrics.py"), str(build / "hs_tap.vcd"),
                            "--clk-ns", str(CLK_NS), "--frames", "64", "--in-beats", str(IN_BEATS),
                            "--out-beats", str(OUT_BEATS), "--pattern", PATTERN],
                           capture_output=True, text=True, cwd=ROOT)
        if r.returncode:
            raise SystemExit(f"perf: metrics.py failed:\n{r.stdout}\n{r.stderr}")
        sim = json.loads(r.stdout)
        print("perf:", {k: sim[k] for k in ("cold_cyc", "queued_cyc", "interval_cyc", "batch_cyc", "batch_total_cyc")})
    return passed, (verdict[-1] if verdict else ""), sim


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=["correctness", "long_bp", "perf", "all"], default="all")
    ap.add_argument("--vectors", type=int, default=None, help="beats (default 1024 = 64 frames x 16; debugging only)")
    ap.add_argument("--out", type=Path, default=None, help=f"output dir (default {OUT})")
    a = ap.parse_args()
    OUT = (a.out or OUT).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    modes = ["correctness", "long_bp", "perf"] if a.mode == "all" else [a.mode]
    rp = OUT / "results.json"
    data = json.loads(rp.read_text()) if rp.is_file() else {}
    data.setdefault("model", "transformer")
    data.setdefault("backend", "cmvu")
    failed = False
    for m in modes:
        passed, line, sim = build_and_run(m, a.vectors)
        data.setdefault("verification", {})[m] = {"pass": passed, "log": line}
        if sim and a.vectors is None:
            data["sim"] = sim
        failed |= not passed
    rp.write_text(json.dumps(data, indent=2) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
