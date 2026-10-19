#!/usr/bin/env python3
"""Simulate the cnn tensor_slice design (Icarus Verilog).

  run_sim.py [--mode correctness|long_bp|perf|all] [--vectors N]

  correctness  random input stalls + random output backpressure, every output beat compared
               bit-exact against tb_data
  long_bp      the same, plus a 300-cycle output-backpressure stretch once a quarter of the
               frames are out; fails if the stretch did not stall the output for >= 200 cycles
  perf         no stalls; dumps a handshake-tap VCD (tools/metrics.py --gen-tap) and computes
               cold / queued / interval / batch from it with tools/metrics.py

Golden vectors: written into each build dir by tools/tb_data.py from the model golden. Results
(per-mode verdicts under "verification", the perf metrics under "sim") are merged into
<out>/results.json. Build directories live under <out> (default runs/cnn/tensor_slice/). Needs the simulator named by SIMULATOR on PATH (Vivado xsim or iverilog);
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
OUT = RTLB / "runs" / "cnn" / "tensor_slice"   # default output dir (--out)
VENV_PY = ROOT / ".venv" / "bin" / "python"

# Compute-core and design sources, relative to rtl/ (package files first).
SV_SOURCES = []
V_SOURCES = ["myproject.v", "cnn_prims.v", "cnn_stages.v",
             "gemm_conv1_core.v", "gemm_conv2_core.v", "gemm_dense_core.v",
             "tensor_slice_int8_atlas.v"]
DEFINES = []          # always passed to xvlog
STREAMS = ["cnn_in_rsc", "layer14_out_rsc"]          # stream base names at the top level (input first)
PIN_SFX = ("vld", "rdy")              # (valid, ready) pin suffixes
PATTERN = r"(.+)_(vld|rdy)$"          # signal-name regex handed to metrics.py
CLK_NS = 5.0                    # testbench clock period (cycle counts do not depend on it)
IN_BEATS, OUT_BEATS = 144, 1       # beats per frame at the top level
SIMULATOR = "iverilog"       # "xsim" (xvlog/xelab/xsim) or "iverilog" (iverilog/vvp)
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
    subprocess.run([str(VENV_PY), str(TOOLS / "tb_data.py"), "cnn", str(build / "tb_data")], check=True,
                   stdout=subprocess.DEVNULL)
    for dat in (VAR / "rtl").glob("*.dat"):     # weight ROM images read with relative $readmemh paths
        shutil.copy(dat, build / dat.name)
    log = build / "transcript.log"
    log.write_text("")
    dflag = "-D" if SIMULATOR == "iverilog" else "-d"
    defines = [x for d in DEFINES for x in (dflag, d)]
    if mode == "perf":
        defines += [dflag, "PERF=1"]
    if mode == "long_bp":
        defines += [dflag, "LONG_BP=1"]
    if vectors is not None:
        defines += [dflag, f"TB_VECTORS={vectors}"]
    ok = True
    tap = None
    if mode == "perf":
        tap = build / "hs_tap.v"
        cmd = [VENV_PY, TOOLS / "metrics.py", "--gen-tap", tap, "--dut", "tb.dut", "--clk-path", "tb.clk",
               "--valid-sfx", PIN_SFX[0], "--ready-sfx", PIN_SFX[1]]
        for s in STREAMS:
            cmd += ["--stream", s]
        ok &= run(cmd, build, log) == 0
    srcs = [src(s) for s in SV_SOURCES + V_SOURCES] + [HERE / "tb.v"]
    if SIMULATOR == "iverilog":
        # tb.v and the tap are both roots; iverilog elaborates every uninstantiated module
        ok &= run(["iverilog", "-g2012", "-o", "snap.vvp", *defines, *srcs, *([tap] if tap else [])], build, log) == 0
        if not ok:
            raise SystemExit(f"{mode}: compile failed, see {log}")
        with open(build / "sim.log", "w") as fh:
            rc = subprocess.run(["vvp", "snap.vvp"], cwd=build, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc != 0:
            raise SystemExit(f"{mode}: vvp failed, see {build / 'sim.log'}")
    else:
        top = ["tb"]
        if SV_SOURCES:
            ok &= run(["xvlog", "-sv", *defines, *[src(s) for s in SV_SOURCES]], build, log) == 0
        ok &= run(["xvlog", "-sv", *defines, *[src(s) for s in V_SOURCES], HERE / "tb.v"], build, log) == 0
        if UNISIMS:
            glbl = Path(shutil.which("xvlog")).resolve().parents[1] / "data" / "verilog" / "src" / "glbl.v"
            ok &= run(["xvlog", glbl], build, log) == 0
            top.append("glbl")
        if tap:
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
    ap.add_argument("--vectors", type=int, default=None, help="frames (default 64; debugging only)")
    ap.add_argument("--out", type=Path, default=None, help=f"output dir (default {OUT})")
    a = ap.parse_args()
    OUT = (a.out or OUT).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    modes = ["correctness", "long_bp", "perf"] if a.mode == "all" else [a.mode]
    rp = OUT / "results.json"
    data = json.loads(rp.read_text()) if rp.is_file() else {}
    data.setdefault("model", "cnn")
    data.setdefault("backend", "tensor_slice")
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
