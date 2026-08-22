#!/usr/bin/env python3
"""VTR flow runner + result extractor for ATLAS designs (one file).

Takes the RTL Catapult exports for a design (`concat_rtl.v`), pushes it through the
academic VTR place-and-route flow against the tensor-slice fabric, and reports block
usage + post-route Fmax. Folds together what used to be `run_vtr.sh` (the flow
invocation) and `extract_vtr_results.py` (the vpr_stdout.log parser).

Pipeline (see run_flow):
  1. preprocess  — iverilog -E -DSYNTHESIS drops Catapult's behavioral sim model,
     leaving the synthesizable branch (which instantiates tensor_slice_int8, mapped
     to the arch hardblock; soft logic otherwise).
  2. run_vtr     — run_vtr_flow.py <design.v> <arch> --route_chan_width 300
     --sdc_file clock.sdc, with the other .v in the dir as -include files.
  3. extract     — parse temp/vpr_stdout.log for CLB / DSP / BRAM / TS and Fmax.

The arch XML and clock.sdc live next to this script. VTR itself (vtr_flow/, .venv/)
is external; pass its root via --vtr-root or ATLAS_VTR_ROOT.

CLI:
    vtr/run_vtr.py --rtl <concat_rtl.v> --run-dir <dir> --vtr-root <VTR_ROOT>
    vtr/run_vtr.py --extract-only --run-dir <dir>     # just re-parse a finished run
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.tensor_slice.20pct.xml"
CLOCK_SDC = SCRIPT_DIR / "clock.sdc"

# VPR "Pb types usage" leaf names -> the columns we report.
# VPR "Placement resource usage" leaf names -> the columns we report. Lines look like
#   clb              implemented as clb             : 81
RES_TOKENS = {
    "io": "IO",
    "clb": "CLB",
    "tensor_slice_top": "TS",
    "memory": "MEM",
}
RES_COLS = ["IO", "CLB", "TS", "MEM"]


def preprocess(concat_rtl, out_v):
    """iverilog -E -DSYNTHESIS: keep the synthesizable RTL, drop the sim model."""
    out_v = Path(out_v)
    out_v.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["iverilog", "-E", "-DSYNTHESIS", "-o", str(out_v), str(concat_rtl)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"iverilog preprocess failed:\n{r.stdout}\n{r.stderr}")
    return out_v


def run_vtr(design_v, run_dir, vtr_root, top="myproject", inc_files=(),
            arch=None, extra_args=()):
    """Run the VTR flow on design_v, mirroring the old run_vtr.sh.

    Includes every other .v in design_v's directory (except <top>.v and
    tensor_slice_int8.v) plus any explicit inc_files.
    """
    design_v = Path(design_v)
    run_dir = Path(run_dir)
    vtr_root = Path(vtr_root)
    arch = Path(arch) if arch else DEFAULT_ARCH

    vtr_python = vtr_root / ".venv" / "bin" / "python3"
    vtr_flow = os.environ.get("VTR_FLOW_OVERRIDE") or str(
        vtr_root / "vtr_flow" / "scripts" / "run_vtr_flow.py")

    includes = []
    for v in sorted(design_v.parent.glob("*.v")):
        if v.name in (f"{top}.v", "tensor_slice_int8.v"):
            continue
        includes.append(str(v))
    includes.extend(str(f) for f in inc_files if f)

    temp = run_dir / "temp"
    if temp.exists():
        subprocess.run(["rm", "-rf", str(temp)], check=True)

    cmd = [str(vtr_python), vtr_flow, str(design_v), str(arch),
           "--route_chan_width", "300", "--sdc_file", str(CLOCK_SDC),
           "-delete_intermediate_files", *extra_args]
    if includes:
        cmd += ["-include", *includes]

    log = run_dir / "vtr_run.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=str(run_dir), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"VTR flow failed (rc={r.returncode}); see {log}")
    return run_dir


def extract_results(run_dir):
    """Parse temp/vpr_stdout.log -> {'IO','CLB','TS','MEM','Fmax'} (Fmax in MHz).

    Resource counts come from VPR's post-placement "Placement resource usage" block,
    whose lines read '<name> implemented as <name> : <count>'.
    """
    log = Path(run_dir) / "temp" / "vpr_stdout.log"
    if not log.exists():
        return None
    text = log.read_text(errors="ignore")
    usage = {c: 0 for c in RES_COLS}
    for name, count in re.findall(
            r"(\w+)\s+implemented as\s+\w+\s*:\s*(\d+)", text):
        col = RES_TOKENS.get(name)
        if col:
            usage[col] = max(usage[col], int(count))
    fmax = None
    for m in re.finditer(
        r"Final critical path delay \(least slack\):\s*[\d.]+\s*ns,\s*Fmax:\s*([\d.]+)\s*MHz",
        text):
        fmax = float(m.group(1))
    usage["Fmax"] = fmax
    return usage


def run_flow(rtl, run_dir, vtr_root, top="myproject", arch=None, extra_args=()):
    """preprocess -> run_vtr -> extract. Returns the results dict."""
    run_dir = Path(run_dir)
    design_v = preprocess(rtl, run_dir / f"{top}.v")
    run_vtr(design_v, run_dir, vtr_root, top=top, arch=arch, extra_args=extra_args)
    return extract_results(run_dir)


def format_results(name, res):
    header = (f"{'design':28s} {'IO':>5s} {'CLB':>5s} {'TS':>4s} {'MEM':>4s} "
              f"{'Fmax(MHz)':>10s}")
    if res is None:
        return f"{header}\n{name:28s} {'-- no vpr_stdout.log --'}"
    fm = f"{res['Fmax']:.1f}" if res.get("Fmax") is not None else "?"
    return (f"{header}\n"
            f"{name:28s} {res['IO']:5d} {res['CLB']:5d} {res['TS']:4d} "
            f"{res['MEM']:4d} {fm:>10s}")


def main():
    p = argparse.ArgumentParser(description="Run/extract the VTR flow for one ATLAS design.")
    p.add_argument("--rtl", help="Catapult concat_rtl.v to push through VTR")
    p.add_argument("--run-dir", required=True, help="working/output dir for this run")
    p.add_argument("--vtr-root", default=os.environ.get("ATLAS_VTR_ROOT"),
                   help="VTR checkout root (vtr_flow/, .venv/); or set ATLAS_VTR_ROOT")
    p.add_argument("--top", default="myproject")
    p.add_argument("--arch", help="arch XML override (default: tensor_slice fabric)")
    p.add_argument("--extract-only", action="store_true",
                   help="skip the flow, just parse an existing run-dir")
    p.add_argument("--vtr-arg", action="append", default=[],
                   help="extra arg forwarded to run_vtr_flow.py (repeatable)")
    args = p.parse_args()

    if args.extract_only:
        res = extract_results(args.run_dir)
    else:
        if not args.rtl:
            p.error("--rtl is required unless --extract-only")
        if not args.vtr_root:
            p.error("--vtr-root or ATLAS_VTR_ROOT is required")
        res = run_flow(args.rtl, args.run_dir, args.vtr_root, top=args.top,
                       arch=args.arch, extra_args=args.vtr_arg)
    print(format_results(Path(args.run_dir).name, res))


if __name__ == "__main__":
    main()
