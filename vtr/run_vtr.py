#!/usr/bin/env python3
"""VTR flow runner + result extractor for ATLAS designs (one file).

Takes the RTL Catapult exports for a design (`concat_rtl.v`), pushes it through the
academic VTR place-and-route flow against the tensor-slice fabric, and reports block
usage + post-route Fmax. Folds together what used to be `run_vtr.sh` (the flow
invocation) and `extract_vtr_results.py` (the old vpr_stdout.log parser).

Pipeline (see run_flow):
  1. preprocess  — iverilog -E -DSYNTHESIS drops Catapult's behavioral sim model,
     leaving the synthesizable branch (which instantiates tensor_slice_int8_atlas, mapped
     to the arch hardblock; soft logic otherwise).
  2. run_vtr     — run_vtr_flow.py <design.v> <arch> --route_chan_width 300
     --sdc_file clock.sdc, with the other .v in the dir as -include files.
  3. extract     — read VPR's temp/block_usage.json and temp/timing_summary.json.

The arch XML and clock.sdc live next to this script. VTR itself (vtr_flow/, .venv/)
is external; pass its root via --vtr-root or VTR_ROOT.

CLI:
    vtr/run_vtr.py --rtl <concat_rtl.v> --run-dir <dir> --vtr-root <VTR_ROOT>
    vtr/run_vtr.py --extract-only --run-dir <dir>     # just re-parse a finished run
"""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.tensor_slice.20pct.xml"
CLOCK_SDC = SCRIPT_DIR / "clock.sdc"

# Per-target arch XML. Each hard-block target has its own fabric: the cmvu arch
# carries a `cmvu` tile column whose `cmvu_mode1` pb_type matches the blackbox
# stub gemm-ip-gen ships in the design's gemm_pkg.
CMVU_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.cmvu.xml"
# The 8 x 8 (cmvu_v2) and 16 x 8 (cmvu_v3) blocks: taller cmvu tiles in fewer columns, sized so
# the fabric's total cmvu area matches the 4 x 8 arch. Same tile name and model name, so the
# blackbox stub, resource token and cascade direct work unchanged.
CMVU_V2_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.cmvu_v2.xml"
CMVU_V3_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.cmvu_v3.xml"
SOP4_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.xml"
TS_CMVU_ARCH = SCRIPT_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.ts_cmvu.xml"
_NLDPE_VTR_DIR = SCRIPT_DIR.parents[1] / "vtr" if (SCRIPT_DIR.parents[1] / "vtr").is_dir() else SCRIPT_DIR
NLDPE_ARCH = _NLDPE_VTR_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.nldpe_512x128.xml"
NLDPE_128X64_ARCH = _NLDPE_VTR_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.nldpe_128x64.xml"
NLDPE_256X64_ARCH = _NLDPE_VTR_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.nldpe_256x64.xml"
NLDPE_512X256_ARCH = _NLDPE_VTR_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.nldpe_512x256.xml"
NLDPE_1024X128_ARCH = _NLDPE_VTR_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.nldpe_1024x128.xml"
NLDPE_1024X256_ARCH = _NLDPE_VTR_DIR / "k6FracN10LB_mem20K_complexDSP_customSB_22nm.nldpe_1024x256.xml"
NLDPE_ARCH_BY_SIZE = {
    (128, 64): NLDPE_128X64_ARCH,
    (256, 64): NLDPE_256X64_ARCH,
    (512, 128): NLDPE_ARCH,
    (512, 256): NLDPE_512X256_ARCH,
    (1024, 128): NLDPE_1024X128_ARCH,
    (1024, 256): NLDPE_1024X256_ARCH,
}
ARCH_BY_TARGET = {
    "tensor_slice": DEFAULT_ARCH,
    "cmvu": CMVU_ARCH,
    "cmvu_v2": CMVU_V2_ARCH,
    "cmvu_v3": CMVU_V3_ARCH,
    # sop4 maps int_sop_accum_4 onto the complex DSP's 9x9 sum-of-4 accum mode
    # (dsp_top, cascaded by dsp_out_chain) of the base fabric.
    "sop4": SOP4_ARCH,
    # Mixed fabric for designs with tensor_slice and cmvu layers (210 TS + 840 CMVU 4x8).
    "ts_cmvu": TS_CMVU_ARCH,
    # NL-DPE fabrics (default alias: 512x128 = 12 cols x 31 sites = 372 sites, ~2,098.8M MWTA).
    "nldpe": NLDPE_ARCH,
    "nldpe_128x64": NLDPE_128X64_ARCH,
    "nldpe_256x64": NLDPE_256X64_ARCH,
    "nldpe_512x128": NLDPE_ARCH,
    "nldpe_512x256": NLDPE_512X256_ARCH,
    "nldpe_1024x128": NLDPE_1024X128_ARCH,
    "nldpe_1024x256": NLDPE_1024X256_ARCH,
}

# cmvu vendored sources that must never reach VTR as plain -include Verilog:
# cmvu_mode1 is the actual hard block (VTR/parmys must only ever see its
# blackbox stub, geometry.CMVU_MODE1_VTR_MODEL, never this real behavioral
# body) and cmvu_w_mem lives only inside cmvu_mode1 (never referenced once
# cmvu_mode1 is blackboxed, so it would just be dead -include Verilog).
# cmvu_regbank is NOT excluded: it's plain soft logic (a register/mux, no
# arch mapping needed) instantiated directly by the wrapper, so parmys needs
# its real definition, confirmed empirically -- excluding it produced
# "Module `cmvu_regbank' ... is not part of the design", not the intended
# "no cmvu_mode1 hard block" failure.
CMVU_VENDORED_EXCLUDE = ("cmvu_mode1.sv", "cmvu_w_mem.sv")

# sop4's vendored hard block body: VTR must only see its blackbox stub
# (int_sop_accum_4_vtr_blackbox.sv), never the behavioral model.
SOP4_VENDORED_EXCLUDE = ("int_sop_accum_4.sv",)

# nldpe's vendored simulation models: VTR must only see nldpe_block_vtr_blackbox.v.
NLDPE_VENDORED_EXCLUDE = (
    "nldpe_acam_array.v",
    "nldpe_acam_unit.v",
    "nldpe_xbar.v",
    "nldpe_block.v",
)

# VPR --write_block_usage files. VPR runs in run_dir/temp, so the relative names land
# there, and -delete_intermediate_files leaves .json alone.
BLOCK_USAGE_JSON = "block_usage.json"
TIMING_SUMMARY_JSON = "timing_summary.json"

# Logical block type names in block_usage.json's "blocks" map -> the columns we report.
RES_TOKENS = {
    "io": "IO",
    "clb": "CLB",
    "tensor_slice_top": "TS",
    "memory": "MEM",
    "cmvu": "CMVU",  # the cmvu arch's tile name (its pb_type root)
    "dsp_top": "DSP",
    "nldpe": "NLDPE",
}
RES_COLS = ["IO", "CLB", "TS", "MEM", "CMVU", "DSP", "NLDPE"]


def preprocess(concat_rtl, out_v):
    """iverilog -E -DSYNTHESIS: keep the synthesizable RTL, drop the sim model."""
    out_v = Path(out_v)
    out_v.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["iverilog", "-g2012", "-E", "-DSYNTHESIS", "-o", str(out_v), str(concat_rtl)],
        capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"iverilog preprocess failed:\n{r.stdout}\n{r.stderr}")
    _strip_hard_block_params(out_v)
    return out_v


# Hard blocks VTR maps to an arch pb_type. An arch model has no parameters, so
# parmys rejects an instantiation that overrides one ("does not have a
# parameter named ..."). The cmvu wrapper sets CASCADE_EN=0 on the cascade
# head only to ignore its dangling cascade_in, which changes nothing VTR cares
# about (the arch block is identical either way), so the override is commented
# out before the netlist reaches VTR.
HARD_BLOCK_MODULES = ("cmvu_mode1", "tensor_slice_int8_atlas", "int_sop_accum_4", "nldpe_block")


# The cmvu wrapper feeds its hard blocks a gated clock (an integrated clock gate:
# `en` sampled on the falling edge, then `clk & en`) because cmvu_mode1 has no
# clock-enable pin. VPR supports neither a falling-edge register nor a clock that
# leaves a LUT, and for place-and-route the gate changes nothing about the hard
# block's area or timing paths, so the netlist handed to VTR drives the blocks
# from the plain clock and the enable register becomes dead logic.
# TODO(Ruthwik): give cmvu_mode1 a clock-enable (en) pin and have the wrapper use
# it instead of gating the clock; then this rewrite (and the ICG) can go away.
_CMVU_ICG_GATE = re.compile(r"^(\s*)wire\s+gclk\s*=\s*clk\s*&\s*\(\s*en_n\s*\|\s*rst\s*\)\s*;", re.M)
_CMVU_ICG_SAMPLE = re.compile(r"always\s*@\s*\(\s*negedge\s+clk\s*\)(\s*begin\s*\n\s*if\s*\(\s*rst\s*\)\s*en_n\s*<=)")


def _comment_out_hard_block_params(text, modules):
    """Comment out ``#(...)`` overrides on hard-block instantiations, preserving module headers,
    string literals containing parens, and arbitrary parenthesis nesting depth."""
    mod_pat = re.compile(r"\b(" + "|".join(re.escape(m) for m in modules) + r")\b")
    out = []
    pos = 0
    count = 0
    n = len(text)
    while pos < n:
        m = mod_pat.search(text, pos)
        if not m:
            out.append(text[pos:])
            break
        start, end = m.start(), m.end()
        out.append(text[pos:end])
        # Skip module declarations: `module <name> #(...)`
        prefix = text[max(0, start - 32) : start]
        if re.search(r"\bmodule\s+$", prefix):
            pos = end
            continue
        # Skip whitespace then check for `#(`
        j = end
        while j < n and text[j].isspace():
            j += 1
        if j < n and text[j] == "#":
            k = j + 1
            while k < n and text[k].isspace():
                k += 1
            if k < n and text[k] == "(":
                depth = 1
                in_str = False
                p = k + 1
                while p < n and depth > 0:
                    ch = text[p]
                    if in_str:
                        if ch == "\\" and p + 1 < n:
                            p += 2
                            continue
                        if ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "(":
                            depth += 1
                        elif ch == ")":
                            depth -= 1
                    p += 1
                if depth == 0:
                    out.append(text[end:j])
                    out.append(f"/* {text[j:p]} */")
                    count += 1
                    pos = p
                    continue
        pos = end
    return "".join(out), count


def _strip_hard_block_params(design_v):
    path = Path(design_v)
    text = path.read_text()
    text, n = _comment_out_hard_block_params(text, HARD_BLOCK_MODULES)
    if n:
        print(f"    [vtr] commented out {n} hard-block parameter override(s) for VTR")
    text, g = _CMVU_ICG_GATE.subn(r"\1wire gclk = clk;  // VTR: clock gate removed (no clock-enable pin on the hard block)", text)
    text, e = _CMVU_ICG_SAMPLE.subn(r"always @(posedge clk)\1", text)
    if g or e:
        print(f"    [vtr] removed the hard-block clock gate for VTR ({g} gate, {e} falling-edge sample)")
    if n or g or e:
        path.write_text(text)


ROUTE_CHAN_WIDTH = 300


def router_lookahead_file(arch):
    """The precomputed router lookahead for *arch* at ROUTE_CHAN_WIDTH, or None if absent/stale."""
    arch = Path(arch).resolve()
    candidates = [arch.parent / f"{arch.stem}.lookahead_cw{ROUTE_CHAN_WIDTH}.capnp"]
    size_tag = arch.stem.split("nldpe_")[-1] if "nldpe_" in arch.stem else "base"
    candidates.append(_NLDPE_VTR_DIR / "cache" / f"{size_tag}_w{ROUTE_CHAN_WIDTH}" / "router_lookahead.bin")
    for f in candidates:
        if not f.is_file():
            continue
        if f.stat().st_mtime < arch.stat().st_mtime:
            print(f"    [vtr] warning: ignoring stale router lookahead {f.name} (older than {arch.name})")
            continue
        return f
    return None


def _vpr_cache_args(arch, extra_args):
    """Reserved for extra VPR cache flags (router_lookahead is handled by router_lookahead_file)."""
    return []


def run_vtr(design_v, run_dir, vtr_root, top="myproject", inc_files=(),
            arch=None, extra_args=()):
    """Run the VTR flow on design_v, mirroring the old run_vtr.sh.

    Includes every other .v/.sv in design_v's directory (except <top>.v,
    tensor_slice_int8_atlas.v, and the cmvu vendored block bodies in
    ``CMVU_VENDORED_EXCLUDE`` -- those are real behavioral RTL, never
    blackboxed, and must not reach VTR/parmys as plain Verilog) plus any
    explicit inc_files. For cmvu, the generated wrapper `*_core.sv` files
    are NOT meant to be passed here: Catapult's RTL export already embeds
    their module bodies inline in design_v (confirmed empirically --
    including them again is a duplicate-module-definition error), so only
    the cmvu_mode1 blackbox model (``geometry.CMVU_MODE1_VTR_MODEL``) and
    the real ``cmvu_regbank.sv`` (plain soft logic, not a hard block) need
    to travel in via inc_files.
    """
    design_v = Path(design_v).resolve()
    run_dir = Path(run_dir).resolve()
    vtr_root = Path(vtr_root).resolve()
    arch = Path(arch).resolve() if arch else DEFAULT_ARCH.resolve()

    vtr_python = vtr_root / ".venv" / "bin" / "python3"
    vtr_flow = os.environ.get("VTR_FLOW_OVERRIDE") or str(
        vtr_root / "vtr_flow" / "scripts" / "run_vtr_flow.py")

    exclude_names = {f"{top}.v", "tensor_slice_int8_atlas.v", *CMVU_VENDORED_EXCLUDE,
                     *SOP4_VENDORED_EXCLUDE, *NLDPE_VENDORED_EXCLUDE}
    includes = []
    seen_inc = set()
    for pattern in ("*.v", "*.sv"):
        for v in sorted(design_v.parent.glob(pattern)):
            if v.name in exclude_names:
                continue
            rp = v.resolve()
            if rp not in seen_inc:
                seen_inc.add(rp)
                includes.append(str(rp))
    for f in inc_files:
        if not f:
            continue
        rp = Path(f).resolve()
        if rp not in seen_inc:
            seen_inc.add(rp)
            includes.append(str(rp))

    temp = run_dir / "temp"
    if temp.exists():
        subprocess.run(["rm", "-rf", str(temp)], check=True)

    # VPR worker threads per run; VTR_NUM_WORKERS lets a driver running several flows in
    # parallel keep the total thread count within the machine.
    num_workers = os.environ.get("VTR_NUM_WORKERS", "8")
    cmd = [str(vtr_python), vtr_flow, str(design_v), str(arch),
           "--pack", "--place", "--route", "--analysis",
           "--route_chan_width", str(ROUTE_CHAN_WIDTH), "--num_workers", num_workers,
           "--sdc_file", str(CLOCK_SDC),
           "-delete_intermediate_files",
           "--write_block_usage", BLOCK_USAGE_JSON, "--write_timing_summary", TIMING_SUMMARY_JSON,
           *extra_args]
    # A precomputed router lookahead next to the arch (<arch stem>.lookahead_cw<W>.capnp) saves
    # VPR about two minutes of lookahead computation per run on the atlas layouts. It is only
    # valid for that exact arch file and channel width: regenerate it (VPR
    # --write_router_lookahead) whenever the arch changes.
    lookahead = router_lookahead_file(arch)
    if lookahead and "--read_router_lookahead" not in extra_args:
        cmd += ["--read_router_lookahead", str(lookahead)]
    cmd += _vpr_cache_args(arch, extra_args)
    if includes:
        cmd += ["-include", *includes]

    log = run_dir / "vtr_run.log"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=str(run_dir), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"VTR flow failed (rc={r.returncode}); see {log}")
    return run_dir


def _read_json(path):
    """Load a VPR JSON report, or None if it is missing or malformed (VPR prints a
    non-finite fmax as bare `inf`/`nan`, which is not valid JSON)."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def extract_results(run_dir):
    """Read VPR's JSON reports -> {'IO','CLB','TS','MEM','CMVU','DSP','NLDPE','Fmax'} (Fmax in MHz).

    Block counts come from --write_block_usage (post-pack clustered netlist), Fmax from
    --write_timing_summary (final post-route analysis). Returns None if VPR never got
    as far as packing.
    """
    temp = Path(run_dir) / "temp"
    usage_json = _read_json(temp / BLOCK_USAGE_JSON)
    if usage_json is None:
        return None
    usage = {c: 0 for c in RES_COLS}
    for name, count in usage_json.get("blocks", {}).items():
        col = RES_TOKENS.get(name)
        if col:
            usage[col] = int(count)
    timing = _read_json(temp / TIMING_SUMMARY_JSON) or {}
    fmax = timing.get("fmax")
    usage["Fmax"] = float(fmax) if fmax is not None else None
    return usage


def run_flow(rtl, run_dir, vtr_root, top="myproject", arch=None, extra_args=(),
            inc_files=()):
    """preprocess -> run_vtr -> extract. Returns the results dict.

    ``inc_files`` are extra -include sources beyond whatever else already
    sits in ``run_dir`` (for cmvu: the ``cmvu_mode1`` blackbox model and the
    real ``cmvu_regbank.sv``, gathered by the caller from the design's
    ``gemm_pkg`` before this runs -- see run_atlas_flow.py's ``_run_vtr``).
    """
    run_dir = Path(run_dir)
    design_v = preprocess(rtl, run_dir / f"{top}.v")
    try:
        run_vtr(design_v, run_dir, vtr_root, top=top, inc_files=inc_files,
               arch=arch, extra_args=extra_args)
    except RuntimeError:
        # A design larger than the fixed-size device is a result, not a flow failure: report
        # what it needs against what the device has.
        nofit = device_too_small(run_dir)
        if nofit is None:
            raise
        return nofit
    res = extract_results(run_dir)
    return {**res, "fits": True} if res is not None else None


def device_too_small(run_dir):
    """{'fits': False, 'required': {...}, 'available': {...}} when VPR stopped because no device
    holds the packed netlist, else None. Keys use RES_COLS names (CLB, MEM, ...)."""
    for log in sorted(Path(run_dir).glob("**/vpr_stdout.log")) + sorted(Path(run_dir).glob("**/vpr.out")):
        m = re.search(r"Failed to find device which satisfies resource requirements required: (.*?) \(available (.*?)\)",
                      log.read_text(errors="ignore"))
        if m:
            def counts(text):
                return {RES_TOKENS[k]: int(v) for k, v in re.findall(r"(\w+): (\d+)", text) if k in RES_TOKENS}
            return {"fits": False, "required": counts(m.group(1)), "available": counts(m.group(2)),
                    **{c: counts(m.group(1)).get(c, 0) for c in RES_COLS}, "Fmax": None}
    return None


def format_results(name, res):
    header = (f"{'design':28s} {'IO':>5s} {'CLB':>5s} {'TS':>4s} {'MEM':>4s} "
              f"{'DSP':>4s} {'CMVU':>5s} {'NLDPE':>5s} {'Fmax(MHz)':>10s}")
    if res is None:
        return f"{header}\n{name:28s} {'-- no block_usage.json --'}"
    fm = f"{res['Fmax']:.1f}" if res.get("Fmax") is not None else "?"
    return (f"{header}\n"
            f"{name:28s} {res['IO']:5d} {res['CLB']:5d} {res['TS']:4d} "
            f"{res['MEM']:4d} {res.get('DSP', 0):4d} {res.get('CMVU', 0):5d} "
            f"{res.get('NLDPE', 0):5d} {fm:>10s}")


def main():
    p = argparse.ArgumentParser(description="Run/extract the VTR flow for one ATLAS design.")
    p.add_argument("--rtl", help="Catapult concat_rtl.v to push through VTR")
    p.add_argument("--run-dir", required=True, help="working/output dir for this run")
    p.add_argument("--vtr-root", default=os.environ.get("VTR_ROOT"),
                   help="VTR checkout root (vtr_flow/, .venv/); or set VTR_ROOT")
    p.add_argument("--top", default="myproject")
    p.add_argument("--target", choices=sorted(ARCH_BY_TARGET),
                   help="GEMM target this design used -- selects the arch "
                        "via ARCH_BY_TARGET (ignored if --arch is given)")
    p.add_argument("--nldpe-size",
                   help="NL-DPE crossbar size RxC (e.g. 128x64, 256x64, 512x128, 512x256); "
                        "auto-selects matching XML when --target is nldpe")
    p.add_argument("--arch", help="arch XML override (default: tensor_slice fabric, "
                                  "or ARCH_BY_TARGET[--target])")
    p.add_argument("--extract-only", action="store_true",
                   help="skip the flow, just parse an existing run-dir")
    p.add_argument("--vtr-arg", action="append", default=[],
                   help="extra arg forwarded to run_vtr_flow.py (repeatable)")
    p.add_argument("--include", action="append", default=[],
                   help="extra -include RTL file for VTR blackboxes (repeatable)")
    args = p.parse_args()

    if args.extract_only:
        res = extract_results(args.run_dir)
    else:
        if not args.rtl:
            p.error("--rtl is required unless --extract-only")
        if not args.vtr_root:
            p.error("--vtr-root or VTR_ROOT is required")
        arch = args.arch
        if arch is None and args.nldpe_size:
            parts = args.nldpe_size.lower().split("x")
            if len(parts) != 2:
                p.error(f"--nldpe-size must be RxC (e.g. 512x128), got {args.nldpe_size!r}")
            size_key = (int(parts[0]), int(parts[1]))
            if size_key not in NLDPE_ARCH_BY_SIZE:
                valid = ", ".join(f"{r}x{c}" for r, c in sorted(NLDPE_ARCH_BY_SIZE))
                p.error(f"Unsupported --nldpe-size {args.nldpe_size!r}; valid: {valid}")
            arch = NLDPE_ARCH_BY_SIZE[size_key]
        if arch is None and args.target:
            arch = ARCH_BY_TARGET.get(args.target)
        res = run_flow(args.rtl, args.run_dir, args.vtr_root, top=args.top,
                       arch=arch, extra_args=args.vtr_arg, inc_files=args.include)
    print(format_results(Path(args.run_dir).name, res))


if __name__ == "__main__":
    main()
