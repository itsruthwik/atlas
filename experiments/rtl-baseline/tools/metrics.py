"""Latency metrics for an RTL baseline sim, using the flow's own VCD functions.

Thin wrapper: the beat extraction and the frame/latency arithmetic are
run_atlas_flow._vcd_handshake_beats and _frame_latency_from_beats (the same code
that produces the HLS `[cosim latency]` block), so RTL baseline and HLS numbers
share one definition.

Run under the repo-root .venv (run_atlas_flow imports hls4ml at import time).

    python tools/metrics.py sim.vcd --clk-ns 5 --frames 64 \
        [--in-beats N --out-beats M] [--scope hs_tap] [--clk sclk]

The VCD must contain 1-bit <stream>_TVALID / <stream>_TREADY signals and a clock
directly under the scope `--scope`, with a 1 ps timescale.

Why a tap: _vcd_handshake_beats samples valid/ready at the clock's rising edge and
assumes the VCD lists the clock change before same-timestep changes of registered
signals. XSim does not guarantee that order, so dumping the DUT pins directly
miscounts beats. `--gen-tap` writes a
small probe module that samples the pins at each edge (blocking, before any NBA update) and provides a
sampling clock delayed by 1 ps (a delayed wire; XSim silently omits a pulsed
reg from the VCD), so the parser always sees settled values. The 1 ps
shift is common to every beat and cancels in the latency arithmetic.

    python tools/metrics.py --gen-tap tap.v --dut tb.dut --clk tb.clk \
        --stream mlp_in_rsc --stream layer15_out_rsc
    # compile tap.v with the design, add `hs_tap` as an extra xelab top, run,
    # dumping nothing else (the tap's own $dumpvars writes hs_tap.vcd).
"""
import argparse
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # repo root
sys.path.insert(0, str(ROOT))
import run_atlas_flow as _flow  # noqa: E402

AXIS_PATTERN = r"(.+)_(TVALID|TREADY)$"


def measure(vcd, clk_ns, frames=64, in_beats=None, out_beats=None,
            scope="hs_tap", clk="sclk", pattern=AXIS_PATTERN, quiet=True):
    """Return dict: cold_cyc, queued_cyc, interval_cyc, batch_cyc (per inference =
    total / frames), batch_total_cyc, clk_ns, streams, beats_per_frame."""
    beats = _flow._vcd_handshake_beats(str(vcd), scope, clk, pattern)
    if not beats:
        raise SystemExit(f"no handshake streams under scope '{scope}' in {vcd}")
    names = sorted(beats, key=lambda k: beats[k][0])
    tin, tout = beats[names[0]], beats[names[-1]]
    if out_beats is not None and len(tout) != frames * out_beats:
        raise SystemExit(f"{names[-1]}: {len(tout)} output beats, expected {frames}x{out_beats}")
    if in_beats is not None and len(tin) < frames * in_beats:
        raise SystemExit(f"{names[0]}: {len(tin)} input beats, expected >= {frames}x{in_beats}")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = _flow._frame_latency_from_beats(beats, frames, clk_ns * 1000.0, str(vcd))
    if not quiet:
        print(buf.getvalue(), end="")
    if res is None:
        raise SystemExit("latency extraction failed:\n" + buf.getvalue())
    # _print_latency reports the queued-frame median only in its printed block.
    m = re.search(r"queued-frame latency\s*:\s*median\s+(\d+)", buf.getvalue())
    return {
        "cold_cyc": res["latency_cycles"],
        "queued_cyc": float(m.group(1)) if m else None,
        "interval_cyc": res["interval_cycles_median"],
        "batch_cyc": res.get("batch_cycles_per_inference"),
        "batch_total_cyc": res.get("batch_cycles_total"),
        "clk_ns": clk_ns, "frames": frames,
        "streams": {"in": names[0], "out": names[-1]},
        "beats_per_frame": list(res["beats_per_frame"]),
    }


def tap_verilog(dut, clk, streams, vcd="hs_tap.vcd", valid="TVALID", ready="TREADY"):
    """Verilog for the sampling probe described in the module docstring. `dut` and `clk`
    are hierarchical paths (e.g. tb.dut, tb.clk); `streams` are stream base names; the
    pins are <stream>_<valid> / <stream>_<ready> (AXIS TVALID/TREADY by default, or
    vld/rdy for the `*_rsc_vld` / `*_rsc_rdy` ports)."""
    decl = "".join(f"    reg {s}_{valid}, {s}_{ready};\n" for s in streams)
    samp = "".join(f"        {s}_{valid} = {dut}.{s}_{valid}; {s}_{ready} = {dut}.{s}_{ready};\n"
                   for s in streams)
    return (f"`timescale 1ns/1ps\nmodule hs_tap;\n    wire sclk;\n{decl}    assign #0.001 sclk = {clk};\n"
            f"    initial begin $dumpfile(\"{vcd}\"); $dumpvars(0, hs_tap); end\n"
            f"    always @(posedge {clk}) begin\n{samp}"
            "    end\nendmodule\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("vcd", nargs="?")
    ap.add_argument("--gen-tap", metavar="OUT.v", help="write the sampling probe and exit")
    ap.add_argument("--dut", default="tb.dut", help="(--gen-tap) DUT hierarchical path")
    ap.add_argument("--clk-path", default="tb.clk", help="(--gen-tap) sim clock path")
    ap.add_argument("--stream", action="append", default=[], help="(--gen-tap) stream base name")
    ap.add_argument("--valid-sfx", default="TVALID", help="(--gen-tap) valid pin suffix, e.g. vld")
    ap.add_argument("--ready-sfx", default="TREADY", help="(--gen-tap) ready pin suffix, e.g. rdy")
    ap.add_argument("--pattern", default=AXIS_PATTERN,
                    help="signal-name regex (group 1 stream, group 2 side); "
                         r"for vld/rdy pins use '(.+)_(vld|rdy)$'")
    ap.add_argument("--clk-ns", type=float, help="sim clock period")
    ap.add_argument("--frames", type=int, default=64)
    ap.add_argument("--in-beats", type=int)
    ap.add_argument("--out-beats", type=int)
    ap.add_argument("--scope", default="hs_tap")
    ap.add_argument("--clk", default="sclk", help="clock signal name in the VCD")
    a = ap.parse_args()
    if a.gen_tap:
        Path(a.gen_tap).write_text(tap_verilog(a.dut, a.clk_path, a.stream,
                                              valid=a.valid_sfx, ready=a.ready_sfx))
        return
    if not a.vcd or not a.clk_ns:
        ap.error("vcd and --clk-ns are required")
    r = measure(a.vcd, a.clk_ns, a.frames, a.in_beats, a.out_beats, a.scope, a.clk, a.pattern)
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
