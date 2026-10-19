#!/usr/bin/env python3
"""Turn measured FIFO depths into per-layer InputFifoDepth config entries.

Reads a project's peak occupancy per inter-layer stream, finds the layer that reads each stream
(and at which input index) from the dataflow calls in firmware/myproject.cpp, and prints the
{layer: {input_index: depth}} entries to paste into a design's HLSConfig LayerName.

Depth sources:
  - <prj>/fifo_depths.json, written by a profiling run (--fifo-opt, Vitis baseline flow)
  - the cosim's channel files (<prj>/myproject_prj/solution1/.autopilot/db/channel_depth_info),
    written by every Vitis cosim; used with --from-cosim, e.g. for a GEMM flow run with every FIFO
    deep (--no-impl --hls Model.FifoDepth=4096)

    .venv/bin/python scripts/map_fifo_depths.py <prj>
    .venv/bin/python scripts/map_fifo_depths.py <prj> --from-cosim

A peak measured with deep FIFOs is only a real need where no stage is a bottleneck; check with
scripts/dataflow_trace.py before pinning (see DSE.md, "Scope and FIFO depths").
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

CALL = re.compile(r'^\s*(?:nnet::)?[A-Za-z_0-9]+(?:<.*>)?\((.*)\);\s*//\s*(\S+)\s*$')
BARE_CALL = re.compile(r'^\s*(?:nnet::)?[A-Za-z_0-9]+(?:<.*>)?\((.*)\);\s*$')


def depths_from_json(prj):
    return {k: v['optimized'] for k, v in json.loads((Path(prj) / 'fifo_depths.json').read_text()).items()}


def depths_from_cosim(prj):
    db = Path(prj) / 'myproject_prj' / 'solution1' / '.autopilot' / 'db'
    with zipfile.ZipFile(db / 'channel_depth_info' / 'channel.zip') as z:
        files = {n: z.read(n).decode() for n in z.namelist()}
    out = {}
    for line in (db / 'channel_info.csv').read_text().splitlines():
        cols = line.split(',')
        if len(cols) < 4 or cols[3].strip() not in files:
            continue
        out[cols[1].strip()[:-2]] = int(files[cols[3].strip()].strip().splitlines()[-1])   # drop '_U'
    return out


def mapping(prj, depths):
    """{layer: {input_index: depth}}, and the streams no layer reads."""
    calls, pending = [], []
    for line in (Path(prj) / 'firmware' / 'myproject.cpp').read_text().splitlines():
        m = CALL.match(line)
        if m:
            calls.append((m.group(2), pending + [a.strip() for a in m.group(1).split(',')]))
            pending = []
            continue
        # A call without the `// <layer>` comment directly above a commented call belongs to that
        # call's layer: the GEMM flows emit the IP call bare and comment only the unpack on the next
        # line. Any other line in between (e.g. a Catapult stage function's closing brace) drops it.
        m = BARE_CALL.match(line)
        pending = [a.strip() for a in m.group(1).split(',')] if m else []
    # the top-level input stream is written by the testbench, before any call
    top_in = {a for _, args in calls for a in args if a.endswith('_in') or a.endswith('_input')}
    out, written, read = {}, set(top_in), set()
    for layer, args in calls:
        streams = [a for a in args if a in top_in or re.fullmatch(r'layer\d+_\w+', a)]
        ins = [s for s in streams if s in written]
        for s in ins:
            if s in depths:
                out.setdefault(layer, {})[ins.index(s)] = depths[s]
                read.add(s)
        written.update(streams)
    return out, sorted(set(depths) - read)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('prj', help='hls4ml project directory')
    ap.add_argument('--from-cosim', action='store_true', help="read the cosim's channel files instead of fifo_depths.json")
    a = ap.parse_args()
    depths = depths_from_cosim(a.prj) if a.from_cosim else depths_from_json(a.prj)
    entries, unmapped = mapping(a.prj, depths)
    for layer, e in entries.items():
        print(f"            '{layer}': {{'InputFifoDepth': {{{', '.join(f'{i}: {d}' for i, d in sorted(e.items()))}}}}},")
    if unmapped:
        print('# streams with no reading layer here (set by the flow itself, e.g. GEMM pack/unpack):', ', '.join(unmapped))


if __name__ == '__main__':
    main()
