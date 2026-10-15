#!/usr/bin/env python3
"""Simulation-based FIFO sizing for any examples_dup design, on Vitis or Catapult.

Used by run_atlas_flow(..., fifo_auto=True) / `run_atlas_flow.py --fifo-auto` (and so by every
examples_dup design script's --flow runs); also runnable on a finished reference project to see the
classification:

    .venv/bin/python scripts/fifo_auto.py <ref_prj> --tool vitis|catapult [--out DIR]

The reference is a cosim of the design with every inter-layer FIFO at depth DEEP (run by
run_atlas_flow). From its trace (scripts/dataflow_trace.py: per cycle, per FIFO, a beat in / a beat out)
each FIFO is classified by the trend of its per-frame peak occupancy:

  - frames: the FIFO's own pushes split into `frames` windows of B = min(pushes, pops) // frames
    beats (the testbench may push past the last frame, so pushes alone over-count);
  - backlog: the per-frame peak rises over the run (every peak of the last quarter of frames is
    above every peak of the first quarter, frame 0 excluded as warm-up) or the FIFO reached DEEP.
    It sits in front of a slower stage and queues whole frames; its peak only measures how long
    the run was. Depth = min(peak + 1, 2 * B).
  - bounded: otherwise (reconvergent paths, burst mismatch). Depth = peak + 1.
  Every depth is at least MIN_DEPTH. The +1 covers a write-while-full on the peak cycle and
  same-edge push/pop counting.

Depths are keyed by stream; map_fifo_depths.mapping() turns them into the consumer layer's
{layer: {input index: depth}} (HLSConfig LayerName.<layer>.InputFifoDepth).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dataflow_trace  # noqa: E402
import map_fifo_depths  # noqa: E402

DEEP = 1024           # first reference depth of every inter-layer FIFO
DEEP_MAX = 16384      # deepest reference tried (see reference_too_shallow)
PACE_STREAM = 'fifo_pace_in'   # the pacer's output stream in a paced reference (not a design FIFO)
PACE_FILE = 'fifo_pace.txt'    # in the reference project: the pace the testbench reads at run time
# Cycles the pacer adds per frame on top of `pace` (it restarts every frame); the testbench is given
# interval - this. Measured: Vitis pace 36 -> 39-cycle frames (mha_large mvau F3); Catapult pace 167
# -> 176 (mha_large baseline RF 12), pace 158 -> 167.
PACE_OVERHEAD = {'vitis': 3, 'catapult': 9}
MIN_DEPTH = 2
TOLERANCE = 1.005     # a sized run may be at most 0.5 % slower (batch average) than the reference


def internal_edges(prj):
    """{layer: [input index, ...]} for every inter-layer stream of a generated project (its
    firmware/myproject.cpp), i.e. every FIFO an InputFifoDepth entry can size."""
    text = (Path(prj) / 'firmware' / 'myproject.cpp').read_text()
    streams = set(re.findall(r'\b(layer\d+_\w+)\b', text))
    edges, _ = map_fifo_depths.mapping(prj, {s: 1 for s in streams})
    return {layer: sorted(d) for layer, d in edges.items()}


def deep_depths(edges, depth=DEEP):
    return {layer: {i: depth for i in idx} for layer, idx in edges.items()}


def classify(push, pop, frames, deep=DEEP):
    """Per-frame peaks, class and depth of one FIFO from its per-cycle transfers."""
    beats = min(sum(push), sum(pop)) // frames if frames else 0
    occ, c = [], 0
    for a, b in zip(push, pop):
        c += a - b
        occ.append(c)
    peak = max(occ, default=0)
    if beats == 0:
        return dict(cls='idle', beats=0, peak=peak, frame_peaks=[], depth=MIN_DEPTH)
    starts = [i for i, a in enumerate(push) if a][::beats][:frames + 1]
    bounds = starts + [len(occ)] if len(starts) <= frames else starts
    frame_peaks = [max(occ[bounds[k]:bounds[k + 1]] or [0]) for k in range(min(frames, len(bounds) - 1))]
    # frame 0 is warm-up and the last frame drains the pipeline (its peaks are end-of-run effects)
    body = frame_peaks[1:-1] if len(frame_peaks) > 2 else frame_peaks
    q = max(1, len(body) // 4)
    rising = min(body[-q:]) > max(body[:q])
    cls = 'backlog' if rising or peak >= deep else 'bounded'
    peak = max(body) if peak < deep else peak
    depth = min(peak + 1, 2 * beats) if cls == 'backlog' else peak + 1
    return dict(cls=cls, beats=beats, peak=peak, frame_peaks=frame_peaks, depth=max(MIN_DEPTH, depth))


def size(ref_prj, tool, frames, work=None, deep=DEEP):
    """Classify every FIFO of a finished deep-FIFO reference project (every FIFO at `deep`).
    Returns {'fifos': {stream: {...}}, 'depths': {layer: {index: depth}}, 'unmapped': [...]}."""
    ref_prj = Path(ref_prj)
    work = Path(work) if work else ref_prj / 'fifo_trace'
    transfers, _ = dataflow_trace.fifo_transfers(ref_prj, work, tool)
    for s in [s for s in transfers if s.startswith('fifo_pace')]:
        transfers.pop(s)        # the pacer's stream and control channel are not design FIFOs
    fifos = {s: classify(p, q, frames, deep) for s, (p, q) in sorted(transfers.items())}
    depths, unmapped = map_fifo_depths.mapping(ref_prj, {s: f['depth'] for s, f in fifos.items()})
    return dict(fifos=fifos, depths=depths, unmapped=unmapped)


def reference_too_shallow(sized, deep):
    """FIFOs showing that the reference depth itself limited the run: a bounded FIFO that reached
    it (its real need may be larger), or a frame of more than a quarter of it (a reconvergent path
    holding a frame or more would be throttled). A backlog FIFO at the cap is expected."""
    return sorted(s for s, f in sized['fifos'].items()
                  if (f['cls'] == 'bounded' and f['peak'] >= deep - 2) or 4 * f['beats'] > deep)


def idle(sized):
    """FIFOs that moved fewer beats than there were frames (sized at MIN_DEPTH, worth a look)."""
    return sorted(s for s, f in sized['fifos'].items() if f['cls'] == 'idle')


def retry_depths(ref_prj, sized, scale=None):
    """Layer depth map for a retry: bounded FIFOs at `scale` x their depth (backlog ones keep
    theirs), or with scale=None every FIFO at its uncapped reference peak + 1."""
    d = {s: max(MIN_DEPTH, f['peak'] + 1) if scale is None else
         (f['depth'] * scale if f['cls'] == 'bounded' else f['depth']) for s, f in sized['fifos'].items()}
    return map_fifo_depths.mapping(ref_prj, d)[0]


# ── paced reference ────────────────────────────────────────────────────
# The reference gets a pacer at its input: a process that forwards each frame's beats back to back
# and then idles until `pace` cycles have passed, so frames enter at the design's scheduled
# interval. With no input running ahead, no FIFO builds a standing backlog and the peaks are the
# real need (bursts, phase offsets, reconvergent paths). `pace` is a run-time scalar read by the
# testbench from PACE_FILE, so the interval can come from this same build's schedule, written
# between its synthesis and its cosim.

PACER = '''
// FIFO-sizing reference only (scripts/fifo_auto.py): forward each frame's BEATS input beats back to
// back, then idle until `pace` cycles have passed since the frame started.
template <class T, unsigned BEATS> void fifo_pace_frames(hls::stream<T> &in, hls::stream<T> &out, unsigned pace) {
    const unsigned n = pace > BEATS ? pace : BEATS;
FifoPaceLoop:
    for (unsigned t = 0; t < n; t++) {
        #pragma HLS PIPELINE II=1
        #pragma HLS LOOP_TRIPCOUNT min=1 max=4096
        if (t < BEATS) out.write(in.read());
    }
}
'''


def insert_pacer_vitis(prj):
    """Add the pacer and the `pace` port to a written Vitis project (top, header, testbench,
    Python csim bridge). Single-input designs only; returns False (unpaced) otherwise."""
    prj = Path(prj)
    fw, tb, br = prj / 'firmware' / 'myproject.cpp', prj / 'myproject_test.cpp', prj / 'myproject_bridge.cpp'
    hdr = prj / 'firmware' / 'myproject.h'
    src = fw.read_text()
    sig = re.search(r'void myproject\((.*?)\)\s*\{', src, re.S)
    ins = re.findall(r'hls::stream<(\w+)>\s*&(\w+)', sig.group(1))
    tbs = tb.read_text()
    elems = re.findall(r'copy_data<float,\s*\w+,\s*\d+,\s*([^>]+)>', tbs)
    if len(ins) < 2 or len(elems) != 1:
        return False            # output is the last stream; exactly one input expected
    in_t, in_name = ins[0]
    beats = f'(({elems[0]}) / {in_t}::size)'
    src = src.replace('#include "parameters.h"\n', '#include "parameters.h"\n' + PACER, 1)
    src = src.replace(sig.group(0), sig.group(0).replace(sig.group(1), sig.group(1).rstrip() + ',\n    unsigned pace\n'), 1)
    src = re.sub(r'(#pragma HLS INTERFACE axis port=[^\n]*\n)',
                 r'\1    #pragma HLS INTERFACE ap_none port=pace\n    #pragma HLS STABLE variable=pace\n', src, count=1)
    # the first call that reads the input now reads the paced stream
    call = re.search(rf'^([ \t]*)(\S.*\(\s*){in_name}\b(.*;.*)$', src.split('NETWORK INSTANTIATION', 1)[1], re.M)
    old = call.group(0)
    new = (f'{call.group(1)}hls::stream<{in_t}> {PACE_STREAM}("{PACE_STREAM}");\n'
           f'{call.group(1)}#pragma HLS STREAM variable={PACE_STREAM} depth=2\n'
           f'{call.group(1)}fifo_pace_frames<{in_t}, {beats}>({in_name}, {PACE_STREAM}, pace);\n'
           f'{call.group(1)}{call.group(2)}{PACE_STREAM}{call.group(3)}')
    fw.write_text(src.replace(old, new, 1))
    h = hdr.read_text()
    hs = re.search(r'void myproject\((.*?)\);', h, re.S)
    hdr.write_text(h.replace(hs.group(0), hs.group(0).replace(hs.group(1), hs.group(1).rstrip() + ',\n    unsigned pace\n'), 1))
    pace_path = (prj / PACE_FILE).resolve()
    helper = ('\n// FIFO-sizing reference: the pace (cycles per frame) written by the flow between synthesis\n'
              '// and cosim; 0 (no file) = no gap.\n'
              f'static unsigned fifo_pace() {{ std::ifstream f("{pace_path}"); unsigned p = 0; f >> p; return p; }}\n')
    tbs = re.sub(r'(\n(?:int|//[^\n]*\n\s*int) main\()', helper + r'\1', tbs, count=1)
    tbs = re.sub(r'myproject\(([^;]*?)\);', r'myproject(\1, fifo_pace());', tbs)
    if '#include <fstream>' not in tbs:
        tbs = '#include <fstream>\n' + tbs
    tb.write_text(tbs)
    if br.exists():
        b = br.read_text()
        br.write_text(re.sub(r'myproject\(([^;]*?)\);', r'myproject(\1, 0);', b))
    return True


CATAPULT_PACER = '''
// FIFO-sizing reference only (scripts/fifo_auto.py): forward each frame's BEATS input beats back to
// back, then idle until `pace` cycles have passed since the frame started.
#pragma hls_design block
void fifo_pace_frames_stage(ac_channel<{t}> &in, ac_channel<{t}> &out, unsigned pace) {{
    const unsigned BEATS = {beats};
    const unsigned n = pace > BEATS ? pace : BEATS;
    #pragma hls_pipeline_init_interval 1
FifoPaceLoop:
    for (unsigned t = 0; t < 65536; t++) {{
        if (t < BEATS) out.write(in.read());
        if (t + 1 >= n) break;
    }}
}}
'''


def insert_pacer_catapult(prj):
    """Catapult counterpart of insert_pacer_vitis: a pacer block at the input, a `pace` top-level
    scalar (ccs_in, no handshake) read by the testbench from PACE_FILE, the Python bridge passing 0."""
    prj = Path(prj)
    fw, tb, br = prj / 'firmware' / 'myproject.cpp', prj / 'myproject_test.cpp', prj / 'myproject_bridge.cpp'
    hdr = prj / 'firmware' / 'myproject.h'
    src = fw.read_text()
    sig = re.search(r'void CCS_BLOCK\(myproject\)\((.*?)\)\s*\{', src, re.S)
    ins = re.findall(r'ac_channel<(\w+)>\s*&(\w+)', sig.group(1))
    tbs = tb.read_text()
    elems = set(re.findall(r'copy_data<float,\s*\w+,\s*\d+,\s*([^>]+)>', tbs))
    if len(ins) < 2 or len(elems) != 1:
        return False
    in_t, in_name = ins[0]
    beats = f'(({elems.pop()}) / {in_t}::size)'
    src = src.replace('// hls-fpga-machine-learning insert stage-wrapper-definitions\n',
                      '// hls-fpga-machine-learning insert stage-wrapper-definitions\n'
                      + CATAPULT_PACER.format(t=in_t, beats=beats), 1)
    src = src.replace(sig.group(0), sig.group(0).replace(sig.group(1), sig.group(1).rstrip() + ',\n    unsigned pace\n'), 1)
    src = src.replace('#pragma hls_design top\n',
                      '#pragma hls_design top\n#pragma hls_resource pace:rsc variables="pace" '
                      'map_to_module="ccs_ioport.ccs_in"\n', 1)
    body = src.split('NETWORK INSTANTIATION', 1)
    call = re.search(rf'^([ \t]*)(\S.*\(\s*){in_name}\b(.*;.*)$', body[1], re.M)
    new = (f'{call.group(1)}#pragma hls_fifo_depth 2\n'
           f'{call.group(1)}static ac_channel<{in_t}> {PACE_STREAM};\n'
           f'{call.group(1)}fifo_pace_frames_stage({in_name}, {PACE_STREAM}, pace);\n'
           f'{call.group(1)}{call.group(2)}{PACE_STREAM}{call.group(3)}')
    fw.write_text(body[0] + 'NETWORK INSTANTIATION' + body[1].replace(call.group(0), new, 1))
    h = hdr.read_text()
    hs = re.search(r'void myproject\((.*?)\);', h, re.S) or re.search(r'void CCS_BLOCK\(myproject\)\((.*?)\);', h, re.S)
    hdr.write_text(h.replace(hs.group(0), hs.group(0).replace(hs.group(1), hs.group(1).rstrip() + ',\n    unsigned pace\n'), 1))
    pace_path = (prj / PACE_FILE).resolve()
    helper = ('\n// FIFO-sizing reference: the pace (cycles per frame) written by the flow between synthesis\n'
              '// and cosim; 0 (no file) = no gap.\n'
              f'static unsigned fifo_pace() {{ std::ifstream f("{pace_path}"); unsigned p = 0; f >> p; return p; }}\n')
    tbs = re.sub(r'(\nCCS_MAIN\()', helper + r'\1', tbs, count=1)
    tbs = re.sub(r'myproject\(([^;]*?)\);', r'myproject(\1, fifo_pace());', tbs)
    if '#include <fstream>' not in tbs:
        tbs = '#include <fstream>\n' + tbs
    tb.write_text(tbs)
    if br.exists():
        br.write_text(re.sub(r'myproject\(([^;]*?)\);', r'myproject(\1, 0);', br.read_text()))
    return True


def schedule_interval_catapult(prj):
    """Design interval from rtl.rpt: the largest block throughput, the pacer excluded."""
    rpt = next(iter(sorted((Path(prj) / 'myproject_prj').glob('*/rtl.rpt'))), None)
    best = 0
    in_table = False
    for line in rpt.read_text().splitlines():
        if line.strip().startswith('Process') and 'Throughput' in line:
            in_table, cols = True, line.split()
            continue
        if in_table:
            tok = line.split()
            if not tok or tok[0].startswith('Design'):
                break
            if tok[0].startswith('/myproject/') and 'fifo_pace' not in tok[0] and len(tok) >= 4:
                best = max(best, int(tok[3]))
    return best


def schedule_interval_vitis(prj):
    """Design interval from the csynth report: the largest dataflow-process interval, the pacer
    excluded. A process whose latency csynth cannot fix statically (hls4ml's Resource dense kernels
    report e.g. 30-64) gets an interval range; the minimum is what it runs at in simulation (mha_small
    RF 2: 102-110 reported, 101 measured), so the minimum is used. Pacing at the minimum errs fast,
    which only costs depth on FIFOs the trend rule then caps; the maximum would pace too slow and
    under-measure reconvergent FIFOs."""
    rpt = Path(prj) / 'myproject_prj' / 'solution1' / 'syn' / 'report' / 'myproject_csynth.rpt'
    best = 0
    for line in rpt.read_text().splitlines():
        cols = [c.strip() for c in line.split('|')]
        if len(cols) > 9 and cols[1].endswith('_U0') and not cols[1].startswith('fifo_pace'):
            try:
                best = max(best, int(cols[7]))   # Interval min (cols[8] is the max)
            except ValueError:
                pass
    return best


def insert_pacer(prj, tool):
    return insert_pacer_catapult(prj) if tool == 'catapult' else insert_pacer_vitis(prj)


def schedule_interval(prj, tool):
    return schedule_interval_catapult(prj) if tool == 'catapult' else schedule_interval_vitis(prj)


def write_pace(prj, pace):
    (Path(prj) / PACE_FILE).write_text(f'{int(pace)}\n')


def report(sized):
    lines = ['| FIFO | class | beats/frame | peak | per-frame peaks (first ... last) | depth |',
             '|---|---|---|---|---|---|']
    for s, f in sized['fifos'].items():
        fp = f['frame_peaks']
        trend = ' '.join(map(str, fp[:4])) + (' ... ' + ' '.join(map(str, fp[-4:])) if len(fp) > 8 else '')
        lines.append(f"| {s} | {f['cls']} | {f['beats']} | {f['peak']} | {trend} | {f['depth']} |")
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('prj', help='finished deep-FIFO reference project (cosim run)')
    ap.add_argument('--tool', choices=['vitis', 'catapult'], required=True)
    ap.add_argument('--frames', type=int, default=None, help='testbench frames (default: results.json)')
    ap.add_argument('--out', default=None, help='trace work dir (default <prj>/fifo_trace)')
    args = ap.parse_args()
    frames = args.frames or json.loads((Path(args.prj) / 'results.json').read_text())['cosim']['batch_frames']
    sized = size(args.prj, args.tool, frames, args.out)
    print(report(sized))
    print(json.dumps(sized['depths']))
    if sized['unmapped']:
        print('streams with no consumer layer (not sizable by InputFifoDepth):', ', '.join(sized['unmapped']))


if __name__ == '__main__':
    main()
