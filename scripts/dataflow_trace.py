#!/usr/bin/env python3
"""Per-process and per-FIFO dataflow analysis of a Vitis HLS cosim, from a VCD trace.

The cosim's own VCD only carries the top-level stream handshakes. This tool re-runs the
cosim's compiled xsim snapshot (no re-synthesis) with every dataflow process's block
handshake and every inter-process FIFO's push/pop/full/empty logged, then reports, per
process: frames done, steady-state interval, and how its active cycles split into
running / blocked on a full output FIFO / starved on an empty input FIFO; and per FIFO:
occupancy over time, peak, and time spent full.

    # 1. trace: copies <prj>/myproject_prj/solution1/sim to OUT/sim and re-runs xsim there
    .venv/bin/python scripts/dataflow_trace.py trace <prj> OUT
    # 2. analyze: tables to OUT/report.md, plots to OUT/*.png
    .venv/bin/python scripts/dataflow_trace.py analyze <prj> OUT

<prj> is the hls4ml project directory (holding myproject_prj/). The evidence project is
only read; everything written goes under OUT.

    # Catapult (SCVerify/Questa) projects: add --tool catapult to either command
    .venv/bin/python scripts/dataflow_trace.py trace --tool catapult <prj> OUT
    .venv/bin/python scripts/dataflow_trace.py analyze --tool catapult <prj> OUT

Catapult trace: no simulator is re-run. SCVerify's vsim.wlf already holds, for every
`<var>_cns_pipe` (ccs_pipe) instance, din_vld/din_rdy (write side), dout_vld/dout_rdy (read
side), write_stall/read_stall and the FIFO's own count/peak registers, plus the top-level
streams and each block's core_wen. Re-running vsim from a copy is impractical (the run is
driven by Catapult's Tcl under MGC_HOME with paths relative to the project root, a SystemC
testbench and library mappings), so wlf2vcd converts the WLF and the result is filtered to
those signals -> OUT/trace.vcd. If there is no WLF, the cosim's own myproject.vcd is
filtered instead (only useful if it carries the pipes).
Catapult has no ap_idle/ap_done, so a block is "active" from its first to its last channel
transfer, and a frame is one 1/N share of its output beats (N = testbench frames):
    blocked  active, and a write is pending on a full output pipe (din_vld & ~din_rdy)
    starved  active, not blocked, and a read is pending on an empty input pipe (dout_rdy & ~dout_vld)
    running  active and neither
Recommended depth (Catapult):
    never full at its configured depth: peak + 1. The +1 covers a write-while-full stall on the
      peak cycle and same-edge push/pop counting; timing is data-independent, so the peak over
      all frames is the worst case.
    full at its configured depth: the peak is capped by that depth. If the reader is rarely
      starved (< 10% of its active cycles) the reader is the bottleneck and the FIFO fills at
      any depth, so sweep smaller depths for the smallest one that keeps the interval. If the
      reader is starved a meaningful share, the depth is what limits it: profile at a larger depth.

Process state per cycle (a process is "active" when its ap_idle is low):
    blocked  active, and an output FIFO it writes is full
    starved  active, not blocked, and an input FIFO it reads is empty
    running  active and neither
blocked/starved are inferred from FIFO full/empty flags, not from the process's internal
stall state, so a process that is merely between reads can show as starved.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

XSIM = os.environ.get('ATLAS_XSIM') or shutil.which('xsim') or 'xsim'  # Vivado's xsim, from PATH

TRACE_TCL = r"""# Log every dataflow process's block handshake and every FIFO's push/pop/full/empty.
set dut /apatb_myproject_top/AESL_inst_myproject
open_vcd trace.vcd
log_vcd $dut/ap_clk
foreach s [get_objects -quiet $dut/*_TVALID $dut/*_TREADY] { log_vcd $s }
set n 0
foreach sc [get_scopes $dut/*] {
    foreach sig {ap_start ap_done ap_idle ap_ready ap_continue if_write if_full_n if_read if_empty_n} {
        foreach o [get_objects -quiet $sc/$sig] { log_vcd $o; incr n }
    }
}
puts "trace: logging $n signals"
run all
flush_vcd
close_vcd
quit
"""


# ── trace ──────────────────────────────────────────────────────────────────────

def trace(prj, out):
    src = Path(prj) / 'myproject_prj' / 'solution1' / 'sim'
    dst = Path(out) / 'sim'
    if dst.exists():
        shutil.rmtree(dst)
    # symlinks=True: the cosim's wrapc folders hold links to testbench data that xsim does not
    # need and that can dangle once the project has been moved
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns('*.wdb', '*.vcd'))
    vdir = dst / 'verilog'
    (vdir / 'trace.tcl').write_text(TRACE_TCL)
    # Pass the testbench's own plusargs (Vitis 2025.x's UVM testbench needs UVM_TESTNAME, else it stops at time 0).
    plus = []
    run_xsim = vdir / 'run_xsim.sh'
    if run_xsim.exists():
        for arg in re.findall(r'-testplusarg\s+"([^"]+)"', run_xsim.read_text()):
            plus += ['-testplusarg', arg]
    with open(vdir / 'trace_xsim.log', 'w') as log:
        rc = subprocess.run([XSIM, *plus, '--noieeewarnings', 'myproject', '-tclbatch', 'trace.tcl'],
                            cwd=vdir, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f'xsim rc={rc}; trace {vdir / "trace.vcd"}')
    return rc


# ── VCD ────────────────────────────────────────────────────────────────────────

def read_vcd(path, full_path=False):
    """{(scope, name): [(time, value), ...]} for the scalar signals in a VCD. With
    full_path, scope is the whole '/'-joined hierarchy (same-named scopes such as every
    pipe's FIFO then stay distinct)."""
    ids, scope, changes = {}, [], defaultdict(list)
    t = 0
    with open(path) as f:
        in_defs = True
        for line in f:
            if in_defs:
                tok = line.split()
                if not tok:
                    continue
                if tok[0] == '$scope':
                    scope.append(tok[2])
                elif tok[0] == '$upscope':
                    scope.pop()
                elif tok[0] == '$var':
                    ids.setdefault(tok[3], []).append((('/'.join(scope) if full_path else scope[-1] if scope else ''), tok[4]))
                elif tok[0] == '$enddefinitions':
                    in_defs = False
                continue
            c = line[0]
            if c == '#':
                t = int(line[1:])
            elif c in '01xzXZ':
                for key in ids.get(line[1:].strip(), ()):
                    changes[key].append((t, 1 if c == '1' else 0))
            elif c == 'b':
                v, i = line[1:].split()
                for key in ids.get(i, ()):
                    changes[key].append((t, int(v, 2) if set(v) <= {'0', '1'} else 0))
    return changes


def sampler(changes, edges):
    """Value of a signal as sampled by each rising clock edge: the value held just before
    the edge. A change stamped at the edge time itself is caused by that edge (a register
    update, or logic fed by one) and belongs to the next cycle."""
    out, j, v = [], 0, 0
    for te in edges:
        while j < len(changes) and changes[j][0] < te:
            v = changes[j][1]
            j += 1
        out.append(v)
    return out


# ── RTL connectivity ───────────────────────────────────────────────────────────

def fifo_map(myproject_v):
    """{fifo_instance: (writer_process, reader_process)} from the dataflow top module."""
    text = Path(myproject_v).read_text()
    fifos = {}
    for m in re.finditer(r'^\s*myproject_(?:fifo|start_for)\S*\s+(\S+)\s*\((.*?)\);', text, re.M | re.S):
        inst, body = m.group(1), m.group(2)
        w = re.search(r'\.if_write\((\w+?_U0)_\w+\)', body)
        r = re.search(r'\.if_read\((\w+?_U0)_\w+\)', body)
        fifos[inst] = (w.group(1) if w else None, r.group(1) if r else None)
    return fifos


def short(name):
    """Readable process name: drop the template-argument soup and the _U0 suffix."""
    n = re.sub(r'_U0$', '', name)
    m = re.match(r'gemm_stream_gemm_(\w+?)_wrapper', n)     # GEMM IP: keep the node name
    if m:
        return f'gemm {m.group(1)}'
    tail = re.search(r'_(config\d+|\d+)$', n)               # disambiguate same-kernel instances
    n = re.sub(r'_(array|packed|ap_fixed|ap_uint|stream)_.*', '', n)
    return n + (f' ({tail.group(1)})' if tail and not n.endswith(tail.group(1)) else '')


# ── analysis ───────────────────────────────────────────────────────────────────

def analyze(prj, out):
    prj, out = Path(prj), Path(out)
    vcd = out / 'sim' / 'verilog' / 'trace.vcd'
    ch = read_vcd(vcd)
    top = 'AESL_inst_myproject'
    clk = ch[(top, 'ap_clk')]
    edges = [t for t, v in clk if v == 1]
    ncyc = len(edges)
    fifos = fifo_map(prj / 'myproject_prj' / 'solution1' / 'syn' / 'verilog' / 'myproject.v')
    procs = sorted({s for s, n in ch if s.endswith('_U0') and n == 'ap_idle'})
    sig = lambda s, n: sampler(ch.get((s, n), []), edges)

    full = {f: [1 - x for x in sig(f, 'if_full_n')] for f in fifos if (f, 'if_full_n') in ch}
    empty = {f: [1 - x for x in sig(f, 'if_empty_n')] for f in fifos if (f, 'if_empty_n') in ch}
    # A transfer happens only when the handshake completes: a push is if_write with room
    # (if_full_n), a pop is if_read with data (if_empty_n). A producer may hold if_write
    # high while the FIFO is full, so counting if_write alone over-counts pushes.
    wr, rd = {}, {}
    for f in fifos:
        w, fn = sig(f, 'if_write'), sig(f, 'if_full_n')
        r, en = sig(f, 'if_read'), sig(f, 'if_empty_n')
        wr[f] = [a & b for a, b in zip(w, fn)] if (f, 'if_full_n') in ch else w
        rd[f] = [a & b for a, b in zip(r, en)] if (f, 'if_empty_n') in ch else r
    outs, ins = defaultdict(list), defaultdict(list)
    for f, (w, r) in fifos.items():
        if f.startswith('start_for'):
            continue        # dataflow start tokens, not data
        if w:
            outs[w].append(f)
        if r:
            ins[r].append(f)

    rows = []
    for p in procs:
        idle = sig(p, 'ap_idle')
        done = [i for i, v in enumerate(sig(p, 'ap_done')) if v]
        # a done held high over several cycles is one completion
        done = [d for k, d in enumerate(done) if k == 0 or d != done[k - 1] + 1]
        act = blk = stv = 0
        for i in range(ncyc):
            if idle[i]:
                continue
            act += 1
            if any(full[f][i] for f in outs[p] if f in full):
                blk += 1
            elif any(empty[f][i] for f in ins[p] if f in empty):
                stv += 1
        gaps = [b - a for a, b in zip(done, done[1:])]
        steady = sorted(gaps[len(gaps) // 2:])
        ii = steady[len(steady) // 2] if steady else None
        rows.append(dict(p=p, frames=len(done), ii=ii, act=act, blk=blk, stv=stv,
                         run=act - blk - stv, first_done=done[0] if done else None))

    occ = {}
    for f in fifos:
        if f.startswith('start_for'):
            continue
        o, c = [], 0
        for i in range(ncyc):
            c += wr[f][i] - rd[f][i]
            o.append(c)
        occ[f] = o

    rows.sort(key=lambda r: (r['first_done'] is None, r['first_done'] or 0))
    md = [f'# Dataflow trace: {prj}', '',
          f'{ncyc} cycles traced. Process cycles are split while active (ap_idle low): blocked = an '
          'output FIFO is full, starved = an input FIFO is empty (and not blocked), running = neither. '
          'interval = median gap between ap_done pulses over the second half of the run.', '',
          '| process | frames | interval (cyc) | active | running | blocked (out full) | starved (in empty) |',
          '|---|---|---|---|---|---|---|']
    for r in rows:
        pct = lambda x: f"{x} ({100 * x / r['act']:.0f}%)" if r['act'] else str(x)
        md.append(f"| {short(r['p'])} | {r['frames']} | {r['ii'] if r['ii'] is not None else '-'} | {r['act']} | "
                  f"{pct(r['run'])} | {pct(r['blk'])} | {pct(r['stv'])} |")
    md += ['', '| FIFO | writer -> reader | peak occupancy | cycles full | cycles empty |', '|---|---|---|---|---|']
    for f, o in occ.items():
        w, r = fifos[f]
        md.append(f"| {re.sub(r'_U$', '', f)} | {short(w or '?')} -> {short(r or '?')} | {max(o)} | "
                  f"{sum(full.get(f, [0]))} | {sum(empty.get(f, [0]))} |")
    # Self-check: over a complete run every FIFO drains, so pushes must equal pops. A mismatch
    # means the handshake sampling is off and the occupancy numbers above are not trustworthy.
    bad = [f for f in occ if sum(wr[f]) != sum(rd[f])]
    md += ['', ('Check: pushes == pops on every FIFO.' if not bad else
                f"**Check FAILED: pushes != pops on {', '.join(bad)}; occupancy for these is unreliable.**")]
    (out / 'report.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    # process timeline: one row per process, colour by state
    fig, ax = plt.subplots(figsize=(14, 0.32 * len(rows) + 1.2), dpi=130)
    colors = {'run': '#2ca02c', 'blk': '#d62728', 'stv': '#ff7f0e'}
    for y, r in enumerate(rows):
        p = r['p']
        idle = sig(p, 'ap_idle')
        state = []
        for i in range(ncyc):
            if idle[i]:
                state.append(None)
            elif any(full[f][i] for f in outs[p] if f in full):
                state.append('blk')
            elif any(empty[f][i] for f in ins[p] if f in empty):
                state.append('stv')
            else:
                state.append('run')
        i = 0
        while i < ncyc:
            s = state[i]
            j = i
            while j < ncyc and state[j] == s:
                j += 1
            if s:
                ax.broken_barh([(i, j - i)], (y - 0.4, 0.8), color=colors[s], linewidth=0)
            i = j
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([short(r['p']) for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel('cycle')
    ax.set_title('Process state: green running, red blocked (output FIFO full), orange starved (input FIFO empty), '
                 'blank idle', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'timeline.png')
    plt.close(fig)
    # FIFO occupancy
    fig, ax = plt.subplots(figsize=(14, 5), dpi=130)
    for f, o in occ.items():
        if max(o) > 1:
            ax.plot(o, linewidth=0.8, label=re.sub(r'_U$', '', f))
    ax.set_xlabel('cycle')
    ax.set_ylabel('occupancy (beats)')
    ax.set_title('FIFO occupancy (FIFOs that ever hold more than one beat)', fontsize=9)
    ax.legend(fontsize=6, ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'fifo_occupancy.png')
    plt.close(fig)


# ── Catapult ───────────────────────────────────────────────────────────────────

def msim_dir(prj):
    """The SCVerify Questa RTL sim directory of a Catapult project (read-only)."""
    hits = sorted((Path(prj) / 'myproject_prj').glob('*/scverify/rtl_v_msim'))
    if not hits:
        sys.exit(f'no myproject_prj/*/scverify/rtl_v_msim under {prj}: run SCVerify RTL cosim first')
    return hits[-1]


def find_wlf2vcd():
    w = os.environ.get('ATLAS_WLF2VCD') or shutil.which('wlf2vcd')
    return w if w and Path(w).exists() else None


# Signals kept from the WLF. Data buses are dropped (they are per-bit and dominate the size).
def _keep(scope, name):
    leaf = scope.rsplit('/', 1)[-1]
    if scope.endswith('dut_inst'):
        return name == 'clk' or bool(re.fullmatch(r'\w+_rsc_(vld|rdy)', name))
    if leaf.endswith('_cns_pipe'):
        return name in ('din_vld', 'din_rdy', 'dout_vld', 'dout_rdy', 'write_stall', 'read_stall')
    if leaf == 'FIFO' and scope.rsplit('/', 2)[-2].endswith('_cns_pipe'):
        return name in ('fifo_sz', 'count', 'peak')
    return name in ('core_wen', 'res_stream_rsci_wen_comp')


def filter_vcd(src, dst):
    """Copy of the VCD `src` holding only the signals _keep() selects. Returns the count."""
    scope, keep, pend, n = [], set(), [], 0
    with open(src) as f, open(dst, 'w') as o:
        in_defs = True
        for line in f:
            if in_defs:
                tok = line.split()
                if not tok:
                    continue
                if tok[0] == '$scope':
                    scope.append(tok[2])
                    pend.append(line)
                elif tok[0] == '$upscope':
                    scope.pop()
                    if pend:
                        pend.pop()          # scope never opened: nothing kept inside
                    else:
                        o.write(line)
                elif tok[0] == '$var':
                    if _keep('/'.join(scope), tok[4]):
                        for pl in pend:
                            o.write(pl)
                        pend.clear()
                        o.write(line)
                        keep.add(tok[3])
                        n += 1
                elif tok[0] == '$enddefinitions':
                    in_defs = False
                    o.write(line)
                elif not scope or tok[0] in ('$timescale', '$end', '$date', '$version') or tok[0][0] != '$':
                    o.write(line)
                continue
            c = line[0]
            if c == '#':
                o.write(line)
            elif c in '01xzXZ':
                if line[1:].strip() in keep:
                    o.write(line)
            elif c == 'b':
                if line.split()[1] in keep:
                    o.write(line)
    return n


def trace_catapult(prj, out):
    sim = msim_dir(prj)
    full = Path(out) / 'full.vcd'
    wlf2vcd, wlf = find_wlf2vcd(), sim / 'vsim.wlf'
    if wlf.exists() and wlf2vcd:
        r = subprocess.run([wlf2vcd, '-quiet', '-o', str(full), str(wlf)], capture_output=True, text=True)
        src = full if r.returncode == 0 and full.exists() else None
    else:
        src = None
    if src is None:
        src = sim / 'myproject.vcd'     # fall back to the cosim's own dump (read only)
        if not src.exists():
            sys.exit('no usable vsim.wlf (+ wlf2vcd) or myproject.vcd in ' + str(sim))
    n = filter_vcd(src, Path(out) / 'trace.vcd')
    if full.exists():
        full.unlink()       # the unfiltered dump is large and only an intermediate
    if n < 3:
        sys.exit(f'trace: only {n} signals found; the waveform lacks the *_cns_pipe signals')
    print(f'trace: {n} signals from {src.name}; trace {Path(out) / "trace.vcd"}')
    return 0


def catapult_fifos(prj):
    """({var: (width, depth)}, {var: (writer_block, reader_block)}, top_in, top_out)."""
    v1 = Path(prj) / 'myproject_prj' / 'myproject.v1'
    cfg = {}
    for m in re.finditer(r'^(\w+)\s+(\w+_cns_pipe)\s+\S+\s+(\d+)\s+(\d+)\s', (v1 / 'nnet_layer_results.txt').read_text(), re.M):
        cfg[m.group(2)] = (int(m.group(3)), int(m.group(4)))
    text = (v1 / 'concat_rtl.v').read_text()
    conn = {}
    # ccs_pipe_v6: register FIFO; my_mem_pipe: RAM-backed pipe (rp_ram), same ports
    for m in re.finditer(r'(?:ccs_pipe_v6|my_mem_pipe)\s*#\(.*?\)\s*(\w+_cns_pipe)\s*\((.*?)\);', text, re.S):
        body = m.group(2)
        w = re.search(r'\.din_rdy\(\w+?_n_(\w+_inst)\)', body)
        r = re.search(r'\.dout_vld\(\w+?_n_(\w+_inst)\)', body)
        conn[m.group(1)] = (w.group(1) if w else None, r.group(1) if r else None)
    top = re.search(r'^module\s+myproject\s*\(.*?endmodule', text, re.M | re.S)
    tin = tout = None
    if top:
        ins = re.findall(r'input\s+(?:\[[^\]]*\]\s*)?(\w+)_rsc_vld', top.group(0))
        outs = re.findall(r'output\s+(?:\[[^\]]*\]\s*)?(\w+)_rsc_vld', top.group(0))
        tin, tout = (ins[0] if len(ins) == 1 else None), (outs[0] if len(outs) == 1 else None)
    return cfg, conn, tin, tout


def analyze_catapult(prj, out):
    prj, out = Path(prj), Path(out)
    ch = read_vcd(out / 'trace.vcd', full_path=True)
    dut = next(s for s, n in ch if s.endswith('dut_inst') and n == 'clk')
    edges = [t for t, v in ch[(dut, 'clk')] if v == 1]
    ncyc = len(edges)
    cfg, conn, tin, tout = catapult_fifos(prj)
    sig = lambda s, n: sampler(ch.get((s, n), []), edges)
    zeros = [0] * ncyc
    pipes = {}
    for s, n in list(ch):
        if s.endswith('_cns_pipe') and n == 'din_vld':
            pipes[s.rsplit('/', 1)[-1]] = s
    pipes = dict(sorted(pipes.items()))
    wv, wr, rv, rr, wr_ok, rd_ok, occ, full = {}, {}, {}, {}, {}, {}, {}, {}
    for f, s in pipes.items():
        wv[f], wr[f], rv[f], rr[f] = sig(s, 'din_vld'), sig(s, 'din_rdy'), sig(s, 'dout_vld'), sig(s, 'dout_rdy')
        # A beat moves only when valid and ready are both high, sampled at the clock edge.
        wr_ok[f] = [a & b for a, b in zip(wv[f], wr[f])]
        rd_ok[f] = [a & b for a, b in zip(rv[f], rr[f])]
        o, c = [], 0
        for i in range(ncyc):
            c += wr_ok[f][i] - rd_ok[f][i]
            o.append(c)
        occ[f] = o
        depth = cfg.get(f, (0, 0))[1]
        full[f] = [int(depth > 0 and x >= depth) for x in o]

    # Blocks and the channels they touch. Top-level streams stand in for a missing pipe.
    blocks = sorted({b for w, r in conn.values() for b in (w, r) if b})
    ins, outs = defaultdict(list), defaultdict(list)     # block -> [(valid, ready)] series
    for f, (w, r) in conn.items():
        if f not in pipes:
            continue
        if w:
            outs[w].append((wv[f], wr[f]))
        if r:
            ins[r].append((rv[f], rr[f]))
    for stream, table, blks in ((tin, ins, [b for b in blocks if not ins[b]]),
                                (tout, outs, [b for b in blocks if not outs[b]])):
        if stream and len(blks) == 1:
            table[blks[0]].append((sig(dut, stream + '_rsc_vld'), sig(dut, stream + '_rsc_rdy')))
    nfr = None
    for log in (prj / 'tb_data' / 'rtl_cosim_results.log', prj / 'tb_data' / 'tb_input_features.dat'):
        if log.exists():
            nfr = sum(1 for l in log.read_text().splitlines() if l.strip())
            break

    rows, states = [], {}
    for b in blocks:
        moves = [0] * ncyc
        for v, r in ins[b] + outs[b]:
            moves = [m | (x & y) for m, x, y in zip(moves, v, r)]
        idx = [i for i, m in enumerate(moves) if m]
        lo, hi = (idx[0], idx[-1]) if idx else (0, -1)
        st = []
        for i in range(ncyc):
            if not lo <= i <= hi:
                st.append(None)
            elif any(v[i] and not r[i] for v, r in outs[b]):
                st.append('blk')
            elif any(r[i] and not v[i] for v, r in ins[b]):
                st.append('stv')
            else:
                st.append('run')
        states[b] = st
        act = hi - lo + 1
        blk, stv = st.count('blk'), st.count('stv')
        # frame completions: every (output beats / N)-th output beat
        ob = [0] * ncyc
        for v, r in outs[b]:
            ob = [m + (x & y) for m, x, y in zip(ob, v, r)]
        times = [i for i, k in enumerate(ob) for _ in range(k)]
        frames = ii = None
        # The run stops at the last output, so a block may have started the next frame's
        # beats (lookahead); floor to whole frames and ignore that tail.
        if nfr and len(times) >= nfr:
            per = len(times) // nfr
            done = times[per - 1::per][:nfr]
            frames = len(done)
            gaps = sorted(y - x for x, y in zip(done, done[1:]))
            steady = gaps[len(gaps) // 2:]
            ii = steady[len(steady) // 2] if steady else None
        rows.append(dict(p=b, frames=frames, ii=ii, act=act, blk=blk, stv=stv, run=act - blk - stv,
                         first=lo, beats=len(times)))
    rows.sort(key=lambda r: r['first'])

    md = [f'# Dataflow trace (Catapult): {prj}', '',
          f'{ncyc} cycles traced. Catapult exposes no ap_idle, so a block is active from its first to its last '
          'channel transfer; while active, blocked = a write is pending on a full output pipe, starved = a read is '
          'pending on an empty input pipe (and not blocked), running = neither. interval = median gap between '
          f'frame completions (every 1/{nfr or "N"} of the block\'s output beats) over the second half of the run.', '',
          '| block | frames | interval (cyc) | active | running | blocked (out full) | starved (in empty) |',
          '|---|---|---|---|---|---|---|']
    for r in rows:
        pct = lambda x: f"{x} ({100 * x / r['act']:.0f}%)" if r['act'] else str(x)
        md.append(f"| {re.sub(r'_stage_inst$|_inst$', '', r['p'])} | {r['frames'] if r['frames'] is not None else '-'} | "
                  f"{r['ii'] if r['ii'] is not None else '-'} | {r['act']} | {pct(r['run'])} | {pct(r['blk'])} | {pct(r['stv'])} |")
    md += ['', '| FIFO | writer -> reader | width | configured depth | peak occupancy | RTL peak reg | cycles full | '
           'recommended depth |', '|---|---|---|---|---|---|---|---|']
    short_b = lambda b: re.sub(r'_stage_inst$|_inst$', '', b) if b else 'top'
    by_block = {r['p']: r for r in rows}
    STARVED_SHARE = 0.10    # reader starved more than this while active => depth-limited, not reader-bound
    notes = []
    for f, s in pipes.items():
        w, r = conn.get(f, (None, None))
        width, depth = cfg.get(f, (0, 0))
        peak = max(occ[f], default=0)
        nfull = sum(full[f])
        rtl_peak = max((v for _, v in ch.get((s + '/FIFO', 'peak'), [])), default='-')
        if not nfull:
            rec = str(peak + 1)
        else:
            rr_ = by_block.get(r)
            share = rr_['stv'] / rr_['act'] if rr_ and rr_['act'] else 0.0
            if share < STARVED_SHARE:
                rec = 'full: reader is the bottleneck, sweep smaller'
            else:
                rec = 'capped: profile at a larger depth'
            notes.append(f"{f.replace('_cns_pipe', '')}: reader {short_b(r)} starved {100 * share:.0f}% of its active cycles")
        md.append(f"| {f.replace('_cns_pipe', '')} | {short_b(w)} -> {short_b(r)} | {width} | {depth} | {peak} | "
                  f"{rtl_peak} | {nfull} | {rec} |")
    if notes:
        md += ['', 'Full FIFOs (peak is capped by the configured depth): ' + '; '.join(notes) + '. A reader that is '
               'rarely starved is the bottleneck (the FIFO fills at any depth, find the smallest depth that keeps '
               'the interval by sweeping smaller); a starved reader means the depth limits it (profile at a larger depth).']
    # Self-check against the pipe's own registers. The run stops at the last output, so FIFOs may
    # legitimately hold lookahead beats at the end; what must agree is the peak and the final
    # occupancy with the RTL's FIFO/peak and FIFO/count.
    bad = []
    for f, s_ in pipes.items():
        cnt, pk = ch.get((s_ + '/FIFO', 'count')), ch.get((s_ + '/FIFO', 'peak'))
        if cnt is None or pk is None:
            continue
        end = cnt[-1][1]       # the register after the last edge's update, like occ[-1]
        if end != occ[f][-1] or max(v for _, v in pk) != max(occ[f]):
            bad.append(f)
    md += ['', ('Check: computed peak and final occupancy match the RTL FIFO/peak and FIFO/count on every pipe.'
                if not bad else f"**Check FAILED on {', '.join(bad)}: computed occupancy differs from the RTL "
                "count/peak registers.**")]
    (out / 'report.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(14, 0.32 * len(rows) + 1.2), dpi=130)
    colors = {'run': '#2ca02c', 'blk': '#d62728', 'stv': '#ff7f0e'}
    for y, r in enumerate(rows):
        st = states[r['p']]
        i = 0
        while i < ncyc:
            j = i
            while j < ncyc and st[j] == st[i]:
                j += 1
            if st[i]:
                ax.broken_barh([(i, j - i)], (y - 0.4, 0.8), color=colors[st[i]], linewidth=0)
            i = j
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([short_b(r['p']) for r in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel('cycle')
    ax.set_title('Block state: green running, red blocked (output pipe full), orange starved (input pipe empty), '
                 'blank outside first..last transfer', fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'timeline.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(14, 5), dpi=130)
    for f, o in occ.items():
        if max(o, default=0) > 1:
            ax.plot(o, linewidth=0.8, label=f.replace('_cns_pipe', ''))
    ax.set_xlabel('cycle')
    ax.set_ylabel('occupancy (beats)')
    ax.set_title('FIFO occupancy (pipes that ever hold more than one beat)', fontsize=9)
    ax.legend(fontsize=6, ncol=4, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'fifo_occupancy.png')
    plt.close(fig)


def fifo_transfers(prj, out, tool='vitis'):
    """Trace a finished cosim (into `out`) and return ({fifo: (pushes, pops)}, cycles): per FIFO,
    per clock cycle, 1 when a beat entered / left it. Names are the hls4ml stream names
    (layer4_out, layer17_cpy1, ...). Used by scripts/fifo_auto.py for FIFO sizing."""
    prj, out = Path(prj), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    if tool == 'catapult':
        trace_catapult(prj, out)
        ch = read_vcd(out / 'trace.vcd', full_path=True)
        dut = next(s for s, n in ch if s.endswith('dut_inst') and n == 'clk')
        edges = [t for t, v in ch[(dut, 'clk')] if v == 1]
        sig = lambda s, n: sampler(ch.get((s, n), []), edges)
        for s, n in list(ch):
            if s.endswith('_cns_pipe') and n == 'din_vld':
                push = [a & b for a, b in zip(sig(s, 'din_vld'), sig(s, 'din_rdy'))]
                pop = [a & b for a, b in zip(sig(s, 'dout_vld'), sig(s, 'dout_rdy'))]
                res[s.rsplit('/', 1)[-1][:-len('_cns_pipe')]] = (push, pop)
        return res, len(edges)
    if trace(prj, out) != 0:
        sys.exit(f'xsim trace failed; see {out}/sim/verilog/trace_xsim.log')
    ch = read_vcd(out / 'sim' / 'verilog' / 'trace.vcd')
    edges = [t for t, v in ch[('AESL_inst_myproject', 'ap_clk')] if v == 1]
    sig = lambda s, n: sampler(ch.get((s, n), []), edges)
    for f in fifo_map(prj / 'myproject_prj' / 'solution1' / 'syn' / 'verilog' / 'myproject.v'):
        if f.startswith('start_for'):
            continue        # dataflow start tokens, not data
        # a push needs room (if_full_n), a pop needs data (if_empty_n); see analyze()
        w, r = sig(f, 'if_write'), sig(f, 'if_read')
        if (f, 'if_full_n') in ch:
            w = [a & b for a, b in zip(w, sig(f, 'if_full_n'))]
        if (f, 'if_empty_n') in ch:
            r = [a & b for a, b in zip(r, sig(f, 'if_empty_n'))]
        res[re.sub(r'_U$', '', f)] = (w, r)
    return res, len(edges)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['trace', 'analyze'])
    ap.add_argument('--tool', choices=['vitis', 'catapult'], default='vitis',
                    help='backend that produced the cosim (default vitis)')
    ap.add_argument('prj', help='hls4ml project directory (holds myproject_prj/)')
    ap.add_argument('out', help='output directory for the traced sim copy, report and plots')
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    fn = {('vitis', 'trace'): trace, ('vitis', 'analyze'): analyze,
          ('catapult', 'trace'): trace_catapult, ('catapult', 'analyze'): analyze_catapult}[(a.tool, a.cmd)]
    sys.exit(fn(a.prj, a.out))


if __name__ == '__main__':
    main()
