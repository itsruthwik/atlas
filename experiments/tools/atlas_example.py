"""Generic runner for the HGQ2 example designs under experiments/benchmarks/<model>/; run a design script with --help.

A design module (<model>_vitis.py / <model>_catapult.py) provides NAME, build_model(), make_test_inputs(),
its backend's configs (VITIS_CONFIG, VITIS_MVAU_CONFIG, CATAPULT_CONFIG, CATAPULT_TS_CONFIG and optional
CATAPULT_CMVU_*, CATAPULT_SOP4_CONFIG), and optionally PART (Vitis), BIT_EXACT, IO_TYPE, GEMM_IO_TYPE,
CLOCK_NS (number or {flow: ns}) and CATAPULT_DIRECTIVES ({glob under $design: value}, set before every `go architect`).

Csim/cosim outputs are compared exactly against the stored golden (tools/golden.py); this runner never runs Keras.
The EDA toolchain and csim runtime library path come from the shell environment.
"""
import argparse
import json
import copy
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# run artifacts: experiments/runs/<NAME>/<prj>
OUTPUTS_ROOT = Path(__file__).resolve().parents[1] / 'runs'
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from run_atlas_flow import run_atlas_flow, update_results  # noqa: E402

# Full flows. `gemm` selects the GEMM-strategy config and the gemm-ip-gen `target`; `part` says
# whether the design's PART is passed (Catapult's writer looks a Xilinx part up in its own
# technology libraries, which do not know the Versal parts, so the Catapult flows keep
# Catapult's default part; their QoR comes from VTR, not from the part string). `impl` runs
# Vivado synth+place+route.
FLOWS = {
    # Catapult flows end after cosim here; experiments/run_rf1.py then runs VTR.
    'catapult':      dict(backend='Catapult', gemm=False, target=None,           part=False, impl=False, outdir='prj_catapult',      config='CATAPULT_CONFIG'),
    'catapult-gemm': dict(backend='Catapult', gemm=True,  target='tensor_slice', part=False, impl=False, outdir='prj_catapult_gemm', config='CATAPULT_TS_CONFIG'),
    # cmvu places and routes on its own VTR arch (vtr/run_vtr.py ARCH_BY_TARGET).
    'catapult-cmvu': dict(backend='Catapult', gemm=True,  target='cmvu',         part=False, impl=False, outdir='prj_catapult_cmvu', config='CATAPULT_CMVU_CONFIG'),
    # The larger cmvu blocks (8 x 8, 16 x 8), each on its own VTR arch.
    'catapult-cmvu-v2': dict(backend='Catapult', gemm=True, target='cmvu_v2', part=False, impl=False, outdir='prj_catapult_cmvu_v2', config='CATAPULT_CMVU_V2_CONFIG'),
    'catapult-cmvu-v3': dict(backend='Catapult', gemm=True, target='cmvu_v3', part=False, impl=False, outdir='prj_catapult_cmvu_v3', config='CATAPULT_CMVU_V3_CONFIG'),
    # sop4: int_sop_accum_4 (4-product dot-product) blocks, on its own VTR arch.
    'catapult-sop4': dict(backend='Catapult', gemm=True, target='sop4', part=False, impl=False, outdir='prj_catapult_sop4', config='CATAPULT_SOP4_CONFIG'),
    # nldpe: 512x128 NL-DPE hard blocks, fully parallel spatial tiling, io_stream only.
    'catapult-nldpe': dict(backend='Catapult', gemm=True, target='nldpe', part=False, impl=False, outdir='prj_catapult_nldpe', config='CATAPULT_NLDPE_CONFIG'),
    # mixed nldpe (static projections) + sop4 (dynamic QK/aV) on nldpe_512x128 arch.
    'catapult-nldpe-sop4': dict(backend='Catapult', gemm=True, target='nldpe', part=False, impl=False, outdir='prj_catapult_nldpe_sop4', config='CATAPULT_NLDPE_SOP4_CONFIG'),
    'vitis':         dict(backend='Vitis',    gemm=False, target=None,           part=True,  impl=True,  outdir='prj_vitis',         config='VITIS_CONFIG'),
    'vitis-gemm':    dict(backend='Vitis',    gemm=True,  target='mvau',         part=True,  impl=True,  outdir='prj_vitis_gemm',    config='VITIS_MVAU_CONFIG'),
}


def bit_exact(design):
    return bool(getattr(design, 'BIT_EXACT', False))


def io_type(design, gemm=False):
    base = getattr(design, 'IO_TYPE', 'io_stream')
    return getattr(design, 'GEMM_IO_TYPE', base) if gemm else base


def default_outdir(design, prj):
    return str(OUTPUTS_ROOT / design.NAME / prj)


def catapult_directives(design):
    return dict(getattr(design, 'CATAPULT_DIRECTIVES', None) or {})


DIRECTIVES_BEGIN = '  # >>> CATAPULT_DIRECTIVES (tools/atlas_example.py)'
DIRECTIVES_END = '  # <<< CATAPULT_DIRECTIVES'


def patch_build_tcl(outdir, directives):
    """Set each {glob under $design: value} directive before every `go architect` of the
    generated build_prj.tcl (hls4ml has no HLSConfig key for per-process Catapult directives).
    Idempotent: a block written by an earlier call is replaced."""
    tcl = Path(outdir) / 'build_prj.tcl'
    lines, out, skipping = tcl.read_text().splitlines(keepends=True), [], False
    for line in lines:
        if line.startswith(DIRECTIVES_BEGIN):
            skipping = True
        elif skipping:
            skipping = not line.startswith(DIRECTIVES_END)
        else:
            out.append(line)
    block = [DIRECTIVES_BEGIN + '\n']
    for glob, value in directives.items():
        block += [f'  foreach p [directive get -match glob -checkpath 0 -ret p "$design/{glob}"] {{\n',
                  f'    logfile message "directive set $p {value} (CATAPULT_DIRECTIVES)\\n" info\n',
                  f'    directive set $p {value}\n',
                  '  }\n']
    block.append(DIRECTIVES_END + '\n')
    patched, n = [], 0
    for line in out:
        if line.strip() == 'go architect':
            patched += block
            n += 1
        patched.append(line)
    if not n:
        raise SystemExit(f"[directives] no `go architect` in {tcl}; cannot apply {directives}")
    tcl.write_text(''.join(patched))
    print(f"[directives] {', '.join(f'{g}={v}' for g, v in directives.items())} "
          f"before {n} go architect step(s) in {tcl}")


def load_golden(design, model, x):
    """The design's stored golden output for the test inputs x (experiments/benchmarks/<design>/golden/,
    written by tools/golden.py). The runner never runs the Keras model: a missing or stale golden
    (model or inputs changed since it was written) stops the run with the command to refresh it."""
    from experiments.tools.golden import golden_dir, golden_state
    state = golden_state(design, model, x)
    if state != 'current':
        shape = (f" {design.golden_subdir()} (it must be in the design's GOLDEN_SHAPES)"
                 if hasattr(design, 'golden_subdir') else '')
        raise SystemExit(f"[golden] {design.NAME}{shape}: stored golden is {state}; run "
                         f".venv/bin/python experiments/tools/golden.py --designs {design.NAME}")
    return np.load(golden_dir(design) / 'outputs.npy')


def load_golden_codes(design):
    """(integer codes, frac_bits) of the design's stored golden output."""
    import json
    from experiments.tools.golden import golden_dir
    gdir = golden_dir(design)
    return np.load(gdir / 'outputs_code.npy'), json.loads((gdir / 'meta.json').read_text())['frac_bits']


def output_frac_bits(outdir):
    """Fractional bits of the output type the testbench writes to tb_data/*.raw: the type named in
    the print_result_raw<TYPE, N> call of myproject_test.cpp, looked up in firmware/defines.h."""
    import re
    tb = (Path(outdir) / 'myproject_test.cpp').read_text()
    tname = re.search(r'print_result_raw<\s*(\w+)\s*,', tb).group(1)
    defs = (Path(outdir) / 'firmware' / 'defines.h').read_text()
    td = re.search(rf'typedef\s+(.+?)\s+{tname}\s*;', defs).group(1)
    m = re.search(r'(?:ap_u?fixed|ac_fixed)<\s*(\d+)\s*,\s*(-?\d+)', td)
    if m:
        return int(m.group(1)) - int(m.group(2))
    if re.search(r'(?:ap_u?int|ac_int)<', td):
        return 0
    raise ValueError(f'cannot read the output type of {tname}: {td}')


def write_tb_data(design, model, outdir):
    """Write testbench input / expected-output .dat files (one flattened sample per line)
    from the design's test inputs and its golden output; returns their paths and y."""
    tb = Path(outdir) / 'tb'
    tb.mkdir(parents=True, exist_ok=True)
    x = design.make_test_inputs()
    y = load_golden(design, model, x)
    xin, yout = tb / f'{design.NAME}_input.dat', tb / f'{design.NAME}_output.dat'
    # A multi-input model's inputs go on one line per frame, in model input order: the hls4ml
    # testbench reads each input in turn from the same line.
    xs = x if isinstance(x, (list, tuple)) else [x]
    np.savetxt(xin, np.hstack([xi.reshape(len(xi), -1) for xi in xs]), fmt='%.8g')
    np.savetxt(yout, y.reshape(len(y), -1), fmt='%.8g')
    return str(xin), str(yout), y


def compare_log(design, outdir, log_name, label):
    """Compare the testbench output for tb_data/<log_name> (csim_results.log / rtl_cosim_results.log)
    with the golden, exactly, through the raw integer codes the testbench writes beside it
    (tb_data/*.raw)."""
    raw = (Path(outdir) / 'tb_data' / log_name).with_suffix('.raw')
    if not raw.exists():
        raise SystemExit(f"{label}: {raw} is missing; the testbench writes raw integer output codes "
                         f"since the hls4ml-gemm raw-code change, so rebuild this project")
    return compare_raw(design, outdir, raw, label)


def compare_raw(design, outdir, raw, label):
    """Exact comparison of the testbench's raw integer output codes (tb_data/*.raw) with the
    golden's integer codes, both at the hardware output type's fractional bits. No decimal
    conversion on either side; every design is checked for exact equality."""
    g_codes, g_frac = load_golden_codes(design)
    hw_frac = output_frac_bits(outdir)
    if hw_frac < g_frac:
        raise SystemExit(f"{label}: output type has {hw_frac} fractional bits, fewer than the golden's {g_frac}")
    g = g_codes.reshape(-1).astype(np.int64) << (hw_frac - g_frac)
    hw = np.loadtxt(raw, dtype=np.int64).reshape(-1)
    if hw.size != g.size:
        raise SystemExit(f"{label}: {raw} holds {hw.size} values, golden {g.size}")
    d = np.abs(hw - g)
    mism = int(np.count_nonzero(d))
    ok = mism == 0
    verdict = 'MATCH' if ok else 'MISMATCH'
    print(f"{label} vs golden ({raw}, integer codes at 2^-{hw_frac}): {mism} of {g.size} differ, "
          f"max {int(d.max())} LSB -> {verdict}")
    return ok


def require_config(design, attr):
    """A design module now carries only one backend's configs (see the module docstring).
    Exit with a clear pointer to the sibling script when the requested attribute (a flow's
    'config' entry, or one of the flag-driven configs below) isn't on this design."""
    if hasattr(design, attr):
        return
    mod_name = Path(getattr(design, '__file__', 'design.py')).stem
    if mod_name.endswith('_vitis'):
        base = mod_name[:-len('_vitis')]
    elif mod_name.endswith('_catapult'):
        base = mod_name[:-len('_catapult')]
    else:
        base = mod_name
    sibling = base + ('_catapult' if attr.startswith('CATAPULT_') else '_vitis')
    raise SystemExit(f"{mod_name}.py has no {attr}; run {sibling}.py")


def design_clock(design, flow):
    """The design's CLOCK_NS for a FLOWS key (a number for all flows or a {flow: ns} map), or
    None to leave the hls4ml default. Used by the flag-driven paths that don't go through run_flow."""
    cfg = getattr(design, 'CLOCK_NS', None)
    return cfg.get(flow) if isinstance(cfg, dict) else cfg


def flow_atlas_config(design, spec, overrides=None):
    """ATLASConfig for a --flow run: a plain lookup of the design's literal per-flow
    config (None for the two baseline flows, which carry no 'ATLASConfig'), with any
    dotted-path overrides (see set_path) applied on top."""
    cfg = getattr(design, spec['config'])
    atlas = copy.deepcopy(cfg.get('ATLASConfig'))
    if overrides:
        atlas = atlas or {}
        for path, value in overrides.items():
            set_path(atlas, path, value)
    return atlas


def set_path(d, path, value):
    """Set d[a][b][c] = value for path 'a.b.c', creating intermediate dicts. Used by
    the --fold / --hls CLI overrides and by the DSE driver to vary one knob of a
    design's literal config without editing the script."""
    keys = path.split('.')
    for k in keys[:-1]:
        d = d.setdefault(k, {})
        if not isinstance(d, dict):
            raise SystemExit(f"override path {path!r}: {k!r} is not a dict")
    d[keys[-1]] = value


def parse_override(kv):
    """'a.b.c=VALUE' -> ('a.b.c', VALUE) with VALUE coerced int -> float -> str."""
    if '=' not in kv:
        raise SystemExit(f"override {kv!r}: expected PATH=VALUE")
    path, v = kv.split('=', 1)
    try:
        v = int(v)
    except ValueError:
        try:
            v = float(v)
        except ValueError:
            pass
    return path, v


def run_flow(design, flow, outdir=None, clock_ns=None, rf=None, bit_exact_override=None,
             graph_only=False, codegen_only=False, csim_only=False, synth_only=False,
             no_impl=False, no_cosim=False, atlas_overrides=None, hls_overrides=None, fifo_opt=False,
             strategy=None, fifo_depths=None, fifo_auto=False):
    """Run one of FLOWS end to end (hls4ml [+ gemm-ip-gen] + tool csim/csynth/cosim +
    VTR or Vivado impl), then check csim and cosim against the golden. Raises on mismatch.

    graph_only=True stops right after hls4ml convert: it dumps the pre-codegen
    ModelGraph to <outdir>/graph_dump.json and returns without write()/gemm-ip-gen/
    build, so no EDA tool (and no compile) is needed. Used to inspect the lowered
    per-layer config (e.g. that non-GEMM layers inherit Resource in the GEMM flows)."""
    spec = FLOWS[flow]
    require_config(design, spec['config'])
    design_clock_ns = design_clock(design, flow)
    if clock_ns is None:
        clock_ns = design_clock_ns
    be = bit_exact(design) if bit_exact_override is None else bool(bit_exact_override)
    # Clock suffix only for an explicit override of the design's own CLOCK_NS.
    suffix = ((f'_{clock_ns:g}ns' if clock_ns and clock_ns != design_clock_ns else '') + (f'_rf{rf}' if rf else '')
              + ('' if be == bit_exact(design) else ('_bitexact' if be else '_nobitexact')))
    outdir = outdir or default_outdir(design, spec['outdir'] + suffix)
    if fifo_auto and fifo_depths is None:
        if graph_only or codegen_only or csim_only or synth_only or no_cosim or fifo_opt:
            raise SystemExit('--fifo-auto sizes FIFOs from a cosim; it cannot run with a stage that stops '
                             'before cosim, with --no-cosim or with --fifo-opt')
    hls_config = copy.deepcopy(getattr(design, spec['config'])['HLSConfig'])
    if rf:
        hls_config['Model']['ReuseFactor'] = rf   # one value for every flow of this run
        # Per-layer RFs follow too, except softmax and im2col, which stay at RF 1 (folding im2col throttles its GEMM).
        pinned = ('softmax', 'im2col')
        for name, lc in hls_config.get('LayerName', {}).items():
            if isinstance(lc, dict) and 'ReuseFactor' in lc and not any(k in name.lower() for k in pinned):
                lc['ReuseFactor'] = rf
    if strategy:
        # Model strategy and every per-layer one, except GEMM layers (their strategy picks the IP)
        # and softmax (kept on the stable Latency kernel in every flow).
        hls_config['Model']['Strategy'] = strategy
        for name, lc in hls_config.get('LayerName', {}).items():
            if isinstance(lc, dict) and 'Strategy' in lc and lc['Strategy'] != 'GEMM' and 'softmax' not in name.lower():
                lc['Strategy'] = strategy
    if fifo_depths is not None:
        # A measured depth map {layer: {input index: depth}} replaces every InputFifoDepth the
        # script pins (depths measured at one RF/fold do not carry over to another); {} strips them.
        for lc in hls_config.get('LayerName', {}).values():
            if isinstance(lc, dict):
                lc.pop('InputFifoDepth', None)
        for layer, d in fifo_depths.items():
            hls_config.setdefault('LayerName', {}).setdefault(layer, {})['InputFifoDepth'] = {
                int(i): int(v) for i, v in d.items()}
    for path, value in (hls_overrides or {}).items():
        set_path(hls_config, path, value)
    if fifo_opt:
        # hls4ml's FIFO depth optimization: convert runs a profiling cosim with every
        # inter-layer FIFO deep, then sizes each to its measured peak occupancy (explicit
        # InputFifoDepth entries are kept). Vitis io_stream only.
        if spec['backend'] != 'Vitis':
            raise SystemExit(f"--fifo-opt is the Vitis FIFO depth optimization; {flow} is not a Vitis flow")
        hls_config['Flows'] = ['vitis:fifo_depth_optimization']
    atlas_cfg = flow_atlas_config(design, spec, atlas_overrides)
    if atlas_overrides and not spec['gemm']:
        raise SystemExit(f"--fold overrides apply to the GEMM flows only, not {flow}")
    directives = catapult_directives(design) if spec['backend'] == 'Catapult' else {}
    pre_build = (lambda prj: patch_build_tcl(prj, directives)) if directives else None
    # Keras auto-names layers per process; configs address layers by name, so reset before each build.
    import keras
    keras.backend.clear_session()
    model = design.build_model()
    if graph_only:
        run_atlas_flow(
            model, outdir,
            hls_config=hls_config,
            io_type=io_type(design, spec['gemm']), backend=spec['backend'],
            part=getattr(design, 'PART', None) if spec['part'] else None, bit_exact=be,
            atlas_config=atlas_cfg,
            dump_graph=True, stop_after_convert=True, clock_period=clock_ns,
        )
        print(f"[graph-only] {flow}: graph dumped to {Path(outdir) / 'graph_dump.json'}")
        return
    if codegen_only:
        run_atlas_flow(
            model, outdir,
            hls_config=hls_config,
            io_type=io_type(design, spec['gemm']), backend=spec['backend'],
            part=getattr(design, 'PART', None) if spec['part'] else None, bit_exact=be,
            atlas_config=atlas_cfg,
            stop_after_write=True, clock_period=clock_ns,
        )
        if directives:
            patch_build_tcl(outdir, directives)
        print(f"[codegen-only] {flow}: hls4ml firmware generated in {outdir} "
              f"(no gemm-ip-gen / build)")
        return
    xin, yout, _ = write_tb_data(design, model, outdir)
    if csim_only:
        run_atlas_flow(
            model, outdir,
            hls_config=hls_config,
            io_type=io_type(design, spec['gemm']), backend=spec['backend'],
            part=getattr(design, 'PART', None) if spec['part'] else None, bit_exact=be,
            atlas_config=atlas_cfg,
            input_data_tb=xin, output_data_tb=yout,
            csim=True, synth=False, cosim=False, vtr=False, impl=False,
            clock_period=clock_ns, pre_build=pre_build,
        )
        ok_csim = compare_log(design, outdir, 'csim_results.log', 'csim')
        update_results(outdir, keras={'csim': ok_csim},
                       **({'catapult_directives': directives} if directives else {}))
        if not ok_csim:
            raise SystemExit(f"[verify] FAILED: {flow}: csim does not match the golden")
        print(f"[verify] {flow}: csim == golden (csim-only, no synth/cosim)")
        return
    if synth_only:
        run_atlas_flow(
            model, outdir,
            hls_config=hls_config,
            io_type=io_type(design, spec['gemm']), backend=spec['backend'],
            part=getattr(design, 'PART', None) if spec['part'] else None, bit_exact=be,
            atlas_config=atlas_cfg,
            input_data_tb=xin, output_data_tb=yout,
            csim=True, synth=True, cosim=False, vtr=False, impl=False,
            clock_period=clock_ns, pre_build=pre_build,
        )
        ok_csim = compare_log(design, outdir, 'csim_results.log', 'csim')
        update_results(outdir, keras={'csim': ok_csim},
                       **({'catapult_directives': directives} if directives else {}))
        if not ok_csim:
            raise SystemExit(f"[verify] FAILED: {flow}: csim does not match the golden")
        print(f"[verify] {flow}: csim == golden (csim + csynth, no cosim); see HLS csynth reports")
        return
    run_atlas_flow(
        model, outdir,
        hls_config=hls_config,
        io_type=io_type(design, spec['gemm']), backend=spec['backend'],
        part=getattr(design, 'PART', None) if spec['part'] else None, bit_exact=be,
        atlas_config=atlas_cfg,
        input_data_tb=xin, output_data_tb=yout,
        csim=True, synth=True, cosim=not no_cosim,
        vtr=False, impl=False if no_impl else spec['impl'],
        clock_period=clock_ns, fifo_auto=bool(fifo_auto and fifo_depths is None),
        pre_build=pre_build,
    )
    if directives:
        update_results(outdir, catapult_directives=directives)
    ok_csim = compare_log(design, outdir, 'csim_results.log', 'csim')
    if no_cosim:
        update_results(outdir, keras={'csim': ok_csim})
        if not ok_csim:
            raise SystemExit(f"[verify] FAILED: {flow}: csim does not match the golden")
        print(f"[verify] {flow}: csim == golden (no cosim)")
        return
    ok_cosim = compare_log(design, outdir, 'rtl_cosim_results.log', 'cosim')
    update_results(outdir, keras={'csim': ok_csim, 'cosim': ok_cosim})
    if not (ok_csim and ok_cosim):
        raise SystemExit(f"[verify] FAILED: {flow}: csim/cosim do not match the golden")
    print(f"[verify] {flow}: csim == cosim == golden")


def convert(design, model, outdir):
    from hls4ml.converters import convert_from_keras_model
    return convert_from_keras_model(
        model, hls_config=design.VITIS_CONFIG['HLSConfig'], output_dir=outdir, io_type=io_type(design),
        backend='Vitis', part=getattr(design, 'PART', None), bit_exact=bit_exact(design),
        clock_period=design_clock(design, 'vitis'),
    )


def main(design, argv=None):
    ap = argparse.ArgumentParser(description=f"HGQ2 example {design.NAME}")
    ap.add_argument('--csim', action='store_true', help='hls4ml compile + predict vs the golden (Vitis backend, in-process)')
    ap.add_argument('--catapult-csim', action='store_true',
                    help='Catapult backend csim only (no synth/cosim) + predict vs the golden')
    ap.add_argument('--vitis', action='store_true', help='baseline Vitis csim + csynth')
    ap.add_argument('--gemm', action='store_true',
                    help='VITIS_MVAU_CONFIG on Vitis: csim + csynth + cosim')
    ap.add_argument('--flow', choices=list(FLOWS), default=None,
                    help='one full flow (Vivado impl for Vitis flows), verified csim == cosim == golden')
    ap.add_argument('--clock', type=float, default=None, metavar='NS',
                    help='HLS clock period for --flow (default: design CLOCK_NS[flow], else hls4ml 5 ns)')
    ap.add_argument('--rf', type=int, default=None, metavar='N',
                    help='ReuseFactor override for --flow, applied to baseline and GEMM configs alike '
                         "(default: the flow config's own ReuseFactor); project dir gets a _rfN suffix")
    ap.add_argument('--bit-exact', dest='bit_exact', action='store_true', default=None,
                    help='override the design BIT_EXACT for this --flow run (on)')
    ap.add_argument('--no-bit-exact', dest='bit_exact', action='store_false',
                    help='override the design BIT_EXACT for this --flow run (off)')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                    help='override a module-level constant of the design before building (int/float/str), e.g. --set SOFTMAX_OUT_B0=7')
    ap.add_argument('--graph-only', dest='graph_only', action='store_true',
                    help='with --flow: stop after hls4ml convert, dump the pre-codegen '
                         'ModelGraph to <outdir>/graph_dump.json (no write/build/csim, no EDA tool)')
    ap.add_argument('--codegen-only', dest='codegen_only', action='store_true',
                    help='with --flow: stop after hls4ml codegen (write firmware C++/weights/configs); '
                         'no gemm-ip-gen, no build, no EDA tool')
    ap.add_argument('--csim-only', dest='csim_only', action='store_true',
                    help='with --flow: run the flow config through csim only (no csynth/cosim/impl), '
                         'then verify csim == golden')
    ap.add_argument('--synth-only', dest='synth_only', action='store_true',
                    help='with --flow: run csim + csynth then stop (no cosim/impl); keeps the HLS '
                         'csynth reports and verifies csim == golden')
    ap.add_argument('--no-impl', dest='no_impl', action='store_true',
                    help='with --flow: run csim + csynth + cosim but skip the VTR / Vivado impl step '
                         '(keeps the HLS csynth reports; verifies csim == cosim == golden)')
    ap.add_argument('--no-cosim', dest='no_cosim', action='store_true',
                    help='with --flow: run csim + csynth + impl but skip RTL cosim (verifies csim == golden)')
    ap.add_argument('--fold', action='append', default=[], metavar='PATH=VALUE',
                    help="with --flow (GEMM flows): override one ATLASConfig entry by dotted path, "
                         "e.g. --fold Model.FoldAxis=k or --fold LayerName.conv.MFold=8; repeatable")
    ap.add_argument('--hls', action='append', default=[], metavar='PATH=VALUE',
                    help="with --flow: override one HLSConfig entry by dotted path, "
                         "e.g. --hls LayerName.mha_q_softmax.ReuseFactor=4; repeatable")
    ap.add_argument('--fifo-opt', dest='fifo_opt', action='store_true',
                    help="with --flow (Vitis flows): size every inter-layer FIFO from a profiling cosim "
                         "(hls4ml vitis:fifo_depth_optimization); writes <outdir>/fifo_depths.json. Used "
                         "once per design to measure the depths its VITIS_CONFIG pins as InputFifoDepth"),
    ap.add_argument('--strategy', default=None, metavar='S',
                    help='with --flow: set Model.Strategy and every per-layer Strategy except GEMM and softmax layers')
    ap.add_argument('--fifo-depths', dest='fifo_depths', default=None, metavar='JSON',
                    help="with --flow: file with {layer: {input index: depth}} replacing every InputFifoDepth "
                         "the flow config pins; a file holding {} strips them all")
    ap.add_argument('--fifo-auto', dest='fifo_auto', action='store_true', default=None,
                    help='with --flow: size every inter-layer FIFO from simulation (deep-FIFO reference cosim, '
                         'per-frame occupancy trend, verified run); see scripts/fifo_auto.py. On by default for '
                         'every --flow run that reaches cosim; --fifo-depths wins')
    ap.add_argument('--no-fifo-auto', dest='fifo_auto', action='store_false',
                    help="with --flow: keep the config's own InputFifoDepth entries (or the backend defaults)")
    ap.add_argument('--outdir', default=None)
    args = ap.parse_args(argv)
    for kv in args.set:
        k, v = kv.split('=', 1)
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        setattr(design, k, v)
        print(f'--set {k} = {v!r}')

    if args.flow:
        run_flow(design, args.flow, args.outdir, args.clock, args.rf, args.bit_exact,
                 graph_only=args.graph_only, codegen_only=args.codegen_only,
                 csim_only=args.csim_only, synth_only=args.synth_only, no_impl=args.no_impl,
                 no_cosim=args.no_cosim,
                 atlas_overrides=dict(parse_override(kv) for kv in args.fold) or None,
                 hls_overrides=dict(parse_override(kv) for kv in args.hls) or None,
                 fifo_opt=args.fifo_opt, strategy=args.strategy,
                 fifo_auto=(args.fifo_auto if args.fifo_auto is not None else not (
                     args.graph_only or args.codegen_only or args.csim_only or args.synth_only
                     or args.no_cosim or args.fifo_opt)),
                 fifo_depths=json.loads(Path(args.fifo_depths).read_text()) if args.fifo_depths else None)
        return

    if args.gemm:
        require_config(design, 'VITIS_MVAU_CONFIG')
    elif args.vitis:
        require_config(design, 'VITIS_CONFIG')
    elif args.catapult_csim:
        require_config(design, 'CATAPULT_CONFIG')
    else:
        require_config(design, 'VITIS_CONFIG')   # default write / --csim both go through convert()

    model = design.build_model()
    outdir = args.outdir or default_outdir(design, 'prj')

    if args.gemm:
        outdir = args.outdir or default_outdir(design, 'prj_gemm')
        xin, yout, _ = write_tb_data(design, model, outdir)
        run_atlas_flow(
            model, outdir, hls_config=design.VITIS_MVAU_CONFIG['HLSConfig'], io_type=io_type(design, True),
            backend='Vitis', part=getattr(design, 'PART', None), bit_exact=bit_exact(design),
            atlas_config=design.VITIS_MVAU_CONFIG['ATLASConfig'],
            input_data_tb=xin, output_data_tb=yout,
            csim=True, synth=True, cosim=True, vtr=False,
            clock_period=design_clock(design, 'vitis-gemm'),
        )
        ok_csim = compare_log(design, outdir, 'csim_results.log', 'csim')
        ok_cosim = compare_log(design, outdir, 'rtl_cosim_results.log', 'cosim')
        if not (ok_csim and ok_cosim):
            raise SystemExit("[verify] FAILED: --gemm: csim/cosim do not match the golden")
        return

    if args.vitis:
        run_atlas_flow(
            model, outdir, hls_config=design.VITIS_CONFIG['HLSConfig'], io_type=io_type(design), backend='Vitis',
            part=getattr(design, 'PART', None), bit_exact=bit_exact(design), csim=True, synth=True, cosim=False, vtr=False,
            clock_period=design_clock(design, 'vitis'),
        )
        return

    if args.catapult_csim:
        outdir = args.outdir or default_outdir(design, 'prj_catapult_csim')
        xin, yout, _ = write_tb_data(design, model, outdir)
        run_atlas_flow(
            model, outdir, hls_config=design.CATAPULT_CONFIG['HLSConfig'], io_type=io_type(design), backend='Catapult',
            part=None, bit_exact=bit_exact(design),
            input_data_tb=xin, output_data_tb=yout,
            csim=True, synth=False, cosim=False, vtr=False,
            clock_period=design_clock(design, 'catapult'),
        )
        if not compare_log(design, outdir, 'csim_results.log', 'csim (catapult)'):
            raise SystemExit("[verify] FAILED: --catapult-csim: csim does not match the golden")
        return

    hls_model = convert(design, model, outdir)
    hls_model.write()

    if args.csim:
        hls_model.compile()
        x = design.make_test_inputs()
        y_hls = np.asarray(hls_model.predict(x))
        y_gold = load_golden(design, model, x)
        err = np.abs(y_hls.reshape(y_gold.shape) - y_gold)
        print(f"max abs error vs golden: {err.max():.6g}  mean: {err.mean():.6g}  -> {'MATCH' if err.max() == 0 else 'MISMATCH'}")
        return

    defines_h = Path(outdir) / 'firmware' / 'defines.h'
    print(f"--- typedefs in {defines_h} ---")
    with open(defines_h) as f:
        for line in f:
            if 'typedef' in line:
                print(line.rstrip())
