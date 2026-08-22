#!/usr/bin/env python3
"""Run a model end-to-end through the ATLAS GEMM-IP flow.

ATLAS = the hls4ml frontend (`hls4ml/`) + the GEMM IP generator backend
(`gemm-ip-gen/`). A plain hls4ml run is:

    config     = hls4ml.utils.config_from_keras_model(model, backend='Catapult', ...)
    hls_model  = hls4ml.converters.convert_from_keras_model(model, hls_config=config, ...)
    hls_model.build(...)

ATLAS takes the SAME inputs — Keras model and (optionally) hls_config —
and inserts one backend step between hls4ml's C++ export and the build:

    1. hls4ml convert + write   -> firmware C++ + gemm_config.json + build_prj.tcl
    2. gemm-ip-gen              -> the matching IP package at <project>/gemm_pkg
    3. backend build            -> Catapult picks the package up from $sfd/gemm_pkg

Library use (bring your own model + config):

    from run_atlas_flow import run_atlas_flow
    run_atlas_flow(model, output_dir='proj', hls_config=my_config, io_type='io_stream')

CLI use — the input is a standard hls4ml config (YAML or JSON).
It references the model (KerasModel / KerasJson[+KerasH5] /
KerasH5) and carries HLSConfig, Backend, IOType, OutputDir:

    .venv/bin/python run_atlas_flow.py --config path/to/hls4ml_config.yml
    .venv/bin/python run_atlas_flow.py --config config.yml --no-cosim
use --no-synth to stop after csim.

The single opt-in is Strategy='GEMM' inside the config's HLSConfig; 
if HLSConfig is absent, run_atlas_flow's model-wide GEMM default applies.

"""

import argparse
import contextlib
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import median

WORKSPACE = Path(__file__).resolve().parent

# Machine-specific config lives in a gitignored atlas.env (copy atlas.env.example).
# Load it here so `export KEY=value` lines become environment variables — no bash
# wrapper needed. A real environment variable already set takes precedence.
def _load_env_file(path):
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line[len("export "):].strip() if line.startswith("export ") else line
        key, sep, val = line.partition("=")
        if sep:
            os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_env_file(Path(__file__).resolve().parent / "atlas.env")

# csim links against Catapult's bundled libstdc++; that runtime must be first on the
# load path or build()/compile() fails with `GLIBCXX_... not found` 
# set ATLAS_LDLIB (in atlas.env) to it. glibc caches LD_LIBRARY_PATH at startup, 
# so prepend it and re-exec before importing hls4ml / the Keras frontend.
_extra = os.environ.get("ATLAS_LDLIB", "")
if _extra and _extra not in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
    os.environ["LD_LIBRARY_PATH"] = _extra + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    os.execv(sys.executable, [sys.executable] + sys.argv)

import hls4ml
import hls4ml.converters
import hls4ml.utils


def _generator_python():
    """Prefer gemm-ip-gen's own venv; fall back to the current interpreter."""
    gen = WORKSPACE / "gemm-ip-gen" / ".venv" / "bin" / "python"
    return str(gen) if gen.exists() else sys.executable


class _Tee:
    """A stdout proxy that writes to several streams at once."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, s):
        for st in self._streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self._streams:
            st.flush()


@contextlib.contextmanager
def _tee_stdout(path):
    """Duplicate everything this script prints on stdout into `path` as well."""
    f = open(path, "w")
    orig = sys.stdout
    sys.stdout = _Tee(orig, f)
    try:
        yield
    finally:
        sys.stdout = orig
        f.close()


def run_atlas_flow(model, output_dir, *args, **kwargs):
    """Run the ATLAS flow and tee this script's output to output_dir/atlas_run.log.

    Thin wrapper over _run_atlas_flow: it records the run log (stage banners, the
    measured cosim latency, and the VTR QoR) next to the generated project. The
    backend tools' own verbose logs stay in the project (e.g. catapult.log).
    """
    prj = Path(output_dir).resolve()
    prj.mkdir(parents=True, exist_ok=True)
    with _tee_stdout(prj / "atlas_run.log"):
        return _run_atlas_flow(model, output_dir, *args, **kwargs)


def _convert_from_keras_files(keras_json, keras_h5, hls_config, output_dir, backend,
                              io_type, input_data_tb, output_data_tb):
    """Convert straight from KerasJson(+KerasH5) via hls4ml's own reader — no live
    Keras model is reconstructed, so any layer hls4ml has a converter handler for
    (including ATLAS-custom ones like QMultiHeadAttention) works without registering
    a Keras custom_object. Mirrors convert_from_keras_model's config assembly, but
    points at the files instead of an in-memory model.
    """
    from hls4ml.converters import create_config, _check_model_config, _check_hls_config
    from hls4ml.converters.keras_v2_to_hls import keras_v2_to_hls

    config = create_config(output_dir=output_dir, project_name="myproject",
                           backend=backend, io_type=io_type)
    if keras_json:
        config["KerasJson"] = keras_json
    if keras_h5:
        config["KerasH5"] = keras_h5
    config["InputData"] = input_data_tb
    config["OutputPredictions"] = output_data_tb
    hls_config = hls_config or {}
    config["HLSConfig"] = {"Model": _check_model_config(hls_config.get("Model"))}
    config["HLSConfig"]["Model"]["BitExact"] = None
    _check_hls_config(config, hls_config)
    return keras_v2_to_hls(config)


def _run_atlas_flow(model, output_dir, hls_config=None, io_type="io_stream",
                   backend="Catapult", input_data_tb=None, output_data_tb=None,
                   csim=True, synth=True, cosim=True, vtr=True,
                   keras_json=None, keras_h5=None):
    """Run one design through hls4ml + gemm-ip-gen + the backend build.

    Provide EITHER a live `model` (library use) OR `keras_json`/`keras_h5` file paths
    (the CLI path — hls4ml reads them directly, no live model reconstructed).
    output_dir     : where the hls4ml project is written.
    hls_config     : an hls4ml config dict; if None, one is generated with
                     Strategy='GEMM' model-wide (requires a live model).
    input_data_tb  : optional path to testbench inputs (.dat/.npy) for csim/cosim.
    output_data_tb : optional path to testbench expected outputs for csim/cosim.
    vtr            : if True (default), push the synthesized RTL through the VTR
                     place-and-route flow and report QoR (needs synth and
                     ATLAS_VTR_ROOT).
    Returns the built hls_model.
    """
    prj = Path(output_dir).resolve()
    pkg = prj / "gemm_pkg"

    if hls_config is None:
        hls_config = hls4ml.utils.config_from_keras_model(model, backend=backend, granularity="name")
        hls_config.setdefault("Model", {})["Strategy"] = "GEMM"

    print(f"=== [1/3] hls4ml convert + write ({backend}, {io_type}) -> {prj} ===")
    # Export the HLS C++ project once. The exported firmware does not depend on the
    # GEMM IP; the package is pulled in only at Catapult build time via the fixed
    # $sfd/gemm_pkg include convention baked into build_prj.tcl.
    if model is not None:
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=hls_config, output_dir=str(prj), backend=backend, io_type=io_type,
            input_data_tb=input_data_tb, output_data_tb=output_data_tb)
    else:
        hls_model = _convert_from_keras_files(
            keras_json, keras_h5, hls_config, str(prj), backend, io_type,
            input_data_tb, output_data_tb)
    hls_model.write()  # emits firmware C++ + weights + gemm_config.json + build_prj.tcl

    # gemm-ip-gen only applies to the GEMM mapping: hls4ml writes gemm_config.json
    # only when the design uses the GEMM IP (Strategy=GEMM). A soft-logic baseline
    # (e.g. Strategy=Latency) has none, so the same runner drives both mappings —
    # generate the IP package when there is a GEMM config, otherwise skip straight
    # to the build.
    gemm_config = prj / "gemm_config.json"
    if gemm_config.exists():
        print("=== [2/3] gemm-ip-gen: generate the IP package -> $sfd/gemm_pkg ===")
        r = subprocess.run(
            [_generator_python(), "-m", "gemm_ip", "--backend", backend.lower(),
             "--config", str(gemm_config), "--output_dir", str(pkg)],
            cwd=str(WORKSPACE / "gemm-ip-gen"),
            env={**os.environ, "PYTHONPATH": "src"},
            capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(r.stdout[-2000:] + "\n" + r.stderr[-2000:] + "\n")
            raise SystemExit(f"gemm-ip-gen failed (rc={r.returncode})")
        print(f"    package -> {pkg}")
    else:
        print("=== [2/3] no gemm_config.json (soft-logic mapping) -> skip gemm-ip-gen ===")

    print(f"=== [3/3] {backend} build (csim={csim} synth={synth} cosim={cosim}) ===")
    try:
        hls_model.build(csim=csim, synth=synth, cosim=cosim)
    except FileNotFoundError as e:
        # hls4ml's Catapult build() always parses a synthesis report at the end; it
        # does not exist when synth is skipped, so csim-only completes yet build()
        # still raises on the missing report. Only tolerate that case.
        if synth:
            raise
        print(f"    (csim-only: no synthesis report to parse -- {e})")

    if cosim:
        _report_cosim_latency(prj)

    if vtr:
        _run_vtr(prj, synth)

    print(f"=== DONE: {prj} ===")
    return hls_model


def _report_cosim_latency(prj):
    """Report measured latency (in cycles) from the real RTL cosim.

    Reports, all measured (not synthesis estimates) and independent of VTR:

      * single-inference latency — one frame in->out, from the testbench's per-frame
        `ATLAS_FRAME_IN/OUT @ <t>` markers.
      * pipeline fill latency + steady-state II — from per-output-beat timing read
        off the waveform (the DUT output handshake), since the frame markers can't see
        the streaming inside a frame.

    Cycles = time / the design's RTL clock period (read from the sim log), not any
    VTR Fmax.
    """
    print("=== [cosim latency] measured from RTL simulation ===")
    hits = sorted(prj.glob("**/rtl_v_msim/sim.log"))
    if not hits:
        print("    skipped: no cosim sim.log found.")
        return None
    text = hits[0].read_text(errors="ignore")

    m = (re.search(r"constant clock period\s+([\d.]+)\s*ns", text)
         or re.search(r"clock period '([\d.]+)\s*ns'", text))
    if not m:
        print("    skipped: could not read clock period from sim.log.")
        return None
    clk_ps = float(m.group(1)) * 1000.0

    # SystemC prints time with a unit that varies (0 -> "s", else ps/ns/...).
    scale_ps = {"fs": 1e-3, "ps": 1.0, "ns": 1e3, "us": 1e6, "ms": 1e9, "s": 1e12}

    ins, outs = {}, {}
    for kind, e, val, unit in re.findall(
            r"ATLAS_FRAME_(IN|OUT) e=(\d+) @ ([\d.]+)\s*([a-z]+)", text):
        (ins if kind == "IN" else outs)[int(e)] = float(val) * scale_ps.get(unit, 1.0)

    # Drop warmup frames whose output timestamp is 0 (sim time before the clock has
    # advanced); keep frames with a real, positive output time and a matching input.
    usable = sorted(e for e, t in outs.items() if t > 0 and e in ins)
    if not usable:
        print("    skipped: no usable per-frame ATLAS_FRAME markers in sim.log.")
        return None

    # single inference: one frame in -> out (median over the stable frames).
    single_cyc = median(outs[e] - ins[e] for e in usable) / clk_ps

    print(f"    clock period            : {clk_ps/1000:.3g} ns")
    print(f"    single-inference latency: {single_cyc:.1f} cycles  "
          f"({single_cyc*clk_ps/1000:.1f} ns)")

    # Per-output-beat timing from the waveform: the frame markers can't see the
    # streaming inside a frame, so read the DUT output handshake (out_rsc_vld &
    # out_rsc_rdy) from vsim.wlf to measure the real pipeline fill and initiation
    # interval (II) at the beat level.
    beats = _analyze_output_beats(hits[0].parent, clk_ps)
    fill_cyc = ii_cyc = None
    if beats:
        fill_cyc, ii_cyc, nbeats = beats
        if fill_cyc is not None:
            print(f"    pipeline fill latency   : {fill_cyc:.1f} cycles  "
                  "(to first output beat of a frame)")
        print(f"    steady-state throughput : {ii_cyc:.2f} cycles/output-beat  "
              f"(II, {nbeats} beats)")

    return {"single_inference_cycles": single_cyc,
            "pipeline_fill_cycles": fill_cyc,
            "beat_ii_cycles": ii_cyc,
            "clock_ns": clk_ps / 1000.0}


def _find_wlf2vcd():
    """Locate Questa's wlf2vcd (ATLAS_WLF2VCD, PATH, or a common install path)."""
    import shutil
    cand = os.environ.get("ATLAS_WLF2VCD") or shutil.which("wlf2vcd")
    if cand and Path(cand).exists():
        return cand
    for p in sorted(Path("/opt/siemens").glob("questasim*/**/wlf2vcd")):
        return str(p)
    return None


def _analyze_output_beats(msim_dir, clk_ps):
    """From vsim.wlf, return (fill_cycles, ii_cycles, n_beats) for the DUT output.

    A beat is a clock rising edge with out_rsc_vld & out_rsc_rdy high. Gaps between
    beats cluster into two: the small intra-frame gap is the II; the large inter-frame
    gap is the pipeline fill each serialized frame pays.
    """
    wlf = msim_dir / "vsim.wlf"
    wlf2vcd = _find_wlf2vcd()
    if not wlf.exists() or not wlf2vcd:
        return None
    vcd = msim_dir / "cosim_beats.vcd"
    r = subprocess.run([wlf2vcd, str(wlf), "-o", str(vcd)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not vcd.exists():
        return None

    sym = {"clk": None, "vld": None, "rdy": None}
    with open(vcd) as f:
        for line in f:
            s = line.strip()
            if s.startswith("$var"):
                parts = s.split()
                symbol, name = parts[3], parts[4]
                if name == "clk":
                    sym["clk"] = symbol
                elif re.search(r"out_rsc_vld$", name):
                    sym["vld"] = symbol
                elif re.search(r"out_rsc_rdy$", name):
                    sym["rdy"] = symbol
            elif s.startswith("$enddefinitions"):
                break
    if not all(sym.values()):
        return None

    t = 0
    val = {sym["clk"]: 0, sym["vld"]: 0, sym["rdy"]: 0}
    prev_clk = 0
    beats = []
    with open(vcd) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s[0] == "#" and s[1:].isdigit():
                t = int(s[1:])
            elif s[0] in "01" and s[1:] in val:
                v, symbol = int(s[0]), s[1:]
                val[symbol] = v
                if symbol == sym["clk"]:
                    if v == 1 and prev_clk == 0 and val[sym["vld"]] and val[sym["rdy"]]:
                        beats.append(t)  # wlf2vcd VCD timescale is 1 ps
                    prev_clk = v

    gaps = [b - a for a, b in zip(beats, beats[1:])]
    if not gaps:
        return None
    thr = 2 * min(gaps)
    intra = [g for g in gaps if g <= thr]
    inter = [g for g in gaps if g > thr]
    ii_cyc = (median(intra) / clk_ps) if intra else None
    fill_cyc = (median(inter) / clk_ps) if inter else None
    return fill_cyc, ii_cyc, len(beats)


def _find_concat_rtl(prj):
    """Locate the Catapult-exported RTL (concat_rtl.v) under the project."""
    hits = sorted(prj.glob("**/myproject.v1/concat_rtl.v")) or sorted(prj.glob("**/concat_rtl.v"))
    return hits[0] if hits else None


def _run_vtr(prj, synth):
    """Push the synthesized RTL through the VTR place-and-route flow and report QoR.

    VTR runs by default, so missing prerequisites (no synthesis, no ATLAS_VTR_ROOT,
    no RTL) skip with a note rather than failing an otherwise-successful build; pass
    --no-vtr to opt out explicitly.
    """
    print("=== [VTR] place-and-route (VTR) ===")
    if not synth:
        print("    skipped: no synthesis run (no RTL to place-and-route).")
        return None
    vtr_root = os.environ.get("ATLAS_VTR_ROOT")
    if not vtr_root:
        print("    skipped: ATLAS_VTR_ROOT not set (add it to atlas.env to enable VTR).")
        return None
    rtl = _find_concat_rtl(prj)
    if rtl is None:
        print(f"    skipped: no concat_rtl.v under {prj} (synthesis produced no RTL).")
        return None

    sys.path.insert(0, str(WORKSPACE / "vtr"))
    import run_vtr

    res = run_vtr.run_flow(rtl, prj / "vtr", vtr_root)
    print(run_vtr.format_results(prj.name, res))
    return res


def _resolve_keras_files(config, base_dir):
    """Resolve the KerasJson / KerasH5 model files referenced by a standard hls4ml
    config (paths relative to the config file). No model is reconstructed — hls4ml
    reads these directly — so custom layers need no Keras custom_object registration.
    """
    def _abs(key):
        v = config.get(key)
        return str((base_dir / v).resolve()) if v else None

    keras_json = _abs("KerasJson")
    keras_h5 = _abs("KerasH5")
    if not keras_json and not keras_h5:
        raise ValueError("config has no KerasJson / KerasH5 model reference")
    return keras_json, keras_h5


def main():
    p = argparse.ArgumentParser(
        description="Run a model end-to-end through the ATLAS GEMM-IP flow from a "
                    "standard hls4ml config (the same config hls4ml itself consumes).")
    p.add_argument("--config", required=True,
                   help="standard hls4ml config (YAML/JSON): references the model "
                        "(KerasModel/KerasJson[+KerasH5]/KerasH5) and carries "
                        "HLSConfig, Backend, IOType, OutputDir")
    p.add_argument("--no-csim", dest="csim", action="store_false", help="skip C simulation")
    p.add_argument("--no-synth", dest="synth", action="store_false", help="skip synthesis")
    p.add_argument("--skip-cosim", "--no-cosim", dest="cosim", action="store_false",
                   help="skip RTL cosim (runs by default)")
    p.add_argument("--skip-vtr", "--no-vtr", dest="vtr", action="store_false",
                   help="skip VTR place-and-route (runs by default after synthesis; "
                        "needs ATLAS_VTR_ROOT in atlas.env)")
    p.set_defaults(csim=True, synth=True, cosim=True, vtr=True)
    args = p.parse_args()

    import hls4ml

    config_path = Path(args.config).resolve()
    # hls4ml's own parser (JSON is valid YAML, so it handles both .yml and .json).
    config = hls4ml.converters.parse_yaml_config(str(config_path))
    base_dir = config_path.parent

    keras_json, keras_h5 = _resolve_keras_files(config, base_dir)
    hls_config = config.get("HLSConfig")
    io_type = config.get("IOType", "io_stream")
    backend = config.get("Backend", "Catapult")

    # OutputDir: a bare name/relative path lands under the repo's gitignored outputs/;
    # an absolute path is honored as-is; absent -> outputs/ itself.
    out = config.get("OutputDir")
    if not out:
        output_dir = str(WORKSPACE / "outputs")
    elif Path(out).is_absolute():
        output_dir = out
    else:
        output_dir = str(WORKSPACE / "outputs" / out)

    # Testbench vectors, resolved relative to the config, for csim/cosim.
    def _rel(key):
        v = config.get(key)
        return str((base_dir / v).resolve()) if v else None

    run_atlas_flow(None, output_dir, hls_config=hls_config, io_type=io_type,
                   backend=backend, input_data_tb=_rel("InputData"),
                   output_data_tb=_rel("OutputPredictions"),
                   csim=args.csim, synth=args.synth, cosim=args.cosim, vtr=args.vtr,
                   keras_json=keras_json, keras_h5=keras_h5)


if __name__ == "__main__":
    main()
