#!/usr/bin/env python3
"""Run a model end-to-end through the ATLAS GEMM-IP flow.

ATLAS = the hls4ml frontend (`hls4ml/`) + the GEMM IP generator backend
(`gemm-ip-gen/`). A plain hls4ml run is:

    config     = hls4ml.utils.config_from_keras_model(model, backend='Catapult', ...)
    hls_model  = hls4ml.converters.convert_from_keras_model(model, hls_config=config, ...)
    hls_model.build(...)

ATLAS takes the SAME inputs — your Keras model and (optionally) your hls_config —
and inserts the backend step: after hls4ml writes gemm_config.json, it shells into
gemm-ip-gen to generate the matching IP package, rebinds the project against it via
GemmIpPackage, and builds. The model is your input; this script does not create one.

Because it drives both submodules, it lives at the ATLAS root, not inside either.

Library use (bring your own model + config):

    from run_atlas_flow import run_atlas_flow
    run_atlas_flow(model, output_dir='proj', hls_config=my_config, io_type='io_stream')

CLI use (load a saved Keras model, or a `module:callable` that returns one):

    .venv/bin/python run_atlas_flow.py --model path/to/model.keras --output-dir proj
    .venv/bin/python run_atlas_flow.py --model mymodels:build_net --no-cosim

With no --hls-config, a default config is generated with Strategy='GEMM' model-wide
(the single ATLAS opt-in). Pass --hls-config config.json to supply your own.

Synthesis/cosim need the licensed tools (Catapult HLS, QuestaSim); use
--no-synth / --no-cosim to stop after csim.
"""

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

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


def run_atlas_flow(model, output_dir, hls_config=None, io_type="io_stream",
                   backend="Catapult", csim=True, synth=True, cosim=True):
    """Run one Keras model through hls4ml + gemm-ip-gen + the backend build.

    model       : a Keras model (your input, exactly as for plain hls4ml).
    output_dir  : where the hls4ml project is written.
    hls_config  : an hls4ml config dict; if None, one is generated with
                  Strategy='GEMM' model-wide.
    Returns the built hls_model.
    """
    prj = Path(output_dir).resolve()
    pkg = prj / "gemm_pkg"

    if hls_config is None:
        hls_config = hls4ml.utils.config_from_keras_model(model, backend=backend, granularity="name")
        hls_config.setdefault("Model", {})["Strategy"] = "GEMM"

    def convert():
        return hls4ml.converters.convert_from_keras_model(
            model, hls_config=hls_config, output_dir=str(prj), backend=backend, io_type=io_type)

    print(f"=== [1/4] hls4ml convert ({backend}, {io_type}) -> {prj} ===")
    hls_model = convert()
    hls_model.write()  # emits gemm_config.json + weights

    print("=== [2/4] gemm-ip-gen: generate the IP package ===")
    r = subprocess.run(
        [_generator_python(), "-m", "gemm_ip", "--backend", backend.lower(),
         "--config", str(prj / "gemm_config.json"), "--output_dir", str(pkg)],
        cwd=str(WORKSPACE / "gemm-ip-gen"),
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + "\n" + r.stderr[-2000:] + "\n")
        raise SystemExit(f"gemm-ip-gen failed (rc={r.returncode})")
    print(f"    package -> {pkg}")

    print("=== [3/4] rebind project with GemmIpPackage ===")
    hls_config.setdefault("Model", {})["GemmIpPackage"] = str(pkg.resolve())
    hls_config["GemmIpPackage"] = str(pkg.resolve())
    hls_model = convert()
    hls_model.write()

    print(f"=== [4/4] {backend} build (csim={csim} synth={synth} cosim={cosim}) ===")
    try:
        hls_model.build(csim=csim, synth=synth, cosim=cosim)
    except FileNotFoundError as e:
        # hls4ml's Catapult build() always parses a synthesis report at the end; it
        # does not exist when synth is skipped, so csim-only completes yet build()
        # still raises on the missing report. Only tolerate that case.
        if synth:
            raise
        print(f"    (csim-only: no synthesis report to parse -- {e})")
    print(f"=== DONE: {prj} ===")
    return hls_model


def _load_model(spec):
    """Load a Keras model from a file/dir path, or a `module:callable` entrypoint."""
    if ":" in spec and not Path(spec).exists():
        mod_name, _, attr = spec.partition(":")
        obj = getattr(importlib.import_module(mod_name), attr)
        return obj() if callable(obj) else obj
    from tensorflow import keras
    return keras.models.load_model(spec, compile=False)


def main():
    p = argparse.ArgumentParser(description="Run a Keras model end-to-end through the ATLAS GEMM-IP flow.")
    p.add_argument("--model", required=True,
                   help="saved Keras model (path) or a 'module:callable' that returns one")
    p.add_argument("--hls-config", help="hls4ml config JSON; if omitted, Strategy='GEMM' is used")
    p.add_argument("--output-dir", default=str(WORKSPACE / "outputs"),
                   help="where to write the hls4ml project (default: outputs/)")
    p.add_argument("--io-type", default="io_stream", choices=["io_stream", "io_parallel"])
    p.add_argument("--backend", default="Catapult")
    p.add_argument("--no-csim", dest="csim", action="store_false", help="skip C simulation")
    p.add_argument("--no-synth", dest="synth", action="store_false", help="skip synthesis")
    p.add_argument("--no-cosim", dest="cosim", action="store_false", help="skip RTL cosim")
    p.set_defaults(csim=True, synth=True, cosim=True)
    args = p.parse_args()

    model = _load_model(args.model)
    hls_config = json.loads(Path(args.hls_config).read_text()) if args.hls_config else None
    run_atlas_flow(model, args.output_dir, hls_config=hls_config, io_type=args.io_type,
                   backend=args.backend, csim=args.csim, synth=args.synth, cosim=args.cosim)


if __name__ == "__main__":
    main()
