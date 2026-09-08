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
It references the model and carries HLSConfig, Backend, IOType, OutputDir.

Two model-ingest paths, selected by a flag:
    -k3 (default) reads a live Keras-3 / HGQ2 model from `KerasModel` (a .keras
         file) via convert_from_keras_model. This is the correct path for HGQ2:
         precisions propagate for bit-exactness, and Keras-3 exports work.
    -k2          reads `KerasJson` + `KerasH5` with hls4ml's Keras-v2 reader
         (legacy non-HGQ models only; it cannot parse a Keras-3 export).

    .venv/bin/python run_atlas_flow.py --config path/to/hls4ml_config.yml       # -k3
    .venv/bin/python run_atlas_flow.py --config config.yml -k2 --no-cosim
use --no-synth to stop after csim.

The single opt-in is Strategy: GEMM inside the config's HLSConfig. GEMM is a
mutually-exclusive Strategy value (a peer of Latency/Resource) — a layer is
either a GEMM layer or a soft-logic one, resolved per layer (LayerName >
LayerType > Model). If HLSConfig is absent, run_atlas_flow applies a
model-wide Strategy: GEMM default.

ATLASConfig — a top-level section (sibling of HLSConfig) consumed only here, never
handed to hls4ml. It carries ATLAS-orchestration knobs:

    ATLASConfig:
      Model:
        Backend: vitis          # model-level; the run backend / tool source of truth
        Target: generic         # model-wide gemm-ip-gen target default
      LayerName:
        attn_qk:
          Target: mvau          # per-layer target override (LayerName > Model)

    # shorthand for the common single-target case:
    ATLASConfig:
      Target: generic

Strategy selects the generic target's kernel: `latency` (default) or `resource`,
resolved per layer (LayerName > Model), case-insensitive; any other value is a hard
error. This is distinct from the hls4ml-side HLSConfig `Strategy: GEMM`, which is what
routes a layer to the IP in the first place — the ATLASConfig `Strategy` only picks
which generic kernel that IP uses. When a GEMM layer resolves to Target generic with
Strategy resource, run_atlas_flow also sets HLSConfig.Model.PipelineStyle: dataflow
(unless the user already set it) — hls4ml's auto pipeline style only emits the
top-level DATAFLOW pragma for an hls4ml-Strategy 'resource' layer, never a 'gemm' one,
so without this the resource kernel gets flattened by a function-level PIPELINE
pragma.

Target selects the gemm-ip-gen target to generate; it is user-supplied and REQUIRED
for a GEMM run (no backend-derived default, no ATLAS_GEMM_TARGET env fallback) and
resolves per layer (LayerName > Model). Backend is model-level: ATLASConfig.Model.
Backend if set, else the legacy top-level Backend key. Every resolved Target must be
welded to the run backend's tool — validated via `gemm_ip --describe` (the target->tool
source of truth lives in gemm-ip-gen, not hardcoded here); an incompatible target is a
hard error. Because Backend is a single model-level choice, all targets share one tool,
so there is no mixed-tool build. When layers span >1 target, the manifest is partitioned
per target into gemm_pkg/<target>/ and the aggregate files are merged up to gemm_pkg.
Baseline/soft-logic designs emit no gemm_config.json and need no Target.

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

# The toolchain environment (Catapult / Vitis / VTR) is provided by the shell, not by this
# script — configure it in your shell profile before running.
import hls4ml
import hls4ml.converters
import hls4ml.utils


def _generator_python():
    """Prefer gemm-ip-gen's own venv; fall back to the current interpreter."""
    gen = WORKSPACE / "gemm-ip-gen" / ".venv" / "bin" / "python"
    return str(gen) if gen.exists() else sys.executable


def _resolve_gemm_target(atlas_config, layer_name=None):
    """Resolve the gemm-ip-gen Target for a layer (or the model default).

    ATLASConfig is owned by this runner (never handed to hls4ml). Target is
    user-supplied and required for a GEMM run — no backend-derived default, no
    ATLAS_GEMM_TARGET env fallback. Granularity mirrors hls4ml: a model-wide default
    (``ATLASConfig.Model.Target``, or the bare ``ATLASConfig.Target`` shorthand) plus
    a per-layer override (``ATLASConfig.LayerName.<name>.Target``), resolved
    LayerName > Model. Returns the target string, or None if none is set.
    """
    if not atlas_config:
        return None
    if layer_name:
        by_name = atlas_config.get("LayerName")
        if isinstance(by_name, dict):
            lc = by_name.get(layer_name)
            if isinstance(lc, dict) and lc.get("Target"):
                return lc["Target"]
    model = atlas_config.get("Model")
    if isinstance(model, dict) and model.get("Target"):
        return model["Target"]
    return atlas_config.get("Target")  # bare-shorthand form (model-wide)


def _resolve_gemm_knobs(atlas_config, layer_name=None):
    """DEBUG: per-layer mvau fold/tiling knobs from ATLASConfig, so run_atlas_flow can
    hand them to gemm-ip-gen WITHOUT threading them through hls4ml's gemm_config.

    Reads ``ATLASConfig.Model.<knob>`` (model-wide) then ``ATLASConfig.LayerName.<name>.
    <knob>`` (per-layer override): PE, SIMD, KTiles, NTiles, ReuseFactor, Strategy.
    Returns a dict of the gemm-ip-gen config keys. TODO: Ruthwik change this (temporary
    debug seam for Pareto sweeps; the real path is proper fold knobs in the tool/config).

    Strategy is not a debug knob like the others (it is a real, documented ATLASConfig
    field — see the module docstring) but is resolved here alongside them since it
    follows the same Model-then-LayerName pull order. It is validated to
    `latency`/`resource` (case-insensitive); anything else raises SystemExit naming
    the layer.
    """
    if not atlas_config:
        return {}
    keymap = {"PE": "pe", "SIMD": "simd", "KTiles": "k_tiles",
              "NTiles": "n_tiles", "ReuseFactor": "reuse_factor",
              "Strategy": "strategy"}
    out = {}

    def pull(d):
        if isinstance(d, dict):
            for src, dst in keymap.items():
                if d.get(src) is not None:
                    out[dst] = d[src]
    pull(atlas_config.get("Model"))                       # model-wide default
    by_name = atlas_config.get("LayerName")
    if layer_name and isinstance(by_name, dict):
        pull(by_name.get(layer_name))                     # per-layer override
    # The gemm_config.json item already carries a `strategy` field, but that is
    # hls4ml's node-manifest echo of HLSConfig `Strategy: GEMM` (a different, opt-in-to-
    # the-IP concept) — always overwrite it with ATLASConfig's resolved value (default
    # `latency`) so the generic target sees a real kernel choice, not "gemm".
    out.setdefault("strategy", "latency")
    if "strategy" in out:
        strategy = str(out["strategy"]).lower()
        if strategy not in ("latency", "resource"):
            raise SystemExit(
                f"ATLASConfig Strategy '{out['strategy']}' for layer "
                f"'{layer_name}' is invalid: must be 'latency' or 'resource'.")
        out["strategy"] = strategy
    return out


def _valid_reuse_factors(n_in, n_out):
    """hls4ml's reuse-factor rules (fpga_backend._validate_reuse_factor), verbatim:
    rf must divide n_in*n_out; below n_in the multiplier count must be a multiple of
    n_out; above n_in, rf must be a multiple of n_in."""
    import math
    valid = []
    for rf in range(1, n_in * n_out + 1):
        multfactor = min(n_in, rf)
        multiplier_limit = int(math.ceil((n_in * n_out) / float(multfactor)))
        ok = ((multiplier_limit % n_out) == 0) or (rf >= n_in)
        ok = ok and (((rf % n_in) == 0) or (rf < n_in))
        ok = ok and (((n_in * n_out) % rf) == 0)
        if ok:
            valid.append(rf)
    return valid


def _closest_reuse_factor(valid_rf, chosen_rf):
    """hls4ml's get_closest_reuse_factor: nearest valid value, smaller on ties."""
    from bisect import bisect_left
    pos = bisect_left(valid_rf, chosen_rf)
    if pos == 0:
        return valid_rf[0]
    if pos == len(valid_rf):
        return valid_rf[-1]
    before, after = valid_rf[pos - 1], valid_rf[pos]
    return before if (after - chosen_rf) >= (chosen_rf - before) else after


def _snap_reuse_factor(name, item):
    """Apply hls4ml's ReuseFactor validation/snapping to a GEMM manifest item.

    hls4ml's init_dense skips set_closest_reuse_factor for Strategy=GEMM layers, so the
    raw config value reaches the kernel; the generic resource core then builds the
    remainder regime with a non-dividing block factor (several x the area of the snapped
    point). Mirror baseline here: snap, print baseline's warning, keep the request as
    reuse_factor_requested. gemm-ip-gen's generic combined header reads the snapped value
    from the manifest (gemm_rf<CONFIG_T>) instead of hls4ml's CONFIG_T::reuse_factor.
    """
    n_in = int(item.get("gemm_k", item.get("n_in", 0)) or 0)
    n_out = int(item.get("gemm_n", item.get("n_out", 0)) or 0)
    chosen = int(item.get("reuse_factor", 1) or 1)
    item["reuse_factor_requested"] = chosen
    if n_in <= 0 or n_out <= 0:
        return
    valid = _valid_reuse_factors(n_in, n_out)
    if chosen in valid:
        return
    closest = _closest_reuse_factor(valid, chosen)
    print(f'WARNING: Invalid ReuseFactor={chosen} in layer "{name}".'
          f'Using ReuseFactor={closest} instead. Valid ReuseFactor(s): '
          f'{",".join(map(str, valid))}.')
    item["reuse_factor"] = closest


def _needs_dataflow_pipeline(hls_config, atlas_config):
    """True if any GEMM layer resolves to Target generic + ATLASConfig Strategy
    resource.

    hls4ml's SetPipelineStyle (auto mode) only emits the top-level `#pragma HLS
    DATAFLOW` when some layer's hls4ml Strategy is 'resource' — but ATLAS GEMM
    layers carry hls4ml Strategy 'gemm', so a generic-resource kernel never
    triggers it and instead gets flattened by a function-level PIPELINE pragma.
    Checks the same GEMM layers hls4ml would (LayerName > Model, HLSConfig
    Strategy == 'GEMM') against ATLASConfig's resolved Target/Strategy for that
    layer (LayerName > Model).
    """
    if not hls_config:
        return False
    model_gemm = str(hls_config.get("Model", {}).get("Strategy", "")).lower() == "gemm"
    by_name = hls_config.get("LayerName") or {}
    checkpoints = [None] if model_gemm else []
    checkpoints += [n for n, c in by_name.items()
                    if isinstance(c, dict) and str(c.get("Strategy", "")).lower() == "gemm"]
    for name in checkpoints:
        if (_resolve_gemm_target(atlas_config, layer_name=name) == "generic"
                and _resolve_gemm_knobs(atlas_config, layer_name=name).get("strategy") == "resource"):
            return True
    return False


def _resolve_atlas_backend(atlas_config, fallback):
    """The run backend: ATLASConfig.Model.Backend (canonical, model-level) if set,
    else the legacy top-level Backend key (`fallback`), so existing configs keep
    working. Drives both the hls4ml convert and target validation.
    """
    if atlas_config:
        model = atlas_config.get("Model")
        if isinstance(model, dict) and model.get("Backend"):
            return model["Backend"]
    return fallback


# hls4ml frontend backend -> the gemm-ip-gen tool a target must be welded to. This is
# a backend<->tool correspondence, NOT target-specific knowledge (targets are opaque
# here; each target's own tool comes from `gemm_ip --describe`). Vivado and Vitis share
# the Vitis HLS tool.
_BACKEND_TOOL = {"catapult": "catapult", "vitis": "vitis", "vivado": "vitis"}

# hls4ml backend names are case-sensitive; accept either case in the config.
_HLS4ML_BACKEND = {"catapult": "Catapult", "vitis": "Vitis",
                   "vivado": "Vivado", "quartus": "Quartus"}


def _canonical_backend(backend):
    """Normalize a config backend string to hls4ml's expected casing (e.g. vitis ->
    Vitis); unknown names pass through unchanged."""
    return _HLS4ML_BACKEND.get(str(backend).lower(), backend)


def _describe_target(target, _cache={}):
    """Query gemm-ip-gen for a target's capability metadata ({name, tool}).

    The target->tool source of truth lives in the gemm-ip-gen target plugin, not in a
    table here — so new/evolving targets need no runner change. Raises SystemExit with
    a clear message if the target is unknown or the query fails.
    """
    if target in _cache:
        return _cache[target]
    r = subprocess.run(
        [_generator_python(), "-m", "gemm_ip", "--describe", target],
        cwd=str(WORKSPACE / "gemm-ip-gen"),
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write((r.stderr or r.stdout)[-2000:] + "\n")
        raise SystemExit(f"unknown or unqueryable gemm-ip-gen target '{target}'")
    import json
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    _cache[target] = meta
    return meta


def _generate_gemm_packages(gemm_config_path, pkg, atlas_config, backend):
    """Generate the gemm-ip-gen IP package(s) for a GEMM design.

    gemm_config.json is a JSON object keyed by hls4ml layer name. Each layer's Target
    is resolved (LayerName > Model); every resolved target must be welded to the run
    backend's tool (validated via `gemm_ip --describe`), which — because Backend is a
    single model-level choice — means all targets share one tool, so there is no
    mixed-tool build to handle. When every layer resolves to one target, a single
    gemm-ip-gen call fills `pkg` (the common path). When layers span multiple targets
    (same tool), the manifest is partitioned per target into `pkg/<target>/` and the
    per-run aggregate files are merged up to `pkg`.
    """
    import json
    manifest = json.loads(Path(gemm_config_path).read_text())
    layers = [k for k in manifest if isinstance(manifest[k], dict)]

    # Resolve each layer's target; a GEMM layer with no resolvable Target is an error.
    layer_target = {}
    for name in layers:
        t = _resolve_gemm_target(atlas_config, layer_name=name)
        if not t:
            raise SystemExit(
                f"GEMM layer '{name}' has no gemm-ip-gen target. Set "
                "ATLASConfig.Model.Target (and/or ATLASConfig.LayerName."
                f"{name}.Target).")
        layer_target[name] = t
        # DEBUG: merge per-layer mvau fold knobs (PE/SIMD/tiles/RF) from ATLASConfig into
        # the node dict so gemm-ip-gen picks them up. TODO: Ruthwik change this.
        manifest[name].update(_resolve_gemm_knobs(atlas_config, layer_name=name))
        if t == "generic":
            _snap_reuse_factor(name, manifest[name])

    # Validate every distinct target against the run backend's tool.
    want_tool = _BACKEND_TOOL.get(str(backend).lower())
    if want_tool is None:
        raise SystemExit(f"backend '{backend}' has no known gemm-ip-gen tool mapping.")
    for t in sorted(set(layer_target.values())):
        tool = _describe_target(t).get("tool")
        if tool != want_tool:
            raise SystemExit(
                f"gemm-ip-gen target '{t}' is welded to tool '{tool}', but the run "
                f"backend '{backend}' needs tool '{want_tool}'. Pick a target that "
                f"supports '{backend}', or change ATLASConfig.Model.Backend.")

    distinct = sorted(set(layer_target.values()))

    # Common path: one target for the whole design -> single call into `pkg`.
    if len(distinct) == 1:
        # DEBUG: write the knob-augmented manifest beside the original (relative
        # weight_file paths still resolve) so injected fold knobs reach gemm-ip-gen.
        # TODO: Ruthwik change this.
        aug_path = Path(gemm_config_path).parent / "gemm_config.atlas.json"
        aug_path.write_text(json.dumps(manifest, indent=2))
        _run_gemm_ip(distinct[0], aug_path, pkg)
        print(f"    package ({distinct[0]}) -> {pkg}")
        return

    # Per-layer targets (same tool): partition the manifest and generate per target,
    # then merge the aggregate files up to `pkg`. Sub-manifests live beside the original
    # so each entry's `weight_file` (relative to the config) still resolves.
    print(f"    per-layer targets: {', '.join(f'{n}:{t}' for n, t in layer_target.items())}")
    cfg_dir = Path(gemm_config_path).parent
    subdirs = {}
    for t in distinct:
        sub = {name: manifest[name] for name, lt in layer_target.items() if lt == t}
        sub_path = cfg_dir / f"gemm_config.{t}.json"
        sub_path.write_text(json.dumps(sub, indent=2))
        out = pkg / t
        _run_gemm_ip(t, sub_path, out)
        subdirs[t] = out
        print(f"    package ({t}, {len(sub)} layer(s)) -> {out}")
    # Ordered layer list (name, id, target, func) for the unified per-id dispatch header.
    # func distinguishes the two-operand (gemm_stream) IPs from the const-weight ones so
    # combine.py can emit the two-operand dispatch: a layer whose weights are not baked
    # into the core (weights_in_core False) is a runtime-B two-operand node.
    layer_specs = [{"name": name, "id": manifest[name].get("gemm_ip_index"),
                    "target": layer_target[name],
                    "func": "stream" if not manifest[name].get("weights_in_core")
                            else "stream_const_weights"} for name in layers]
    _merge_gemm_packages(pkg, subdirs, layer_specs)
    print(f"    merged package -> {pkg}")


def _run_gemm_ip(target, config_path, out_dir):
    """One gemm-ip-gen subprocess: generate `target`'s package for `config_path`."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [_generator_python(), "-m", "gemm_ip", "--target", target,
         "--config", str(config_path), "--output_dir", str(out_dir)],
        cwd=str(WORKSPACE / "gemm-ip-gen"),
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + "\n" + r.stderr[-2000:] + "\n")
        raise SystemExit(f"gemm-ip-gen failed for target '{target}' (rc={r.returncode})")


def _merge_gemm_packages(pkg, subdirs, layer_specs):
    """Merge per-target sub-packages (pkg/<target>/) into the flat `pkg` the build
    includes via the fixed $sfd/gemm_pkg convention. The per-run aggregate files are
    combined; per-core files stay in their subdir and are pulled in through the merged
    aggregates. All sub-packages share one tool (mixed-tool is rejected upstream).

    `layer_specs`: ordered [{name, id, target}] driving the unified combined header,
    which routes each hls4ml gemm call to the owning IP by CONFIG_T::gemm_ip_id.
    """
    import json
    # gemm_ip_combined.h: ONE header routing each layer's gemm call to its IP by config
    # id (generic/behavioral -> soft primary; each blackbox IP -> its per-IP entry).
    # (Not a naive include-merge of each subdir header: those share a guard and both
    # define gemm_stream_const_weights, so the blackbox path was silently dropped.)
    sys.path.insert(0, str(WORKSPACE / "gemm-ip-gen" / "src"))
    from gemm_ip.combine import unified_combined_header
    (pkg / "gemm_ip_combined.h").write_text(unified_combined_header(layer_specs))
    # integration_manifest.json: union the `cores` lists (tool/flow are uniform).
    merged = None
    for t in sorted(subdirs):
        m = json.loads((subdirs[t] / "integration_manifest.json").read_text())
        if merged is None:
            merged = {k: v for k, v in m.items() if k != "cores"}
            merged["cores"] = []
        for c in m.get("cores", []):
            c = dict(c)
            if "header" in c:  # keep the header path valid from pkg root
                c["header"] = f"{t}/{c['header']}"
            merged["cores"].append(c)
    (pkg / "integration_manifest.json").write_text(json.dumps(merged, indent=2) + "\n")
    # gemm_ip_sources.tcl / catapult_gemm_blackboxes.tcl: source each subdir's file,
    # resolved relative to this top file's own directory so paths hold from any cwd.
    for fname in ("gemm_ip_sources.tcl", "catapult_gemm_blackboxes.tcl"):
        present = [t for t in sorted(subdirs) if (subdirs[t] / fname).exists()]
        if not present:
            continue
        lines = ["# merged per-target GEMM IP sources (ATLAS per-layer targets)",
                 "set _gemm_pkg_dir [file dirname [info script]]"]
        lines += [f'source [file join $_gemm_pkg_dir {t} {fname}]' for t in present]
        (pkg / fname).write_text("\n".join(lines) + "\n")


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
                              io_type, input_data_tb, output_data_tb, part=None):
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
    if part:
        config["Part"] = part   # override the backend-default FPGA part (e.g. Versal for DSP58)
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
                   csim=True, synth=True, cosim=True, vtr=True, impl=False,
                   keras_json=None, keras_h5=None, part=None, atlas_config=None):
    """Run one design through hls4ml + gemm-ip-gen + the backend build.

    Provide EITHER a live `model` (library use) OR `keras_json`/`keras_h5` file paths
    (the CLI path — hls4ml reads them directly, no live model reconstructed).
    output_dir     : where the hls4ml project is written.
    hls_config     : an hls4ml config dict; if None, one is generated with
                     Strategy: GEMM model-wide (requires a live model).
    input_data_tb  : optional path to testbench inputs (.dat/.npy) for csim/cosim.
    output_data_tb : optional path to testbench expected outputs for csim/cosim.
    vtr            : if True (default), push the synthesized RTL through the VTR
                     place-and-route flow and report QoR (needs synth and
                     VTR_ROOT).
    Returns the built hls_model.
    """
    prj = Path(output_dir).resolve()
    pkg = prj / "gemm_pkg"

    if hls_config is None:
        hls_config = hls4ml.utils.config_from_keras_model(model, backend=backend, granularity="name")
        hls_config.setdefault("Model", {})["Strategy"] = "GEMM"

    # A generic-resource GEMM layer needs the top-level DATAFLOW pragma (hls4ml's
    # auto PipelineStyle only sets it when a layer's hls4ml Strategy is 'resource',
    # never 'gemm') or it gets flattened by a function-level PIPELINE pragma instead.
    # Never override an explicit user PipelineStyle.
    model_hls_cfg = hls_config.setdefault("Model", {})
    if "PipelineStyle" not in model_hls_cfg and _needs_dataflow_pipeline(hls_config, atlas_config):
        model_hls_cfg["PipelineStyle"] = "dataflow"
        print("ATLAS: setting HLSConfig.Model.PipelineStyle: dataflow "
              "(a GEMM layer resolves to Target generic + ATLASConfig Strategy "
              "resource, which needs the top-level DATAFLOW pragma to avoid being "
              "flattened by a function-level PIPELINE pragma)")

    print(f"=== [1/3] hls4ml convert + write ({backend}, {io_type}) -> {prj} ===")
    # Export the HLS C++ project once. The exported firmware does not depend on the
    # GEMM IP; the package is pulled in only at Catapult build time via the fixed
    # $sfd/gemm_pkg include convention baked into build_prj.tcl.
    if model is not None:
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=hls_config, output_dir=str(prj), backend=backend, io_type=io_type,
            input_data_tb=input_data_tb, output_data_tb=output_data_tb, part=part)
    else:
        hls_model = _convert_from_keras_files(
            keras_json, keras_h5, hls_config, str(prj), backend, io_type,
            input_data_tb, output_data_tb, part=part)
    hls_model.write()  # emits firmware C++ + weights + gemm_config.json + build_prj.tcl

    # gemm-ip-gen only applies to the GEMM mapping: hls4ml writes gemm_config.json
    # only when the design uses the GEMM IP (Strategy: GEMM). A soft-logic baseline
    # (e.g. Strategy=Latency) has none, so the same runner drives both mappings —
    # generate the IP package when there is a GEMM config, otherwise skip straight
    # to the build.
    gemm_config = prj / "gemm_config.json"
    if gemm_config.exists():
        # The gemm-ip-gen target(s) come from ATLASConfig (per-layer, LayerName > Model)
        # — no backend-derived default, no ATLAS_GEMM_TARGET env fallback. Each target is
        # validated against the run backend's tool; a GEMM layer with no target errors.
        print("=== [2/3] gemm-ip-gen: generate the IP package(s) -> $sfd/gemm_pkg ===")
        _generate_gemm_packages(gemm_config, pkg, atlas_config, backend)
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

    verify_failures = []
    if cosim:
        _report_cosim_latency(prj)
        if not _verify_cosim_vs_csim(prj):
            verify_failures.append("cosim-vs-csim mismatch")
    if synth:
        if not _verify_csynth_log(prj):
            verify_failures.append("II violation(s) in csynth log")
        _report_qor(prj)

    if impl:
        _run_vivado_impl(prj, part, hls_config)

    if vtr:
        _run_vtr(prj, synth)

    print(f"=== DONE: {prj} ===")
    if verify_failures:
        raise SystemExit(
            f"[verify] FAILED: {'; '.join(verify_failures)} -- see the "
            f"[verify] sections above in {prj/'atlas_run.log'}")
    return hls_model


def _run_vivado_impl(prj, part, hls_config):
    """Full Vivado run: synthesis -> place -> route on the HLS-exported RTL, reporting
    real Fmax and placed-and-routed utilization (the one Vivado stage — there is no
    standalone logic-synth mode). Out-of-context: the streaming top has far more ports
    than the package has pins, so this measures fabric timing/resources, not a pinout.
    Needs `vivado` on PATH + a license for the part; skips cleanly if either is absent."""
    import shutil
    prj = Path(prj)
    rtl = prj / "myproject_prj" / "solution1" / "syn" / "verilog"
    print("=== [Vivado impl] synth + place + route (real Fmax / routed resources) ===")
    if not rtl.is_dir():
        print(f"    skipped: no synthesized RTL at {rtl} (run with synthesis)."); return
    if shutil.which("vivado") is None:
        print("    skipped: vivado not on PATH (source the Vivado settings)."); return
    part = part or "xcve2802-vsvh1760-2MP-e-S"
    period = 5.0
    try:  # ClockPeriod (ns) drives the timing constraint, matching the HLS clock.
        period = float((hls_config or {}).get("ClockPeriod", 5.0))
    except (TypeError, ValueError):
        pass
    impl_dir = prj / "impl"
    impl_dir.mkdir(exist_ok=True)
    tcl = impl_dir / "impl.tcl"
    tcl.write_text(_VIVADO_IMPL_TCL.format(part=part, period=period))
    r = subprocess.run(
        ["vivado", "-mode", "batch", "-source", str(tcl), "-tclargs", str(impl_dir),
         "-nojournal", "-log", str(impl_dir / "vivado.log")],
        cwd=str(rtl), text=True, capture_output=True)
    out = r.stdout + r.stderr
    line = {}
    for key in ("IMPL_WNS", "IMPL_WHS", "IMPL_FMAX"):
        # Match the numeric executed output, not Vivado's echo of `puts "IMPL_WNS $wns"`.
        m = re.search(rf"{key} (-?[0-9][0-9.]*)", out)
        if m:
            line[key] = m.group(1).strip()
    if "IMPL_DONE" in out and line.get("IMPL_FMAX"):
        print(f"    WNS {line.get('IMPL_WNS','?')} | WHS {line.get('IMPL_WHS','?')}")
        print(f"    Fmax {line['IMPL_FMAX']} (period {period} ns, part {part})")
        print(f"    reports: {impl_dir/'impl_util.rpt'}, {impl_dir/'impl_timing.rpt'}")
    else:
        sys.stderr.write(out[-3000:] + "\n")
        print(f"    Vivado impl FAILED (rc={r.returncode}); see {impl_dir/'vivado.log'}")


# Full-implementation tcl: read the exported RTL, OOC-synthesize, place, route, and
# report real timing + utilization. Run from syn/verilog so relative $readmemh resolves;
# the FINN memstream weight .dat use absolute paths baked at generation time.
_VIVADO_IMPL_TCL = r"""
set outdir [lindex $argv 0]
foreach f [glob -nocomplain *.v]  {{ read_verilog     $f }}
foreach f [glob -nocomplain *.sv] {{ read_verilog -sv $f }}
synth_design -top myproject -part {part} -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name ap_clk -period {period} [get_ports ap_clk]
opt_design
place_design
route_design
report_utilization    -file $outdir/impl_util.rpt
report_timing_summary -file $outdir/impl_timing.rpt
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
set whs [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold]]
puts "IMPL_WNS $wns ns"
puts "IMPL_WHS $whs ns"
puts "IMPL_FMAX [expr {{1000.0 / ({period} - $wns)}}] MHz"
puts "IMPL_DONE"
"""


def _verify_cosim_vs_csim(prj):
    """Compare tb_data/rtl_cosim_results.log against tb_data/csim_results.log line by
    line. A "Pass" cosim status only means the testbench ran to completion -- it says
    nothing about whether the RTL produced the same numbers as csim. Returns True iff
    the files exist and are bit-exact."""
    prj = Path(prj)
    print("=== [verify] cosim vs csim ===")
    csim_f = prj / "tb_data" / "csim_results.log"
    cosim_f = prj / "tb_data" / "rtl_cosim_results.log"
    missing = [str(f) for f in (csim_f, cosim_f) if not f.exists()]
    if missing:
        print(f"    FAILED: missing {', '.join(missing)}")
        return False

    csim_lines = csim_f.read_text(errors="ignore").splitlines()
    cosim_lines = cosim_f.read_text(errors="ignore").splitlines()
    n = max(len(csim_lines), len(cosim_lines))
    first_mismatch = None
    mismatches = 0
    for i in range(n):
        a = csim_lines[i] if i < len(csim_lines) else None
        b = cosim_lines[i] if i < len(cosim_lines) else None
        if a != b:
            mismatches += 1
            if first_mismatch is None:
                first_mismatch = i
    if mismatches:
        print(f"    MISMATCH: {mismatches} of {n} rows differ (first at row {first_mismatch})")
        return False
    print(f"    bit-exact: {n} rows")
    return True


# Patterns for the csynth-log grep: (label, regex, severity). Severity "fail" makes
# the run exit non-zero; "info" is reported but does not fail the run.
_CSYNTH_LOG_PATTERNS = [
    ("Lower bound of II / HLS 200-880 (II violations)",
     re.compile(r"Lower bound of II|HLS 200-880"), "fail"),
    ("HLS 214-273 (INLINE into dataflow)", re.compile(r"HLS 214-273"), "info"),
    ("HLS 214-114/214-169 (non-canonical dataflow statements)",
     re.compile(r"HLS 214-114|HLS 214-169"), "info"),
    ("HLS 200-471 (dataflow form checks)", re.compile(r"HLS 200-471"), "info"),
    ("ERROR", re.compile(r"\bERROR\b"), "info"),
]


def _verify_csynth_log(prj):
    """Grep the Vitis HLS csynth log(s) for the warning/error classes that a plain
    "cosim: Pass" doesn't surface -- most importantly hidden II violations. Returns
    True iff no II violation was found (other categories are informational)."""
    prj = Path(prj)
    print("=== [verify] csynth log ===")
    logs = [p for p in (prj / "vitis_hls.log",
                         prj / "myproject_prj" / "solution1" / "solution1.log")
            if p.exists()]
    if not logs:
        print("    skipped: no vitis_hls.log / solution1.log found.")
        return True

    ok = True
    for label, pat, severity in _CSYNTH_LOG_PATTERNS:
        count = 0
        first = None
        for log in logs:
            for lineno, line in enumerate(log.read_text(errors="ignore").splitlines(), 1):
                if pat.search(line):
                    count += 1
                    if first is None:
                        first = f"{log}:{lineno}: {line.strip()}"
        if count:
            print(f"    {label}: {count}")
            print(f"        first: {first}")
            if severity == "fail":
                ok = False
        else:
            print(f"    {label}: 0")
    return ok


# Modules to include in the QoR table beyond the top-level myproject.
_QOR_MODULE_GLOBS = ("gemm_stream", "_drain", "_core_wrapper", "transpose", "softmax")


def _qor_short_name(xml_path):
    """myproject_<name>_csynth.xml -> <name>, stripped from the first _array/_ap_fixed
    onward (those suffixes just encode the C++ template args, not a distinct module)."""
    n = xml_path.name[:-len("_csynth.xml")]
    if n.startswith("myproject_"):
        n = n[len("myproject_"):]
    elif n == "myproject":
        n = "myproject (top)"
    for cut in ("_array", "_ap_fixed"):
        idx = n.find(cut)
        if idx != -1:
            n = n[:idx]
    return n


def _qor_field(text, tag):
    m = re.search(rf"<{tag}>([^<]*)</{tag}>", text)
    return m.group(1) if m else None


def _report_qor(prj):
    """Per-IP QoR table (II, latency, LUT, FF, DSP, BRAM_18K) read from the csynth XML
    reports, for the top-level design and every GEMM/attention submodule. A synth run
    that looks clean in the log can still have hidden II blowups or resource surprises
    in one submodule -- this is the per-IP view that catches those."""
    prj = Path(prj)
    print("=== [verify] QoR (csynth) ===")
    report_dir = prj / "myproject_prj" / "solution1" / "syn" / "report"
    if not report_dir.is_dir():
        print(f"    skipped: no report dir at {report_dir}")
        return None

    xmls = []
    top = report_dir / "myproject_csynth.xml"
    if top.exists():
        xmls.append(top)
    for pat in _QOR_MODULE_GLOBS:
        xmls.extend(sorted(report_dir.glob(f"*{pat}*_csynth.xml")))

    rows = []
    seen = set()
    # Put the top-level report first, then the rest, deduped by short name.
    ordered = ([top] if top.exists() else []) + [x for x in xmls if x != top]
    for x in ordered:
        name = _qor_short_name(x)
        if name in seen or not x.exists():
            continue
        seen.add(name)
        text = x.read_text(errors="ignore")
        rows.append({
            "module": name,
            "II": _qor_field(text, "Interval-max"),
            "latency": _qor_field(text, "Best-caseLatency"),
            "LUT": _qor_field(text, "LUT"),
            "FF": _qor_field(text, "FF"),
            "DSP": _qor_field(text, "DSP"),
            "BRAM_18K": _qor_field(text, "BRAM_18K"),
        })

    if not rows:
        print(f"    skipped: no csynth.xml reports found under {report_dir}")
        return None

    top_rows = [r for r in rows if r["module"] == "myproject (top)"]
    other_rows = sorted((r for r in rows if r["module"] != "myproject (top)"),
                         key=lambda r: r["module"])
    rows = top_rows + other_rows

    hdr = f"    {'module':<40} {'II':>6} {'latency':>8} {'LUT':>8} {'FF':>8} {'DSP':>6} {'BRAM_18K':>8}"
    print(hdr)
    for r in rows:
        def fmt(v):
            return v if v is not None else "?"
        print(f"    {r['module']:<40} {fmt(r['II']):>6} {fmt(r['latency']):>8} "
              f"{fmt(r['LUT']):>8} {fmt(r['FF']):>8} {fmt(r['DSP']):>6} {fmt(r['BRAM_18K']):>8}")
    return rows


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

    VTR runs by default, so missing prerequisites (no synthesis, no VTR_ROOT,
    no RTL) skip with a note rather than failing an otherwise-successful build; pass
    --no-vtr to opt out explicitly.
    """
    print("=== [VTR] place-and-route (VTR) ===")
    if not synth:
        print("    skipped: no synthesis run (no RTL to place-and-route).")
        return None
    vtr_root = os.environ.get("VTR_ROOT")
    if not vtr_root:
        print("    skipped: set VTR_ROOT to enable VTR.")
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


def _load_keras3_model(config, base_dir):
    """Load the live Keras-3 / HGQ2 model referenced by KerasModel (a .keras file).

    HGQ's quantized layers self-register as Keras custom objects on `import hgq`, so
    convert_from_keras_model handles them directly and their calibrated quantizer
    precisions propagate for bit-exactness. This is the ONLY correct path for HGQ2:
    hls4ml's KerasJson/KerasH5 reader is Keras-v2 and cannot parse a Keras-3 export.
    """
    ref = config.get("KerasModel")
    if not ref:
        raise ValueError("Keras-3 path (-k3) needs a KerasModel (.keras) reference in the config")
    import hgq  # noqa: F401  registers HGQ layers as Keras custom objects
    import keras
    return keras.models.load_model(str((base_dir / ref).resolve()))


def main():
    p = argparse.ArgumentParser(
        description="Run a model end-to-end through the ATLAS GEMM-IP flow from a "
                    "standard hls4ml config (the same config hls4ml itself consumes).")
    p.add_argument("--config", required=True,
                   help="standard hls4ml config (YAML/JSON): references the model "
                        "(KerasModel/KerasJson[+KerasH5]/KerasH5) and carries "
                        "HLSConfig, Backend, IOType, OutputDir")
    g = p.add_mutually_exclusive_group()
    g.add_argument("-k3", "--keras3", dest="keras_api", action="store_const", const="k3",
                   help="ingest the live Keras-3 / HGQ2 model from KerasModel (.keras) via "
                        "convert_from_keras_model (default; required for HGQ bit-exactness)")
    g.add_argument("-k2", "--keras2", dest="keras_api", action="store_const", const="k2",
                   help="ingest KerasJson + KerasH5 via hls4ml's Keras-v2 reader (legacy models)")
    p.add_argument("--no-csim", dest="csim", action="store_false", help="skip C simulation")
    p.add_argument("--no-synth", dest="synth", action="store_false", help="skip synthesis")
    p.add_argument("--skip-cosim", "--no-cosim", dest="cosim", action="store_false",
                   help="skip RTL cosim (runs by default)")
    p.add_argument("--impl", dest="impl", action="store_true",
                   help="run the full Vivado flow (synthesis + place + route) on the "
                        "exported RTL after csynth, reporting real Fmax + routed "
                        "utilization (needs Vivado + a licensed part)")
    p.add_argument("--skip-vtr", "--no-vtr", dest="vtr", action="store_false",
                   help="skip VTR place-and-route (runs by default after synthesis; "
                        "needs VTR_ROOT set)")
    p.set_defaults(csim=True, synth=True, cosim=True, vtr=True, impl=False, keras_api="k3")
    args = p.parse_args()

    import hls4ml

    config_path = Path(args.config).resolve()
    # hls4ml's own parser (JSON is valid YAML, so it handles both .yml and .json).
    config = hls4ml.converters.parse_yaml_config(str(config_path))
    base_dir = config_path.parent

    # Keras-3/HGQ2 (default): load the live .keras and convert it directly.
    # Keras-v2 (legacy): let hls4ml read KerasJson+KerasH5 with no live model.
    if args.keras_api == "k3":
        model = _load_keras3_model(config, base_dir)
        keras_json = keras_h5 = None
    else:
        model = None
        keras_json, keras_h5 = _resolve_keras_files(config, base_dir)
    hls_config = config.get("HLSConfig")
    atlas_config = config.get("ATLASConfig")  # ATLAS-only; never handed to hls4ml
    io_type = config.get("IOType", "io_stream")
    # Backend: ATLASConfig.Model.Backend is canonical (model-level); fall back to the
    # legacy top-level Backend key so existing configs keep working. Drives the hls4ml
    # convert AND gemm-ip-gen target validation.
    backend = _canonical_backend(
        _resolve_atlas_backend(atlas_config, config.get("Backend", "Catapult")))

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

    run_atlas_flow(model, output_dir, hls_config=hls_config, io_type=io_type,
                   backend=backend, input_data_tb=_rel("InputData"),
                   output_data_tb=_rel("OutputPredictions"),
                   csim=args.csim, synth=args.synth, cosim=args.cosim, vtr=args.vtr, impl=args.impl,
                   keras_json=keras_json, keras_h5=keras_h5, part=config.get("Part"),
                   atlas_config=atlas_config)


if __name__ == "__main__":
    main()
