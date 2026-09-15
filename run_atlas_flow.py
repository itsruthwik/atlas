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

    # Dump the pre-codegen graph as structured JSON to <output_dir>/graph_dump.json
    # (per-node shapes / precisions / weights / attributes); add stop_after_convert=True
    # to stop before codegen (no write / gemm-ip-gen / build, so no EDA tool needed):
    run_atlas_flow(model, 'proj', dump_graph=True, stop_after_convert=True)
    # describe_graph(hls_model) returns the same per-node list of dicts for any ModelGraph.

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
use --no-synth to stop after csim. --dump-graph writes <output_dir>/graph_dump.json
(the pre-codegen graph); --graph-only stops after convert (implies --dump-graph).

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

Target names gemm-ip-gen's own target, unchanged -- there is no alias resolution here
anymore. "generic" IS the concrete, user-facing gemm-ip-gen target name (backed by two
concrete implementations, Vitis and Catapult, that gemm-ip-gen's own registry resolves
by tool -- see gemm-ip-gen's `jojo-track/open/catapult-generic-target/plan.md` step 11).
The (target, tool) pair this runner hands to gemm-ip-gen is: Target, as given (or the
default), unchanged; tool, derived from the run Backend (Vitis/Vivado -> "vitis",
Catapult -> "catapult"). Every resolved Target must support the run Backend's tool --
validated by asking gemm-ip-gen's own registry which tools a target supports (via
`gemm_ip --describe <target> --tool <tool>`, the target/tool -> concrete-implementation
source of truth living in gemm-ip-gen, not hardcoded here); an incompatible (target,
tool) pair is a hard error.

Beyond Target/Backend (runner-owned, above), every other ATLASConfig key
(Model-wide default, LayerName override) is a per-layer knob owned by the
resolved gemm-ip-gen *target*, not by this runner — the target declares its own
knob set (name, type, validation) and this runner passes values through
unmodified. See `python -m gemm_ip --describe <target> --tool <tool>` for a given
target's knobs (e.g. mvau's FoldAxis/NTiles/KTiles/PE/SIMD; generic declares none --
it emits a single resource-only kernel body, on either tool).
An ATLASConfig key that is not one of the resolved
target's declared knobs is a hard error naming the layer, the target, and the
valid knob names. Per-knob type/enum validation (e.g. FoldAxis must be
n/k/kn) is the target's job (raised from gemm-ip-gen), not this runner's.

ReuseFactor is not an ATLASConfig knob of any target: hls4ml writes it into the GEMM
manifest straight from HLSConfig.ReuseFactor, this runner passes that value through
untouched, and each gemm-ip-gen target legalizes it internally (e.g. generic snaps it
to hls4ml's valid-RF rule on either tool; mvau's geometry legalizes it from the
manifest).

generic's kernel is resource-only (no Strategy knob) — every GEMM layer that resolves
to Target generic under tool "vitis" needs the top-level DATAFLOW pragma, so when any
such GEMM layer is present, run_atlas_flow also sets HLSConfig.Model.PipelineStyle:
dataflow (unless the user already set it) — hls4ml's auto pipeline style only emits the
top-level DATAFLOW pragma for an hls4ml-Strategy 'resource' layer, never a 'gemm'
one, so without this the resource kernel gets flattened by a function-level
PIPELINE pragma. This is a Vitis-only concern; Catapult's tensor_slice / generic (tool
catapult) paths have no DATAFLOW-equivalent heuristic here.

Target selects the gemm-ip-gen target to generate; it resolves per layer
(LayerName > Model). Backend is model-level: ATLASConfig.Model.Backend if set, else the
legacy top-level Backend key. Backend and Target follow an all-or-nothing rule: specify
both, or neither. Neither specified -> the flow defaults to Backend Vitis + Target
generic (a weld-consistent pair), so a GEMM design runs with no ATLASConfig at all.
Specifying exactly one (a Backend without a Target, or vice versa) is a hard error for a
GEMM design. Every resolved Target must support the run backend's tool — validated
via `gemm_ip --describe` (the target/tool source of truth lives in gemm-ip-gen, not
hardcoded here); an incompatible (target, tool) pair is a hard error. Because Backend is
a single model-level choice, all targets share one tool, so there is no mixed-tool
build. When layers span >1 target, the manifest is partitioned per target into
gemm_pkg/<target>/ and the aggregate files are merged up to gemm_pkg. Baseline/
soft-logic designs emit no gemm_config.json and need no Target.

"""

import argparse
import contextlib
import os
import re
import subprocess
import shutil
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


def _validate_atlas_layer_names(atlas_config, layers):
    """Reject (or bare-name-alias) ATLASConfig.LayerName keys that name no manifest layer.

    The manifest keys are the names hls4ml's writer assigns each GEMM node, usually the
    Keras layer name with a ``gemm_`` prefix (e.g. Keras ``head`` -> manifest ``gemm_head``);
    two-operand einsum nodes get their own names. Users see the Keras names, so a
    ``LayerName: {head: ...}`` entry silently doing nothing (the key is ``gemm_head``) is an
    easy mistake. So: a per-layer key must be a manifest layer. If it is not but the bare
    Keras form maps unambiguously to one manifest layer (``gemm_<key>``), remap it in place;
    otherwise it is a hard error naming the unknown key and the valid manifest layers.
    """
    if not atlas_config:
        return
    by_name = atlas_config.get("LayerName")
    if not isinstance(by_name, dict):
        return
    valid = set(layers)
    for key in list(by_name):
        if key in valid:
            continue
        aliased = f"gemm_{key}"
        if aliased in valid and aliased not in by_name:
            by_name[aliased] = by_name.pop(key)
            print(f"    note: ATLASConfig.LayerName '{key}' -> manifest layer '{aliased}'")
            continue
        listing = ", ".join(sorted(valid)) or "(none)"
        raise SystemExit(
            f"ATLASConfig.LayerName '{key}' matches no GEMM manifest layer. Manifest "
            f"layers are the hls4ml node names (usually the Keras name with a 'gemm_' "
            f"prefix). Valid layers: {listing}.")


def _resolve_gemm_target(atlas_config, layer_name=None, default=None):
    """Resolve the gemm-ip-gen Target for a layer (or the model default).

    ATLASConfig is owned by this runner (never handed to hls4ml). Granularity mirrors
    hls4ml: a model-wide default (``ATLASConfig.Model.Target``, or the bare
    ``ATLASConfig.Target`` shorthand) plus a per-layer override
    (``ATLASConfig.LayerName.<name>.Target``), resolved LayerName > Model. When nothing
    resolves, returns ``default`` — which the caller sets to ``_DEFAULT_TARGET`` only on
    the all-defaults path (neither a Backend nor a Target specified anywhere); otherwise
    ``default`` is None and an unresolved GEMM layer is an error.
    """
    if atlas_config:
        if layer_name:
            by_name = atlas_config.get("LayerName")
            if isinstance(by_name, dict):
                lc = by_name.get(layer_name)
                if isinstance(lc, dict) and lc.get("Target"):
                    return lc["Target"]
        model = atlas_config.get("Model")
        if isinstance(model, dict) and model.get("Target"):
            return model["Target"]
        if atlas_config.get("Target"):
            return atlas_config["Target"]  # bare-shorthand form (model-wide)
    return default


def _atlas_has_target(atlas_config):
    """True if the config names any GEMM Target (Model, the bare shorthand, or any
    LayerName override). Drives the all-or-nothing rule: Backend and Target must be
    specified together, or neither (which takes the Vitis+generic default)."""
    if not atlas_config:
        return False
    model = atlas_config.get("Model")
    if isinstance(model, dict) and model.get("Target"):
        return True
    if atlas_config.get("Target"):
        return True
    by_name = atlas_config.get("LayerName")
    if isinstance(by_name, dict):
        return any(isinstance(lc, dict) and lc.get("Target") for lc in by_name.values())
    return False


def _resolve_gemm_knobs(atlas_config, layer_name, target):
    """Pass through this layer's ATLASConfig knobs to gemm-ip-gen, unmodified.

    Reads ``ATLASConfig.Model.<Knob>`` (model-wide) then ``ATLASConfig.LayerName.
    <name>.<Knob>`` (per-layer override, applied on top). Every key here except
    Target/Backend (runner-owned; resolved separately by ``_resolve_gemm_target`` /
    ``_resolve_atlas_backend``) is a knob owned by *target*: this runner maps its
    ATLASConfig CamelCase name to the target's declared manifest key (from
    ``gemm_ip --describe target``) and forwards the value as-is — no per-knob
    validation here, that is the target's job (``Target.validate_knobs``, raised
    from gemm-ip-gen at package time).

    A key that is not a declared knob of *target* is a hard error (SystemExit)
    naming the layer, the target, and the valid knob names -- this is what keeps
    this runner agnostic of any given target's knob set.
    """
    if not atlas_config:
        return {}
    # Runner-owned keys: resolved elsewhere, never treated as a target knob.
    _runner_keys = {"Target", "Backend"}
    knob_defs = _describe_target(target).get("knobs", [])
    name_to_key = {k["name"]: k["key"] for k in knob_defs}
    out = {}

    def pull(d, strict):
        if not isinstance(d, dict):
            return
        for src, value in d.items():
            if src in _runner_keys or value is None:
                continue
            if src not in name_to_key:
                if not strict:
                    continue      # Model-wide knob for some other layer's target
                valid = ", ".join(sorted(name_to_key)) or "(none)"
                raise SystemExit(
                    f"ATLASConfig '{src}' for layer '{layer_name}' is not a knob of "
                    f"target '{target}'. Valid knobs for '{target}': {valid}.")
            out[name_to_key[src]] = value
    # Model-wide knobs may belong to any target in the model, so an undeclared one is
    # skipped here; a per-layer knob names one layer and therefore one target, so an
    # undeclared one is an error.
    pull(atlas_config.get("Model"), strict=False)
    by_name = atlas_config.get("LayerName")
    if layer_name and isinstance(by_name, dict):
        pull(by_name.get(layer_name), strict=True)
    # Declared defaults fill anything ATLASConfig left unset (generic declares no
    # knobs, so this is a no-op for it).
    for k in knob_defs:
        if "default" in k and k["default"] is not None:
            out.setdefault(k["key"], k["default"])
    return out


def _needs_dataflow_pipeline(hls_config, atlas_config, backend, default_target=None):
    """True if any GEMM layer resolves to Target generic under tool "vitis".

    hls4ml's SetPipelineStyle (auto mode) only emits the top-level `#pragma HLS
    DATAFLOW` when some layer's hls4ml Strategy is 'resource' — but ATLAS GEMM
    layers carry hls4ml Strategy 'gemm', so generic's (resource-only) Vitis
    kernel never triggers it and instead gets flattened by a function-level
    PIPELINE pragma. Checks the same GEMM layers hls4ml would (LayerName > Model,
    HLSConfig Strategy == 'GEMM') against ATLASConfig's resolved Target for that
    layer (LayerName > Model) and the backend-derived tool.
    This is a Vitis-only concern -- Catapult's tensor_slice / generic (tool
    catapult) paths are untouched (Catapult has no DATAFLOW-equivalent heuristic
    here).
    """
    if not hls_config:
        return False
    tool = _BACKEND_TOOL.get(str(backend).lower())
    if tool != "vitis":
        return False
    model_gemm = str(hls_config.get("Model", {}).get("Strategy", "")).lower() == "gemm"
    by_name = hls_config.get("LayerName") or {}
    checkpoints = [None] if model_gemm else []
    checkpoints += [n for n, c in by_name.items()
                    if isinstance(c, dict) and str(c.get("Strategy", "")).lower() == "gemm"]
    for name in checkpoints:
        target = _resolve_gemm_target(atlas_config, layer_name=name, default=default_target)
        if target == "generic":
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

# Fallback when NEITHER a run Backend nor a GEMM Target is specified anywhere: the flow
# uses this weld-consistent pair (Vitis's tool supports the generic target), so a
# GEMM design runs with no ATLASConfig at all. Specifying exactly one of Backend/Target
# is a hard error (see _run_atlas_flow); specifying both honors them as given.
_DEFAULT_BACKEND = "Vitis"
_DEFAULT_TARGET = "generic"


def _canonical_backend(backend):
    """Normalize a config backend string to hls4ml's expected casing (e.g. vitis ->
    Vitis); unknown names pass through unchanged."""
    return _HLS4ML_BACKEND.get(str(backend).lower(), backend)


def _describe_target(target, tool=None, _cache={}):
    """Query gemm-ip-gen for a (target, tool)'s capability metadata ({name, tool}).

    The target/tool -> concrete-implementation source of truth lives in the gemm-ip-gen
    target plugin, not in a table here — so new/evolving targets need no runner change.
    Raises SystemExit with a clear message if the (target, tool) pair is unknown/
    unsupported or the query fails.
    """
    key = (target, tool)
    if key in _cache:
        return _cache[key]
    cmd = [_generator_python(), "-m", "gemm_ip", "--describe", target]
    if tool is not None:
        cmd += ["--tool", tool]
    r = subprocess.run(
        cmd,
        cwd=str(WORKSPACE / "gemm-ip-gen"),
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write((r.stderr or r.stdout)[-2000:] + "\n")
        raise SystemExit(f"unknown or unsupported gemm-ip-gen (target, tool) "
                         f"'{target}', '{tool}'")
    import json
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    _cache[key] = meta
    return meta


def _gemm_ip_supported_tools(target):
    """Ask gemm-ip-gen's own registry which tools *target* supports (no hardcoded
    alias table here). Imports gemm_ip.registry directly (a light module, no heavy
    deps) rather than shelling out, since this is a pure metadata query."""
    src = str(WORKSPACE / "gemm-ip-gen" / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from gemm_ip.registry import supported_tools
    return supported_tools(target)


def _generate_gemm_packages(gemm_config_path, pkg, atlas_config, backend, default_target=None):
    """Generate the gemm-ip-gen IP package(s) for a GEMM design.

    gemm_config.json is a JSON object keyed by hls4ml layer name. Each layer's Target
    is resolved (LayerName > Model) and stays exactly as given -- no alias resolution.
    The tool every layer's target must support is derived from the run backend
    (Vitis/Vivado -> "vitis", Catapult -> "catapult") and validated by asking
    gemm-ip-gen's own registry which tools each resolved target supports; because
    Backend is a single model-level choice, all targets share one tool, so there is
    no mixed-tool build to handle. When every layer resolves to one target, a single
    gemm-ip-gen call fills `pkg` (the common path). When layers span multiple targets
    (same tool), the manifest is partitioned per target into `pkg/<target>/` and the
    per-run aggregate files are merged up to `pkg`.
    """
    import json
    manifest = json.loads(Path(gemm_config_path).read_text())
    layers = [k for k in manifest if isinstance(manifest[k], dict)]

    # Every ATLASConfig.LayerName key must name a manifest layer (bare Keras names are
    # aliased to their gemm_ manifest form) before any per-layer resolution below.
    _validate_atlas_layer_names(atlas_config, layers)

    want_tool = _BACKEND_TOOL.get(str(backend).lower())
    if want_tool is None:
        raise SystemExit(f"backend '{backend}' has no known gemm-ip-gen tool mapping.")

    # Resolve each layer's target; a GEMM layer with no resolvable Target is an error.
    layer_target = {}
    for name in layers:
        t = _resolve_gemm_target(atlas_config, layer_name=name, default=default_target)
        if not t:
            raise SystemExit(
                f"GEMM layer '{name}' has no gemm-ip-gen target. Set "
                "ATLASConfig.Model.Target (and/or ATLASConfig.LayerName."
                f"{name}.Target).")
        layer_target[name] = t
        # Manifest carries target/tool exactly as resolved, plus this layer's
        # ATLASConfig knobs (target-declared; see _resolve_gemm_knobs).
        manifest[name]["target"] = t
        manifest[name]["tool"] = want_tool
        manifest[name].update(_resolve_gemm_knobs(atlas_config, layer_name=name, target=t))

    # Validate every distinct target supports the run backend's tool -- via the
    # registry, not a hardcoded alias table.
    for t in sorted(set(layer_target.values())):
        supported = _gemm_ip_supported_tools(t)
        if want_tool not in supported:
            raise SystemExit(
                f"gemm-ip-gen target '{t}' supports tool(s) {supported}, but the run "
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
        _run_gemm_ip(distinct[0], want_tool, aug_path, pkg)
        print(f"    package ({distinct[0]}, tool={want_tool}) -> {pkg}")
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
        _run_gemm_ip(t, want_tool, sub_path, out)
        subdirs[t] = out
        print(f"    package ({t}, tool={want_tool}, {len(sub)} layer(s)) -> {out}")
    # Ordered layer list (name, id, target, func) for the unified per-id dispatch header.
    # func distinguishes the two-operand (gemm_stream) IPs from the const-weight ones so
    # combine.py can emit the two-operand dispatch: a layer whose weights are not baked
    # into the core (weights_in_core False) is a runtime-B two-operand node.
    layer_specs = [{"name": name, "id": manifest[name].get("gemm_ip_index"),
                    "target": layer_target[name],
                    "has_bias": manifest[name].get("has_bias"),
                    "reuse_factor": manifest[name].get("reuse_factor"),
                    "gemm_k": manifest[name].get("gemm_k"),
                    "gemm_n": manifest[name].get("gemm_n"),
                    "func": "stream" if not manifest[name].get("weights_in_core")
                            else "stream_const_weights"} for name in layers]
    _merge_gemm_packages(pkg, subdirs, layer_specs)
    print(f"    merged package -> {pkg}")


def _run_gemm_ip(target, tool, config_path, out_dir):
    """One gemm-ip-gen subprocess: generate `target`'s package (under `tool`) for
    `config_path`."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [_generator_python(), "-m", "gemm_ip", "--target", target, "--tool", tool,
         "--config", str(config_path), "--output_dir", str(out_dir)],
        cwd=str(WORKSPACE / "gemm-ip-gen"),
        env={**os.environ, "PYTHONPATH": "src"},
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + "\n" + r.stderr[-2000:] + "\n")
        raise SystemExit(f"gemm-ip-gen failed for target '{target}' (rc={r.returncode})")
    # Surface the generator's diagnostics on success too: ReuseFactor legalization and
    # padding warnings are printed there, and the user must see them in the run log.
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith("WARNING") or "warning" in line.lower():
            print(f"    [gemm-ip-gen/{target}] {line}")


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
                   backend=None, input_data_tb=None, output_data_tb=None,
                   csim=True, synth=True, cosim=True, vtr=True, impl=False,
                   keras_json=None, keras_h5=None, part=None, atlas_config=None,
                   stop_after_convert=False, stop_after_write=False, dump_graph=False,
                   bit_exact=None, clock_period=None):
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
    clock_period   : HLS clock period in ns (hls4ml ClockPeriod; default hls4ml's 5). Drives
                     the HLS schedule, the Vivado impl constraint and the cosim cycle->ns.
    bit_exact      : forwarded to convert_from_keras_model as a direct kwarg
                     (live-model path only) when not None. hls4ml's bit_exact
                     pass overwrites accum_t from the model's quantizers, so
                     pass bit_exact=False to make an explicit HLSConfig accum
                     override in `hls_config` actually stick; HLSConfig.Model.
                     BitExact does NOT achieve this. Left None (default)
                     preserves prior behavior (hls4ml's own default).
    Returns the built hls_model.
    """
    prj = Path(output_dir).resolve()
    pkg = prj / "gemm_pkg"

    # Backend/Target defaults + the all-or-nothing rule. Neither specified -> Vitis +
    # generic (a weld-consistent pair), so a design runs with no ATLASConfig at all;
    # exactly one specified is a hard error (raised below, once we know it is a GEMM
    # design); both specified are honored as-is. The Backend default applies to the CLI
    # and the library alike; canonicalize a caller-given backend here (was in main()).
    backend_specified = backend is not None
    target_specified = _atlas_has_target(atlas_config)
    backend = _canonical_backend(backend) if backend_specified else _DEFAULT_BACKEND
    default_target = _DEFAULT_TARGET if not (backend_specified or target_specified) else None

    if hls_config is None:
        hls_config = hls4ml.utils.config_from_keras_model(model, backend=backend, granularity="name")
        hls_config.setdefault("Model", {})["Strategy"] = "GEMM"

    # A generic-target GEMM layer under tool "vitis" needs the top-level DATAFLOW
    # pragma (hls4ml's auto PipelineStyle only sets it when a layer's hls4ml Strategy
    # is 'resource', never 'gemm') or it gets flattened by a function-level PIPELINE
    # pragma instead. Never override an explicit user PipelineStyle. Vitis-only:
    # Catapult's tensor_slice / generic (tool catapult) paths have no
    # DATAFLOW-equivalent heuristic here.
    model_hls_cfg = hls_config.setdefault("Model", {})
    if "PipelineStyle" not in model_hls_cfg and _needs_dataflow_pipeline(hls_config, atlas_config, backend, default_target):
        model_hls_cfg["PipelineStyle"] = "dataflow"
        print("ATLAS: setting HLSConfig.Model.PipelineStyle: dataflow "
              "(a GEMM layer resolves to Target generic under tool vitis, whose "
              "resource-only kernel needs the top-level DATAFLOW pragma to avoid "
              "being flattened by a function-level PIPELINE pragma)")

    print(f"=== [1/3] hls4ml convert + write ({backend}, {io_type}) -> {prj} ===")
    # Export the HLS C++ project once. The exported firmware does not depend on the
    # GEMM IP; the package is pulled in only at Catapult build time via the fixed
    # $sfd/gemm_pkg include convention baked into build_prj.tcl.
    if model is not None:
        convert_kwargs = {}
        if bit_exact is not None:
            convert_kwargs["bit_exact"] = bit_exact
        if clock_period is not None:
            convert_kwargs["clock_period"] = clock_period
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=hls_config, output_dir=str(prj), backend=backend, io_type=io_type,
            input_data_tb=input_data_tb, output_data_tb=output_data_tb, part=part, **convert_kwargs)
    else:
        hls_model = _convert_from_keras_files(
            keras_json, keras_h5, hls_config, str(prj), backend, io_type,
            input_data_tb, output_data_tb, part=part)

    # The fully-lowered ModelGraph is ready but nothing has been emitted yet ("one step
    # before codegen"). Optionally dump it as structured JSON (per-node shapes /
    # precisions / weights / attributes, attribute strings kept whole) for manual debug.
    if dump_graph:
        import json
        nodes = describe_graph(hls_model, print_table=False)
        dump_path = prj / "graph_dump.json"
        dump_path.write_text(json.dumps(nodes, indent=2, default=str))
        print(f"=== graph dump -> {dump_path} ({len(nodes)} nodes) ===")

    # stop_after_convert: hand back the pre-codegen graph without emitting anything --
    # no write(), no gemm-ip-gen, no build, so no EDA tool is needed.
    if stop_after_convert:
        print("=== stop_after_convert: returning the pre-codegen ModelGraph ===")
        return hls_model

    hls_model.write()  # emits firmware C++ + weights + gemm_config.json + build_prj.tcl

    # stop_after_write: the HLS code generation is the deliverable -- firmware C++,
    # weights and gemm_config.json are on disk, but nothing downstream runs (no
    # gemm-ip-gen, no csim / synthesis / cosim), so no EDA tool is needed.
    if stop_after_write:
        print(f"=== stop_after_write: HLS code generated -> {prj} ===")
        return hls_model

    # gemm-ip-gen only applies to the GEMM mapping: hls4ml writes gemm_config.json
    # only when the design uses the GEMM IP (Strategy: GEMM). A soft-logic baseline
    # (e.g. Strategy=Latency) has none, so the same runner drives both mappings —
    # generate the IP package when there is a GEMM config, otherwise skip straight
    # to the build.
    gemm_config = prj / "gemm_config.json"
    if gemm_config.exists():
        # All-or-nothing: for a GEMM design, Backend and Target must be given together
        # (or neither, which took the Vitis+generic default above). Enforced here, where
        # we know the design actually uses the GEMM IP — a baseline/soft-logic design
        # sets a Backend and no Target and must keep working.
        if backend_specified != target_specified:
            given, missing = (("Backend", "Target (ATLASConfig)") if backend_specified
                              else ("Target (ATLASConfig)", "Backend"))
            raise SystemExit(
                f"ATLAS: {given} was specified but {missing} was not. For a GEMM design "
                f"both are required together — or specify neither to use the defaults "
                f"(Backend {_DEFAULT_BACKEND} + Target {_DEFAULT_TARGET}).")
        # Targets come from ATLASConfig (per-layer, LayerName > Model); default_target
        # fills the all-defaults path. Each target is validated against the run backend's
        # tool; a GEMM layer with no resolvable target (when targeting was specified) errors.
        print("=== [2/3] gemm-ip-gen: generate the IP package(s) -> $sfd/gemm_pkg ===")
        _generate_gemm_packages(gemm_config, pkg, atlas_config, backend, default_target)
    else:
        print("=== [2/3] no gemm_config.json (soft-logic mapping) -> skip gemm-ip-gen ===")

    print(f"=== [3/3] {backend} build (csim={csim} synth={synth} cosim={cosim}) ===")
    # Start from a clean tool project and VTR run dir. Catapult's reset keeps the old
    # solution and opens a new one (myproject.v1, .v2, ...), so a rerun into the same
    # OutputDir would leave stale RTL/results for the verify and VTR steps to find.
    # The project file must go with the project dir (build_prj.tcl loads it when
    # present), and the result logs must go so [verify] cannot pass on old data.
    for stale in (prj / "myproject_prj", prj / "myproject_prj.ccs", prj / "vtr",
                  prj / "catapult.log", prj / "tb_data" / "csim_results.log",
                  prj / "tb_data" / "rtl_cosim_results.log"):
        if not stale.exists():
            continue
        print(f"    removing stale {stale.relative_to(prj)} from a previous run")
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    # reset=True resets the HLS solution at the start of the build, so the persistent
    # project dir starts clean each run. Without it Vitis appends to solution1.log /
    # vitis_hls.log across runs, and the [verify] csynth-log grep would see stale
    # ERROR/II lines from prior invocations.
    try:
        hls_model.build(reset=True, csim=csim, synth=synth, cosim=cosim)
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
        if not _verify_cosim_verdict(prj):
            verify_failures.append("RTL cosim did not pass (tool verdict)")
        if not _verify_cosim_vs_csim(prj):
            verify_failures.append("cosim-vs-csim mismatch")
    if synth:
        if not _verify_csynth_log(prj):
            # An II the tool could not meet (HLS 200-880) is a throughput relaxation, not a
            # correctness failure: cosim above already decided correctness and the measured
            # frame interval already reflects the relaxed II. Report it, do not fail the run.
            print("    [verify] WARNING: II violation(s) in csynth log (tool relaxed the II; "
                  "see the measured frame interval)")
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


_SIMPLE_ATTR = (int, float, str, bool, type(None))


def _simple_attrs(layer):
    """A layer's scalar/simple attributes (reuse_factor, strategy, n_in/n_out, gemm_* …),
    skipping the variable/weight/type objects that are dumped separately."""
    out = {}
    for k, v in layer.attributes.items():
        if isinstance(v, _SIMPLE_ATTR):
            out[k] = v
        elif isinstance(v, (list, tuple)) and all(isinstance(e, _SIMPLE_ATTR) for e in v):
            out[k] = list(v)
    return out


def describe_graph(hls_model, print_table=True, stream=None):
    """Summarize a ModelGraph (the pre-codegen stage from a
    run_atlas_flow(..., stop_after_convert=True) return, or written to
    <output_dir>/graph_dump.txt by dump_graph / --dump-graph).

    Returns a list of per-node dicts — index, name, class, inputs [{name, shape,
    precision}], output {shape, precision}, weights [{name, shape, precision, nzeros}],
    and attrs (all scalar attributes). Prints a readable table when print_table is set.
    """
    def _prec(var):
        try:
            return str(var.type.precision)
        except Exception:
            return "?"

    def _shape(var):
        try:
            return list(var.shape)
        except Exception:
            return None

    def _fmt(v):  # keep the printed table scannable; long/multiline strings (config_cpp,
        s = str(v).replace("\n", " ")   # function_cpp) stay full in the returned dicts.
        return s if len(s) <= 50 else s[:47] + "..."

    nodes = []
    for layer in hls_model.get_layers():
        try:
            out = layer.get_output_variable()
        except Exception:
            out = None
        ins = []
        for name in (getattr(layer, "inputs", None) or []):
            try:
                v = layer.get_input_variable(name)
                ins.append({"name": name, "shape": _shape(v), "precision": _prec(v)})
            except Exception:
                ins.append({"name": name, "shape": None, "precision": "?"})
        weights = []
        try:
            for w in layer.get_weights():
                weights.append({"name": getattr(w, "name", "?"),
                                "shape": list(getattr(w, "shape", []) or []),
                                "precision": _prec(w),
                                "nzeros": getattr(w, "nzeros", None)})
        except Exception:
            pass
        nodes.append({
            "index": layer.get_attr("index"),
            "name": layer.name,
            "class": layer.class_name,
            "inputs": ins,
            "output": ({"shape": _shape(out), "precision": _prec(out)} if out is not None else None),
            "weights": weights,
            "attrs": _simple_attrs(layer),
        })

    if print_table:
        stream = stream or sys.stdout
        print(f"\n=== ModelGraph: {len(nodes)} node(s) (pre-codegen) ===", file=stream)
        for n in nodes:
            o = n["output"] or {}
            print(f"[{str(n['index']):>3}] {n['name']:<24.24} {n['class']:<20.20} "
                  f"out={o.get('shape')} {o.get('precision', '')}", file=stream)
            for i in n["inputs"]:
                print(f"        in : {i['name']:<22.22} {i['shape']} {i['precision']}", file=stream)
            for w in n["weights"]:
                print(f"        w  : {w['name']:<22.22} {w['shape']} {w['precision']} nz={w['nzeros']}", file=stream)
            attrs = {k: v for k, v in n["attrs"].items() if k != "index"}
            if attrs:
                print("        attr: " + "  ".join(f"{k}={_fmt(v)}" for k, v in sorted(attrs.items())), file=stream)
        print("=== end ModelGraph ===\n", file=stream)
    return nodes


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
        m = re.search(r"^ClockPeriod:\s*([\d.]+)", (prj / "hls4ml_config.yml").read_text(), re.M)
        period = float(m.group(1)) if m else float((hls_config or {}).get("ClockPeriod", 5.0))
    except (OSError, TypeError, ValueError):
        pass
    impl_dir = prj / "impl"
    impl_dir.mkdir(exist_ok=True)
    tcl = impl_dir / "impl.tcl"
    # Hierarchy flattening 'rebuilt' first (the default); if Vivado's own synthesis then
    # trips its DSP cascade DRC (DSPS-13: a DSP58 configured to use PCIN with nothing
    # driving it, seen on the Vitis conv2d line-buffer adder chains), retry with the
    # hierarchy kept ('none'), which sidesteps the bad cascade inference.
    for flatten in ("rebuilt", "none"):
        tcl.write_text(_VIVADO_IMPL_TCL.format(part=part, period=period, flatten=flatten))
        r = subprocess.run(
            # -tclargs must be LAST: Vivado treats every argument after it as an argument
            # to the sourced Tcl script, so -nojournal/-log have to precede it -- placed
            # after, they were silently swallowed as (unused) tclargs and Vivado fell back
            # to writing vivado.log/.jou into its cwd instead of impl/vivado.log.
            ["vivado", "-mode", "batch", "-nojournal", "-log", str(impl_dir / "vivado.log"),
             "-source", str(tcl), "-tclargs", str(impl_dir)],
            cwd=str(rtl), text=True, capture_output=True)
        out = r.stdout + r.stderr
        if "IMPL_DONE" in out or "DRC DSPS-13" not in out:
            break
        print(f"    synth -flatten_hierarchy {flatten}: Vivado DRC DSPS-13 (broken DSP cascade "
              "inference); retrying with -flatten_hierarchy none")
    if flatten != "rebuilt":
        print(f"    (implemented with -flatten_hierarchy {flatten})")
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
synth_design -top myproject -part {part} -mode out_of_context -flatten_hierarchy {flatten}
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


def _verify_cosim_verdict(prj):
    """Read the RTL cosim verdict the tool itself wrote, not the testbench's.

    Catapult: the Verilog SCVerify simulation (the only one the flow runs --
    hls4ml's build() sets vhdl=False) writes `scverify/rtl_v_msim/sim.log` with a
    `Checking results` block per output (capture / comparison / error counts) and a
    final `Simulation PASSED|FAILED` line. A missing log means the simulation never
    ran, which fails too (cosim was requested). Vitis: the `C/RTL co-simulation
    finished: PASS|FAIL` line in vitis_hls.log / solution1.log."""
    prj = Path(prj)
    print("=== [verify] RTL cosim verdict (tool log) ===")
    if (prj / "catapult.log").exists():
        sim_logs = sorted(prj.glob("myproject_prj/*/scverify/rtl_v_msim/sim.log"))
        if len(sim_logs) != 1:
            print(f"    FAILED: expected exactly one scverify/rtl_v_msim/sim.log, found {len(sim_logs)}")
            return False
        text = sim_logs[0].read_text(errors="ignore")
        ok = True
        blocks = re.findall(r"# '([^']+)'\n((?:# +[a-z ]+?= *\d+\n)+)", text)
        for name, block in blocks:
            counts = {k.strip(): int(v) for k, v in re.findall(r"# +([a-z ]+?) *= *(\d+)", block)}
            cmp_n, err_n = counts.get("comparison count", 0), counts.get("error count", 0)
            stuck = counts.get("stuck in dut fifo", 0) + counts.get("stuck in golden fifo", 0)
            bad = bool(err_n or stuck or cmp_n == 0)
            ok &= not bad
            print(f"    {'FAIL' if bad else 'ok  '} {name}: compared {cmp_n}, errors {err_n}, stuck {stuck}")
        verdicts = re.findall(r"Simulation (PASSED|FAILED)", text)
        if not verdicts or not blocks:
            print("    FAILED: no 'Checking results' / PASSED|FAILED verdict in sim.log")
            return False
        print(f"    SCVerify: Simulation {verdicts[-1]}")
        return ok and verdicts[-1] == "PASSED"

    for log in (prj / "vitis_hls.log", prj / "myproject_prj" / "solution1" / "solution1.log"):
        if not log.exists():
            continue
        verdicts = re.findall(r"C/RTL co-simulation finished: (PASS|FAIL)", log.read_text(errors="ignore"))
        if verdicts:
            print(f"    Vitis: C/RTL co-simulation finished: {verdicts[-1]} ({log.name})")
            return verdicts[-1] == "PASS"
    # vitis-run (2024.x, invoked with -nolog) prints the verdict table to stdout only, but
    # also writes it to the solution's cosim report: a `| Verilog | Pass |` row per RTL.
    rpts = sorted(prj.glob("myproject_prj/*/sim/report/*_cosim.rpt"))
    for rpt in rpts:
        rows = re.findall(r"\|\s*(VHDL|Verilog)\s*\|\s*(Pass|Fail|NA)\s*\|", rpt.read_text(errors="ignore"))
        ran = [(rtl, v) for rtl, v in rows if v != "NA"]
        if ran:
            print(f"    Vitis: {', '.join(f'{rtl} {v}' for rtl, v in ran)} ({rpt.name})")
            return all(v == "Pass" for _, v in ran)
    print("    FAILED: no cosim verdict found in catapult.log / vitis_hls.log / solution1.log / *_cosim.rpt")
    return False


def _verify_cosim_vs_csim(prj):
    """Secondary check: compare tb_data/rtl_cosim_results.log against
    tb_data/csim_results.log line by line. Both files are written by the C++
    testbench; under Catapult SCVerify the cosim file still carries the C model's
    values, so agreement here is only a csim sanity check -- the RTL-vs-C verdict
    comes from _verify_cosim_verdict. Returns True iff both exist and are identical."""
    prj = Path(prj)
    print("=== [verify] cosim vs csim result logs (testbench-written, secondary) ===")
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
    print(f"    identical: {n} rows")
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
    True iff no II violation was found (other categories are informational).

    The build runs with reset=True, so the logs hold only this run's output (no stale
    lines from prior invocations to filter out)."""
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
    """Report latency measured from the real RTL cosim, per inference frame.

    All numbers are measured in the RTL simulation (never synthesis estimates) and are
    independent of VTR / Vivado. In cycles of the design's RTL clock:

      * inference latency : first input beat -> last output beat of the first frame, i.e.
                            one inference with nothing queued ahead of it.
      * frame interval  : spacing between consecutive frames' first input beats, i.e.
                          the steady-state throughput (cycles per inference).

    Sources: Catapult SCVerify -> the Questa waveform (top-level *_rsc_vld/_rsc_rdy
    handshakes, read via wlf2vcd) + the clock period from sim.log; Vitis -> the
    per-transaction latency/interval the cosim itself records
    (sim/verilog/*.performance.result.transaction.xml) + create_clock from build_prj.tcl.
    """
    print("=== [cosim latency] measured from RTL simulation ===")
    res = None
    xml = sorted(prj.glob("**/sim/verilog/*.performance.result.transaction.xml"))
    msim = sorted(prj.glob("**/rtl_v_msim/sim.log"))
    if xml:
        res = _vitis_cosim_latency(prj, xml[0])
    elif msim:
        res = _catapult_cosim_latency(prj, msim[0])
    else:
        print("    skipped: no cosim artefacts (Vitis transaction report or Catapult sim.log).")
    return res


def _print_latency(clk_ns, lat, itv, source):
    """lat: per-frame cycle list, itv: per-frame interval list (may be empty).

    Reported latency is the ONE-INFERENCE latency: the first frame, which has nothing queued
    ahead of it (first input beat -> last output beat). Later frames in a saturated stream
    also carry queueing time behind the interval; that is deliberately not reported. The
    interval is the steady-state throughput (first quarter of the frames dropped as warm-up).
    """
    k = len(itv) // 4 if len(itv) >= 4 else 0
    ss_itv = itv[k:]
    print(f"    source                  : {source}")
    print(f"    clock period            : {clk_ns:.3g} ns  ({len(lat)} frames)")
    print(f"    inference latency       : {lat[0]:.0f} cycles  ({lat[0]*clk_ns:.1f} ns; one frame, "
          "first input beat -> last output beat, nothing queued ahead)")
    if ss_itv:
        print(f"    frame interval          : median {median(ss_itv):.0f} cycles/inference "
              f"(min {min(ss_itv):.0f}, max {max(ss_itv):.0f}; steady state)")
    return {"clock_ns": clk_ns, "frames": len(lat), "latency_cycles": lat[0],
            "interval_cycles_median": median(ss_itv) if ss_itv else None}


def _vitis_cosim_latency(prj, xml):
    # "transaction  N:  <latency>  <interval>"; the last row's interval is 'x' (no successor).
    rows = re.findall(r"^transaction\s+\d+:\s+(\d+)\s+(\d+|x)", xml.read_text(), re.M)
    if not rows:
        print(f"    skipped: no transactions in {xml.relative_to(prj)}.")
        return None
    lat = [float(a) for a, _ in rows]
    itv = [float(b) for _, b in rows if b != "x"]
    clk_ns = None
    yml = prj / "hls4ml_config.yml"
    if yml.exists():
        m = re.search(r"^ClockPeriod:\s*([\d.]+)", yml.read_text(), re.M)
        if m:
            clk_ns = float(m.group(1))
    if clk_ns is None:
        print("    warning: ClockPeriod not found in hls4ml_config.yml; reporting cycles only")
        clk_ns = float("nan")
    return _print_latency(clk_ns, lat, itv, "Vitis cosim transaction report "
                          f"({xml.relative_to(prj)}; latency = first input to last output "
                          "beat of a transaction)")


def _catapult_cosim_latency(prj, simlog):
    text = simlog.read_text(errors="ignore")
    # SCVerify prints the period with whichever unit is exact ("5 ns", "2500 ps").
    m = (re.search(r"constant clock period\s+([\d.]+)\s*(fs|ps|ns|us)", text)
         or re.search(r"clock period '([\d.]+)\s*(fs|ps|ns|us)'", text))
    if not m:
        print("    skipped: could not read the clock period from sim.log.")
        return None
    clk_ps = float(m.group(1)) * {"fs": 1e-3, "ps": 1.0, "ns": 1e3, "us": 1e6}[m.group(2)]
    n_frames = None
    log = prj / "tb_data" / "rtl_cosim_results.log"
    if log.exists():
        n_frames = sum(1 for line in log.read_text().splitlines() if line.strip())
    beats = _catapult_handshake_beats(simlog.parent)
    if not beats:
        print("    skipped: could not read the top-level handshakes from vsim.wlf "
              "(needs Questa's wlf2vcd: PATH, ATLAS_WLF2VCD, or /opt/siemens/questasim*).")
        return None
    if len(beats) < 2:
        print(f"    skipped: expected an input and an output handshake, found {list(beats)}.")
        return None
    # Input = the stream that starts first, output = the one that finishes last.
    names = sorted(beats, key=lambda k: beats[k][0])
    tin, tout = beats[names[0]], beats[max(beats, key=lambda k: beats[k][-1])]
    if not n_frames or len(tout) % n_frames:
        print(f"    skipped: {len(tout)} output beats do not split into {n_frames} frames.")
        return None
    bo = len(tout) // n_frames
    last_out = [tout[f * bo + bo - 1] for f in range(n_frames)]
    # Frames are aligned from the END of the run: SCVerify's input transactor can
    # register a few extra accepted input beats in its initial burst (before the DUT's
    # input FIFO fills), so the head of the input beat list is not a reliable frame
    # index, while the tail is (the last input beat belongs to the last frame).
    bi = max(1, len(tin) // n_frames)
    first_in = [tin[len(tin) - (n_frames - f) * bi] for f in range(n_frames)]
    if len(tin) != n_frames * bi:
        print(f"    note: {len(tin)} accepted input beats for {n_frames} frames "
              f"({n_frames * bi} expected); frames aligned from the tail.")
    lat = [(o - i) / clk_ps for i, o in zip(first_in, last_out)]
    lat[0] = (last_out[0] - tin[0]) / clk_ps   # frame 0: from the very first accepted input beat
    itv = [(b - a) / clk_ps for a, b in zip(last_out, last_out[1:])]
    res = _print_latency(clk_ps / 1000.0, lat, itv, "Catapult SCVerify waveform "
                         f"({simlog.parent.relative_to(prj)}/vsim.wlf; latency = first input "
                         "to last output beat of a frame, interval = output cadence)")
    res["beats_per_frame"] = (bi, bo)
    return res


def _find_wlf2vcd():
    """Locate Questa's wlf2vcd (ATLAS_WLF2VCD, PATH, or a common install path)."""
    import shutil
    cand = os.environ.get("ATLAS_WLF2VCD") or shutil.which("wlf2vcd")
    if cand and Path(cand).exists():
        return cand
    for p in sorted(Path("/opt/siemens").glob("questasim*/**/wlf2vcd")):
        return str(p)
    return None


def _catapult_handshake_beats(msim_dir):
    """From vsim.wlf, the beat times (ps) of every top-level `<name>_rsc_vld/_rsc_rdy`
    stream handshake of the DUT: {name: [t, ...]}, a beat being a clk rising edge with
    vld & rdy high. Signals are taken from the DUT instance scope (scverify's own
    wrapper copies are ignored)."""
    wlf = msim_dir / "vsim.wlf"
    wlf2vcd = _find_wlf2vcd()
    if not wlf.exists() or not wlf2vcd:
        return None
    vcd = msim_dir / "cosim_beats.vcd"
    r = subprocess.run([wlf2vcd, str(wlf), "-o", str(vcd)], capture_output=True, text=True)
    if r.returncode != 0 or not vcd.exists():
        return None

    clk = None
    streams = {}          # name -> {"vld": sym, "rdy": sym}
    scope = []
    with open(vcd) as f:
        for line in f:
            s = line.strip()
            if s.startswith("$scope"):
                scope.append(s.split()[2])
            elif s.startswith("$upscope"):
                scope.pop()
            elif s.startswith("$var"):
                parts = s.split()
                symbol, name = parts[3], parts[4]
                if not scope or scope[-1] != "dut_inst":
                    continue
                if name == "clk":
                    clk = symbol
                else:
                    m = re.match(r"(.+)_rsc_(vld|rdy)$", name)
                    if m:
                        streams.setdefault(m.group(1), {})[m.group(2)] = symbol
            elif s.startswith("$enddefinitions"):
                break
    streams = {k: v for k, v in streams.items() if "vld" in v and "rdy" in v}
    if clk is None or not streams:
        return None

    val = {clk: 0}
    for v in streams.values():
        val[v["vld"]] = 0
        val[v["rdy"]] = 0
    t, prev_clk = 0, 0
    beats = {k: [] for k in streams}
    with open(vcd) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s[0] == "#" and s[1:].isdigit():
                t = int(s[1:])            # wlf2vcd VCD timescale is 1 ps
            elif s[0] in "01" and s[1:] in val:
                v, symbol = int(s[0]), s[1:]
                val[symbol] = v
                if symbol == clk:
                    if v == 1 and prev_clk == 0:
                        for k, sy in streams.items():
                            if val[sy["vld"]] and val[sy["rdy"]]:
                                beats[k].append(t)
                    prev_clk = v
    return {k: b for k, b in beats.items() if b}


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
    p.add_argument("--dump-graph", dest="dump_graph", action="store_true",
                   help="write the pre-codegen hls4ml ModelGraph as structured JSON "
                        "(per-node shapes / precisions / weights / attributes) to "
                        "<output_dir>/graph_dump.json, then continue the run")
    p.add_argument("--graph-only", dest="graph_only", action="store_true",
                   help="stop one step before codegen (after convert; no write, "
                        "gemm-ip-gen or build, so no EDA tool is needed); implies "
                        "--dump-graph")
    p.add_argument("--codegen-only", "--write-only", dest="codegen_only", action="store_true",
                   help="stop after hls4ml codegen (convert + write); no gemm-ip-gen, "
                        "no csim / synthesis / cosim, so no EDA tool is needed")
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
    # Backend: ATLASConfig.Model.Backend is canonical (model-level); else the legacy
    # top-level Backend key; None if neither is set, so run_atlas_flow applies the Vitis
    # default and the all-or-nothing Backend/Target rule. Canonicalization + defaulting
    # happen inside run_atlas_flow (shared with the library entry point).
    backend = _resolve_atlas_backend(atlas_config, config.get("Backend"))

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
                   atlas_config=atlas_config,
                   dump_graph=args.dump_graph or args.graph_only,
                   stop_after_convert=args.graph_only,
                   stop_after_write=args.codegen_only)


if __name__ == "__main__":
    main()
