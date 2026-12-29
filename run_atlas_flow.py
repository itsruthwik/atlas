#!/usr/bin/env python3
"""Run a model end-to-end through the ATLAS GEMM-IP flow (hls4ml + gemm-ip-gen).

Library: `run_atlas_flow(...)`. CLI: `--config <hls4ml_config>`.
See docs/run_atlas_flow.md for the full flow and the ATLASConfig contract.
"""

import argparse
import contextlib
import json
import os
import re
import subprocess
import shutil
import sys
from pathlib import Path
from statistics import median

# Quiet TF import banners; must precede TF/hls4ml import. setdefault: export
# CUDA_VISIBLE_DEVICES to use a real GPU.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

WORKSPACE = Path(__file__).resolve().parent


def _quiet_c_stderr():
    """Redirect raw fd 2 to a log so TF's C++ import banners (written before absl's
    logger/env log-levels apply) skip the console. sys.stderr stays bound to the real
    console. Override path via ATLAS_TF_LOG."""
    log_path = Path(os.environ.get("ATLAS_TF_LOG", WORKSPACE / "temp_space" / "tf_import.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sys.stderr.flush()
    sys.stderr = os.fdopen(os.dup(2), "w")  # stderr -> real console
    log_file = open(log_path, "a")          # kept open for process lifetime
    os.dup2(log_file.fileno(), 2)           # fd 2 -> log


_quiet_c_stderr()


import hls4ml
import hls4ml.converters
import hls4ml.utils


def _validate_atlas_layer_names(atlas_config, layers):
    """Error on ATLASConfig.LayerName keys naming no manifest layer; alias bare Keras
    names (e.g. ``head``) to their ``gemm_head`` manifest form when unambiguous."""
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
    """Resolve gemm-ip-gen Target for a layer: LayerName > Model > bare shorthand >
    `default` (only non-None on the all-defaults path)."""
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
            return atlas_config["Target"]  # bare shorthand
    return default


def _resolve_gemm_knobs(atlas_config, layer_name, target, tool):
    """Pass this layer's ATLASConfig knobs to gemm-ip-gen (Model then LayerName
    override), mapped to *target*'s declared manifest keys. Unknown per-layer knob
    is a hard error; no value validation here (that's the target's job)."""
    if not atlas_config:
        return {}
    _runner_keys = {"Target", "Backend"}  # never a target knob
    knob_defs = _describe_target(target, tool).get("knobs", [])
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
                    continue      # belongs to another layer's target
                valid = ", ".join(sorted(name_to_key)) or "(none)"
                raise SystemExit(
                    f"ATLASConfig '{src}' for layer '{layer_name}' is not a knob of "
                    f"target '{target}'. Valid knobs for '{target}': {valid}.")
            out[name_to_key[src]] = value
    pull(atlas_config.get("Model"), strict=False)  # may target another layer
    by_name = atlas_config.get("LayerName")
    if layer_name and isinstance(by_name, dict):
        pull(by_name.get(layer_name), strict=True)
    # fill declared defaults (no-op for generic)
    for k in knob_defs:
        if "default" in k and k["default"] is not None:
            out.setdefault(k["key"], k["default"])
    return out


def _apply_gemm_activation_fusion(hls_config, atlas_config, default_target=None):
    """Enable FuseGemmActivation strictly for layers targeting nldpe.

    Sets ``HLSConfig.Model.FuseGemmActivation = True`` only when the model-wide
    default target is ``nldpe``. Per-layer overrides in ``ATLASConfig.LayerName``
    set ``FuseGemmActivation`` explicitly (``True`` for ``nldpe``, ``False`` for
    every other target) without clobbering existing user values.
    """
    model_hls_cfg = hls_config.setdefault("Model", {})
    model_target = _resolve_gemm_target(atlas_config, layer_name=None, default=default_target)
    model_atlas_cfg = (atlas_config or {}).get("Model") or {}
    model_kmode = str(model_atlas_cfg.get("KTiledActMode") or "").lower()
    if "FuseGemmActivation" not in model_hls_cfg and str(model_target or "").lower() == "nldpe":
        model_hls_cfg["FuseGemmActivation"] = True
        print("ATLAS: setting HLSConfig.Model.FuseGemmActivation: True "
              "(model default target is nldpe, which fuses direct Gemm -> Activation pairs)")
    if (str(model_target or "").lower() == "nldpe"
            and model_kmode == "digital"
            and "FuseGemmMaxK" not in model_hls_cfg):
        from targets.nldpe.spec import DEFAULT_CROSSBAR_R
        eff_r = int(model_atlas_cfg.get("CrossbarR") or DEFAULT_CROSSBAR_R)
        model_hls_cfg["FuseGemmMaxK"] = eff_r
        print(f"ATLAS: setting HLSConfig.Model.FuseGemmMaxK: {eff_r} "
              "(KTiledActMode='digital' leaves K > R activations unfused for hls4ml)")
    if (str(model_target or "").lower() == "nldpe"
            and "LowerActivationToAcam" in model_atlas_cfg
            and "LowerActivationToAcam" not in model_hls_cfg):
        model_hls_cfg["LowerActivationToAcam"] = bool(model_atlas_cfg["LowerActivationToAcam"])
        print(f"ATLAS: setting HLSConfig.Model.LowerActivationToAcam: "
              f"{model_hls_cfg['LowerActivationToAcam']}")
    if (str(model_target or "").lower() == "nldpe"
            and "LowerSoftmaxToNldpe" in model_atlas_cfg
            and "LowerSoftmaxToNldpe" not in model_hls_cfg):
        model_hls_cfg["LowerSoftmaxToNldpe"] = bool(model_atlas_cfg["LowerSoftmaxToNldpe"])
        print(f"ATLAS: setting HLSConfig.Model.LowerSoftmaxToNldpe: "
              f"{model_hls_cfg['LowerSoftmaxToNldpe']}")
    if (str(model_target or "").lower() == "nldpe"
            and "LowerLayerNormToNldpe" in model_atlas_cfg
            and "LowerLayerNormToNldpe" not in model_hls_cfg):
        model_hls_cfg["LowerLayerNormToNldpe"] = bool(model_atlas_cfg["LowerLayerNormToNldpe"])
        print(f"ATLAS: setting HLSConfig.Model.LowerLayerNormToNldpe: "
              f"{model_hls_cfg['LowerLayerNormToNldpe']}")

    atlas_layers = (atlas_config or {}).get("LayerName") or {}
    if not isinstance(atlas_layers, dict):
        return
    hls_layers = hls_config.setdefault("LayerName", {})
    for lname, lcfg in atlas_layers.items():
        if not isinstance(lcfg, dict):
            continue
        if "LowerActivationToAcam" in lcfg:
            entry = hls_layers.setdefault(lname, {})
            if "LowerActivationToAcam" not in entry:
                entry["LowerActivationToAcam"] = bool(lcfg["LowerActivationToAcam"])
                print(f"ATLAS: setting HLSConfig.LayerName.{lname}.LowerActivationToAcam: "
                      f"{entry['LowerActivationToAcam']}")
        if "LowerSoftmaxToNldpe" in lcfg:
            entry = hls_layers.setdefault(lname, {})
            if "LowerSoftmaxToNldpe" not in entry:
                entry["LowerSoftmaxToNldpe"] = bool(lcfg["LowerSoftmaxToNldpe"])
                print(f"ATLAS: setting HLSConfig.LayerName.{lname}.LowerSoftmaxToNldpe: "
                      f"{entry['LowerSoftmaxToNldpe']}")
        if "LowerLayerNormToNldpe" in lcfg:
            entry = hls_layers.setdefault(lname, {})
            if "LowerLayerNormToNldpe" not in entry:
                entry["LowerLayerNormToNldpe"] = bool(lcfg["LowerLayerNormToNldpe"])
                print(f"ATLAS: setting HLSConfig.LayerName.{lname}.LowerLayerNormToNldpe: "
                      f"{entry['LowerLayerNormToNldpe']}")
        if not lcfg.get("Target"):
            continue
        wants = str(lcfg["Target"]).lower() == "nldpe"
        layer_kmode = str(lcfg.get("KTiledActMode") or model_kmode).lower()
        names = [lname]
        if lname.startswith("gemm_"):
            names.append(lname[len("gemm_"):])
        for n in names:
            entry = hls_layers.setdefault(n, {})
            if "FuseGemmActivation" not in entry:
                entry["FuseGemmActivation"] = wants
                print(f"ATLAS: setting HLSConfig.LayerName.{n}.FuseGemmActivation: {wants} "
                      f"(layer target is {lcfg['Target']})")
            if wants and layer_kmode == "digital" and "FuseGemmMaxK" not in entry:
                from targets.nldpe.spec import DEFAULT_CROSSBAR_R
                eff_r = int(lcfg.get("CrossbarR") or model_atlas_cfg.get("CrossbarR") or DEFAULT_CROSSBAR_R)
                entry["FuseGemmMaxK"] = eff_r
                print(f"ATLAS: setting HLSConfig.LayerName.{n}.FuseGemmMaxK: {eff_r} "
                      "(KTiledActMode='digital' leaves K > R activations unfused for hls4ml)")


def _needs_dataflow_pipeline(hls_config, atlas_config, backend, default_target=None):
    """True if any GEMM layer resolves to Target generic under tool "vitis" (needs
    DATAFLOW; hls4ml's auto PipelineStyle only sets it for Strategy 'resource')."""
    if not hls_config:
        return False
    tool = _BACKEND_TOOL.get(str(backend).lower())
    if tool != "vitis":
        return False
    model_gemm = str(hls_config.get("Model", {}).get("Strategy", "")).lower() == "gemm"
    by_type = hls_config.get("LayerType") or {}
    layer_type_gemm = any(isinstance(c, dict) and str(c.get("Strategy", "")).lower() == "gemm"
                          for c in by_type.values())
    by_name = hls_config.get("LayerName") or {}
    # Model/LayerType GEMM both use the model-default Target -> one (None) checkpoint.
    checkpoints = [None] if (model_gemm or layer_type_gemm) else []
    checkpoints += [n for n, c in by_name.items()
                    if isinstance(c, dict) and str(c.get("Strategy", "")).lower() == "gemm"]
    for name in checkpoints:
        target = _resolve_gemm_target(atlas_config, layer_name=name, default=default_target)
        if target == "generic":
            return True
    return False


def _resolve_atlas_backend(atlas_config, fallback):
    """Run backend: ATLASConfig.Model.Backend, else legacy top-level `fallback`."""
    if atlas_config:
        model = atlas_config.get("Model")
        if isinstance(model, dict) and model.get("Backend"):
            return model["Backend"]
    return fallback


# hls4ml backend -> required gemm-ip-gen tool (not target-specific; targets are opaque).
_BACKEND_TOOL = {"catapult": "catapult", "vitis": "vitis", "vivado": "vitis"}

# All-defaults fallback (no Backend, no Target anywhere): Vitis+generic. Specifying
# exactly one of Backend/Target is a hard error (see _run_atlas_flow).
_DEFAULT_BACKEND = "Vitis"
_DEFAULT_TARGET = "generic"


def _describe_target(target, tool=None, _cache={}):
    """Query gemm-ip-gen for a (target, tool)'s capability metadata. Raises SystemExit
    if unknown/unsupported."""
    key = (target, tool)
    if key in _cache:
        return _cache[key]
    cmd = [sys.executable, "-m", "gemm_ip", "--describe", target]
    if tool is not None:
        cmd += ["--tool", tool]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write((r.stderr or r.stdout)[-2000:] + "\n")
        raise SystemExit(f"unknown or unsupported gemm-ip-gen (target, tool) "
                         f"'{target}', '{tool}'")
    import json
    meta = json.loads(r.stdout.strip().splitlines()[-1])
    _cache[key] = meta
    return meta



# Vitis's depth-2 dataflow start-token FIFO caps in-flight frames at 2; deepen past
# the core's fill latency so frames flow at the IP's own rate.
_VITIS_START_FIFO_DEPTH = 8


def _deepen_vitis_start_fifos(build_tcl):
    """Insert `config_dataflow -start_fifo_depth` into *build_tcl* (idempotent)."""
    text = build_tcl.read_text()
    if "-start_fifo_depth" in text:
        return
    anchor = "config_schedule -enable_dsp_full_reg=false\n"
    if anchor not in text:
        print("    [flow] build_prj.tcl anchor for config_dataflow not found; start FIFO depth left at default")
        return
    text = text.replace(anchor, anchor + f"config_dataflow -start_fifo_depth {_VITIS_START_FIFO_DEPTH}\n", 1)
    build_tcl.write_text(text)
    print(f"    [flow] build_prj.tcl: config_dataflow -start_fifo_depth {_VITIS_START_FIFO_DEPTH}")


def _merge_compile_definitions(current, incoming, source="package"):
    """Merge package compile-definition maps.

    Identical values are compatible. AP_INT_MAX_W is a capacity requirement, so
    mixed packages take the largest value; other conflicting definitions are an
    integration error rather than an order-dependent choice.
    """
    merged = dict(current or {})
    for name, value in (incoming or {}).items():
        if name not in merged:
            merged[name] = value
        elif name == "AP_INT_MAX_W":
            try:
                merged[name] = max(int(merged[name]), int(value))
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"invalid AP_INT_MAX_W from {source}: {value!r}") from exc
        elif merged[name] != value:
            raise SystemExit(
                f"conflicting package compile definition {name}: "
                f"{merged[name]!r} vs {value!r} from {source}")
    return merged


_COMPILE_DEFINITION_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_COMPILE_DEFINITION_VALUE = re.compile(r"^[A-Za-z0-9_+./:-]+$")


def _compile_definition_flag(name, value):
    if not _COMPILE_DEFINITION_NAME.fullmatch(str(name)):
        raise SystemExit(f"invalid package compile-definition name: {name!r}")
    if value is None:
        return f"-D{name}"
    if isinstance(value, bool):
        value = int(value)
    rendered = str(value)
    if not _COMPILE_DEFINITION_VALUE.fullmatch(rendered):
        raise SystemExit(f"invalid value for package compile definition {name}: {value!r}")
    return f"-D{name}={rendered}"


def _apply_package_compile_definitions(build_tcl, pkg):
    """Apply package-declared definitions to hls4ml's Vitis design cflags."""
    import json
    manifest_path = Path(pkg) / "integration_manifest.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text())
    definitions = manifest.get("compile_definitions") or {}
    if not definitions:
        return
    if not isinstance(definitions, dict):
        raise SystemExit("package compile_definitions must be a JSON object")
    flags = [_compile_definition_flag(name, value) for name, value in sorted(definitions.items())]

    build_tcl = Path(build_tcl)
    text = build_tcl.read_text()
    lines = text.splitlines(keepends=True)
    assignment = None
    for index, line in enumerate(lines):
        if 'set _gemm_cflags "' in line and "-DGEMM_IP_HEADER" in line:
            assignment = index
            break
    if assignment is None:
        raise SystemExit(
            "package declares compile definitions but build_prj.tcl has no GEMM design-cflags anchor")
    missing = [flag for flag in flags if flag not in lines[assignment]]
    if missing:
        lines[assignment] = lines[assignment].replace(
            " -I$_gemm_pkg_dir", " " + " ".join(missing) + " -I$_gemm_pkg_dir", 1)
        build_tcl.write_text("".join(lines))
        print(f"    [flow] build_prj.tcl: package compile definitions {' '.join(missing)}")


def _generate_gemm_packages(gemm_config_path, pkg, atlas_config, backend, default_target=None):
    """Generate gemm-ip-gen IP package(s) for a GEMM design: one target for the whole
    design -> single call fills `pkg`; multiple targets (same tool) -> partition the
    manifest per target under `pkg/<target>/` and merge."""
    import json
    manifest = json.loads(Path(gemm_config_path).read_text())
    layers = [k for k in manifest if isinstance(manifest[k], dict)]

    _validate_atlas_layer_names(atlas_config, layers)

    want_tool = _BACKEND_TOOL.get(str(backend).lower())
    if want_tool is None:
        raise SystemExit(f"backend '{backend}' has no known gemm-ip-gen tool mapping.")

    layer_target = {}
    for name in layers:
        t = _resolve_gemm_target(atlas_config, layer_name=name, default=default_target)
        if not t:
            raise SystemExit(
                f"GEMM layer '{name}' has no gemm-ip-gen target. Set "
                "ATLASConfig.Model.Target (and/or ATLASConfig.LayerName."
                f"{name}.Target).")
        layer_target[name] = t
        manifest[name]["target"] = t
        manifest[name]["tool"] = want_tool
        manifest[name].update(
            _resolve_gemm_knobs(atlas_config, layer_name=name, target=t, tool=want_tool))

    distinct = sorted(set(layer_target.values()))

    if len(distinct) == 1:
        # write augmented manifest beside the original so relative weight_file resolves
        # TODO: Ruthwik change this.
        aug_path = Path(gemm_config_path).parent / "gemm_config.atlas.json"
        aug_path.write_text(json.dumps(manifest, indent=2))
        _run_gemm_ip(distinct[0], want_tool, aug_path, pkg)
        print(f"    package ({distinct[0]}, tool={want_tool}) -> {pkg}")
        return

    # per-layer targets: partition manifest, generate per target, merge into `pkg`.
    # Sub-manifests stay beside the original so relative weight_file paths resolve.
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
    # func: distinguishes two-operand (runtime-B, weights_in_core False) IPs from
    # const-weight ones for combine.py's dispatch header.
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
    """Generate `target`'s package (under `tool`) for `config_path`."""
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        [sys.executable, "-m", "gemm_ip", "--target", target, "--tool", tool,
         "--config", str(config_path), "--output_dir", str(out_dir)],
        capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-2000:] + "\n" + r.stderr[-2000:] + "\n")
        raise SystemExit(f"gemm-ip-gen failed for target '{target}' (rc={r.returncode})")
    # surface diagnostics even on success (ReuseFactor legalization / padding warnings)
    for line in (r.stdout + r.stderr).splitlines():
        if line.startswith("WARNING") or "warning" in line.lower():
            print(f"    [gemm-ip-gen/{target}] {line}")


def _merge_gemm_packages(pkg, subdirs, layer_specs):
    """Merge per-target sub-packages (pkg/<target>/) into flat `pkg` (fixed
    $sfd/gemm_pkg build convention). `layer_specs`: ordered [{name, id, target}] for
    the combined dispatch header."""
    import json
    # one combined header (not a naive include-merge: subdir headers share a guard
    # and both define gemm_stream_const_weights, silently dropping the blackbox path)
    sys.path.insert(0, str(WORKSPACE / "gemm-ip-gen" / "src"))
    from gemm_ip.combine import unified_combined_header
    subs = {t: (subdirs[t] / "gemm_ip_combined.h").read_text() for t in subdirs
            if (subdirs[t] / "gemm_ip_combined.h").is_file()}
    (pkg / "gemm_ip_combined.h").write_text(unified_combined_header(layer_specs, subs))
    # targets sharing the hls4ml entry points get their headers rewritten (own guard,
    # entry points renamed <target>__<entry>); write those back
    for t, text in subs.items():
        (subdirs[t] / "gemm_ip_combined.h").write_text(text)
    # union `cores` lists (tool/flow uniform)
    merged = None
    compile_definitions = {}
    for t in sorted(subdirs):
        m = json.loads((subdirs[t] / "integration_manifest.json").read_text())
        compile_definitions = _merge_compile_definitions(
            compile_definitions, m.get("compile_definitions"), source=f"target {t}")
        if merged is None:
            merged = {k: v for k, v in m.items() if k not in {"cores", "compile_definitions"}}
            merged["cores"] = []
        for c in m.get("cores", []):
            c = dict(c)
            if "header" in c:  # keep path valid from pkg root
                c["header"] = f"{t}/{c['header']}"
            merged["cores"].append(c)
    if compile_definitions:
        merged["compile_definitions"] = compile_definitions
    (pkg / "integration_manifest.json").write_text(json.dumps(merged, indent=2) + "\n")
    # source each subdir's tcl, relative to this file so paths hold from any cwd
    for fname in ("gemm_ip_sources.tcl", "catapult_gemm_blackboxes.tcl"):
        present = [t for t in sorted(subdirs) if (subdirs[t] / fname).exists()]
        if not present:
            continue
        lines = ["# merged per-target GEMM IP sources (ATLAS per-layer targets)",
                 "set _gemm_pkg_dir [file dirname [info script]]"]
        lines += [f'source [file join $_gemm_pkg_dir {t} {fname}]' for t in present]
        (pkg / fname).write_text("\n".join(lines) + "\n")


class _Tee:
    """Stdout proxy writing to several streams at once."""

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
    """Tee stdout into `path` as well."""
    f = open(path, "w")
    orig = sys.stdout
    sys.stdout = _Tee(orig, f)
    try:
        yield
    finally:
        sys.stdout = orig
        f.close()


def run_atlas_flow(model, output_dir, *args, fifo_auto=False, **kwargs):
    """Run the ATLAS flow, teeing output to output_dir/atlas_run.log.

    fifo_auto=True sizes every inter-layer FIFO from simulation first (see _run_fifo_auto and
    scripts/fifo_auto.py); the run then uses the measured depths instead of the config's
    InputFifoDepth entries."""
    if fifo_auto:
        return _run_fifo_auto(model, output_dir, *args, **kwargs)
    prj = Path(output_dir).resolve()
    prj.mkdir(parents=True, exist_ok=True)
    with _tee_stdout(prj / "atlas_run.log"):
        return _run_atlas_flow(model, output_dir, *args, **kwargs)


def _with_fifo_depths(hls_config, depths):
    """Copy of hls_config with every InputFifoDepth replaced by `depths` ({layer: {index: depth}})."""
    import copy
    hc = copy.deepcopy(hls_config or {})
    for lc in hc.get("LayerName", {}).values():
        if isinstance(lc, dict):
            lc.pop("InputFifoDepth", None)
    for layer, d in depths.items():
        hc.setdefault("LayerName", {}).setdefault(layer, {})["InputFifoDepth"] = {int(i): int(v) for i, v in d.items()}
    return hc


def _run_fifo_auto(model, output_dir, *args, **kwargs):
    """Size every inter-layer FIFO from simulation, then run the flow with those depths.

    1. Reference in <output_dir>_fifo_ref: the same flow through cosim (no VTR / impl) with every
       inter-layer FIFO at fifo_auto.DEEP and a pacer at the input, so frames enter at the design's
       scheduled interval (read from this build's own schedule between synthesis and cosim; the
       testbench reads it at run time). On Catapult the deep FIFOs are RAM pipes by the depth rule.
    2. Trace it and size each FIFO from its per-frame peak occupancy (scripts/fifo_auto.py); the
       reference is deepened x4 if its depth limited any FIFO.
    3. Run the flow in <output_dir> with those depths. Accepted when it passes its checks, reaches
       the scheduled interval and its batch average is within fifo_auto.TOLERANCE of the reference;
       otherwise rerun with the bounded FIFOs x2, x4, then every FIFO at its reference peak + 1.
    The record goes to results.json ('fifo') and the depths to <output_dir>/fifo_depths.json. A
    design with no inter-layer FIFO, or a run that stops before cosim, runs once, unchanged."""
    import inspect
    sys.path.insert(0, str(WORKSPACE / "scripts"))
    import fifo_auto as fa

    a = inspect.signature(_run_atlas_flow).bind(model, output_dir, *args, **kwargs)
    a.apply_defaults()
    a = dict(a.arguments)
    if not (a["synth"] and a["cosim"]) or a["stop_after_convert"] or a["stop_after_write"]:
        print("[fifo-auto] needs synthesis and cosim; running once with the config's depths")
        return run_atlas_flow(**a)
    prj = Path(output_dir).resolve()
    tool = "catapult" if str(a["backend"]).lower() == "catapult" else "vitis"
    ref = prj.parent / f"{prj.name}_fifo_ref"
    if ref.exists():
        shutil.rmtree(ref)
    run_atlas_flow(**{**a, "output_dir": ref, "stop_after_write": True})
    edges = fa.internal_edges(ref)
    if not edges:
        shutil.rmtree(ref)
        print("[fifo-auto] no inter-layer FIFO, nothing to size")
        return run_atlas_flow(**a)

    paced = {}
    caller_pre_build = a["pre_build"]

    def pre_build(p):
        # the caller's hook first (it may edit the build script), so the reference is built as
        # the sized runs are
        if caller_pre_build:
            caller_pre_build(p)
        paced["on"] = fa.insert_pacer(p, tool)
        if not paced["on"]:
            print("[fifo-auto] reference not paced (needs exactly one input stream)")

    def between(p):
        if paced.get("on"):
            paced["interval"] = fa.schedule_interval(p, tool)
            paced["pace"] = max(1, paced["interval"] - fa.PACE_OVERHEAD[tool])
            fa.write_pace(p, paced["pace"])
            print(f"[fifo-auto] scheduled interval {paced['interval']}: testbench pace {paced['pace']}")

    deep = fa.DEEP
    while True:
        print(f"[fifo-auto] reference with {sum(map(len, edges.values()))} FIFOs at depth {deep}")
        run_atlas_flow(**{**a, "output_dir": ref, "vtr": False, "impl": False,
                          "hls_config": _with_fifo_depths(a["hls_config"], fa.deep_depths(edges, deep)),
                          "pre_build": pre_build, "between_synth_cosim": between})
        ref_cos = json.loads((ref / "results.json").read_text())["cosim"]
        frames, ref_avg = ref_cos["batch_frames"], ref_cos["batch_cycles_per_inference"]
        ref_ival = ref_cos["interval_cycles_median"]
        sized = fa.size(ref, tool, frames, deep=deep)
        print(fa.report(sized))
        short = fa.reference_too_shallow(sized, deep)
        if not short:
            break
        if deep * 4 > fa.DEEP_MAX:
            raise SystemExit(f"[fifo-auto] FAILED: depth {deep} still limits {', '.join(short)}")
        print(f"[fifo-auto] reference depth {deep} limits {', '.join(short)}; rerunning deeper")
        deep *= 4
    if fa.idle(sized):
        print(f"[fifo-auto] warning: FIFOs moving fewer beats than frames (depth {fa.MIN_DEPTH}): "
              f"{', '.join(fa.idle(sized))}")

    attempts = [("sized", sized["depths"]), ("bounded x2", fa.retry_depths(ref, sized, 2)),
                ("bounded x4", fa.retry_depths(ref, sized, 4)), ("reference peaks", fa.retry_depths(ref, sized))]
    rounds, accepted, hls_model = [], None, None
    for tag, depths in attempts:
        try:
            hls_model = run_atlas_flow(**{**a, "hls_config": _with_fifo_depths(a["hls_config"], depths)})
        except SystemExit as e:
            rounds.append(dict(depths=tag, error=str(e)))
            print(f"[fifo-auto] {tag}: run failed ({e}); next")
            continue
        cos = json.loads((prj / "results.json").read_text())["cosim"]
        avg, ival = cos["batch_cycles_per_inference"], cos["interval_cycles_median"]
        rounds.append(dict(depths=tag, batch_avg_cyc=avg, interval_cyc=ival))
        # The sized (unthrottled) run must reach the interval the deep-FIFO reference reached, or the
        # scheduled one if the reference was held to it by the pacer. The schedule alone is not a
        # target: csynth reports a range for kernels whose latency it cannot fix (the pace uses its
        # minimum) and a design may run at the top of it (mha_large Vitis baseline RF 2: 113-125,
        # reference and sized run both at 124).
        target = max(paced.get("interval") or 0, ref_ival)
        if avg <= ref_avg * fa.TOLERANCE and ival <= target:
            accepted = (tag, depths)
            break
        print(f"[fifo-auto] {tag}: batch average {avg} (reference {ref_avg}), interval {ival} "
              f"(target {target}: scheduled {paced.get('interval')}, reference {ref_ival}): too slow; next")
    record = dict(deep=deep, ref_batch_avg_cyc=ref_avg, ref_interval_cyc=ref_ival, paced=paced, idle=fa.idle(sized), rounds=rounds,
                  accepted=accepted and accepted[0], fifos=sized["fifos"], unmapped=sized["unmapped"],
                  reference=str(ref))
    if accepted:
        (prj / "fifo_depths.json").write_text(json.dumps(accepted[1], indent=1) + "\n")
        record["depths"] = accepted[1]
    if (prj / "results.json").exists():
        update_results(prj, fifo=record)
    if not accepted:
        raise SystemExit(f"[fifo-auto] FAILED: no depth set matched the reference batch average {ref_avg}")
    print(f"[fifo-auto] accepted {accepted[0]} depths; batch average {rounds[-1]['batch_avg_cyc']} vs "
          f"reference {ref_avg}; depths in {prj / 'fifo_depths.json'}")
    return hls_model


def _convert_from_keras_files(keras_json, keras_h5, hls_config, output_dir, backend,
                              io_type, input_data_tb, output_data_tb, part=None):
    """Convert from KerasJson(+KerasH5) via hls4ml's own reader; no live model
    needed, so ATLAS-custom layers work without Keras custom_object registration."""
    from hls4ml.converters import create_config, _check_model_config, _check_hls_config
    from hls4ml.converters.keras_v2_to_hls import keras_v2_to_hls

    config = create_config(output_dir=output_dir, project_name="myproject",
                           backend=backend, io_type=io_type)
    if part:
        config["Part"] = part   # override default FPGA part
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
                   bit_exact=None, clock_period=None, frontend="keras",
                   pre_build=None, between_synth_cosim=None):
    """Run one design through hls4ml + gemm-ip-gen + the backend build.

    ``frontend="keras"`` preserves the original API: provide either a live model or
    ``keras_json``/``keras_h5``. For a live QONNX model, pass ``frontend="qonnx"``.
    hls_config None -> generated with Strategy: GEMM model-wide (needs a live model).
    bit_exact=False makes an explicit HLSConfig accum override in `hls_config` stick
    (hls4ml's bit_exact pass otherwise overwrites accum_t from quantizers).
    Returns the built hls_model. Every run that reaches codegen writes
    ``<output_dir>/results.json`` (see ``_write_results``); a run that crashes leaves none.
    """
    if frontend not in {"keras", "qonnx"}:
        raise ValueError(f"unsupported frontend {frontend!r}; expected 'keras' or 'qonnx'")
    if frontend == "qonnx":
        if model is None:
            raise ValueError("frontend='qonnx' requires a live QONNX model")
        if keras_json or keras_h5:
            raise ValueError("frontend='qonnx' cannot be combined with KerasJson/KerasH5")

    prj = Path(output_dir).resolve()
    pkg = prj / "gemm_pkg"
    (prj / "results.json").unlink(missing_ok=True)   # a crashed run must not leave an old one

    # neither Backend nor Target -> Vitis+generic default; exactly one -> hard error
    # below (once we know it's a GEMM design); both -> honored as-is.
    backend_specified = backend is not None
    # any GEMM Target named anywhere (Model, bare shorthand, or LayerName)?
    _model = atlas_config.get("Model") if atlas_config else None
    _by_name = atlas_config.get("LayerName") if atlas_config else None
    target_specified = bool(
        (isinstance(_model, dict) and _model.get("Target"))
        or (atlas_config and atlas_config.get("Target"))
        or (isinstance(_by_name, dict)
            and any(isinstance(lc, dict) and lc.get("Target") for lc in _by_name.values())))
    backend = backend if backend_specified else _DEFAULT_BACKEND
    default_target = _DEFAULT_TARGET if not (backend_specified or target_specified) else None

    if hls_config is None:
        if frontend == "qonnx":
            hls_config = hls4ml.utils.config_from_onnx_model(
                model, backend=backend, granularity="name")
        else:
            hls_config = hls4ml.utils.config_from_keras_model(
                model, backend=backend, granularity="name")
        hls_config.setdefault("Model", {})["Strategy"] = "GEMM"

    # generic-target GEMM under Vitis needs top-level DATAFLOW (see _needs_dataflow_pipeline).
    # Never override an explicit user PipelineStyle.
    model_hls_cfg = hls_config.setdefault("Model", {})
    if "PipelineStyle" not in model_hls_cfg and _needs_dataflow_pipeline(hls_config, atlas_config, backend, default_target):
        model_hls_cfg["PipelineStyle"] = "dataflow"
        print("ATLAS: setting HLSConfig.Model.PipelineStyle: dataflow "
              "(a GEMM layer resolves to Target generic under tool vitis, whose "
              "resource-only kernel needs the top-level DATAFLOW pragma to avoid "
              "being flattened by a function-level PIPELINE pragma)")
    _apply_gemm_activation_fusion(hls_config, atlas_config, default_target)

    print(f"=== [1/3] hls4ml convert + write ({backend}, {io_type}) -> {prj} ===")
    # firmware doesn't depend on the GEMM IP; package pulled in at build time via
    # the fixed $sfd/gemm_pkg convention in build_prj.tcl
    if frontend == "qonnx":
        convert_kwargs = {}
        if bit_exact is not None:
            convert_kwargs["bit_exact"] = bit_exact
        if clock_period is not None:
            convert_kwargs["clock_period"] = clock_period
        hls_model = hls4ml.converters.convert_from_onnx_model(
            model, hls_config=hls_config, output_dir=str(prj), backend=backend, io_type=io_type,
            input_data_tb=input_data_tb, output_data_tb=output_data_tb, part=part, **convert_kwargs)
    elif model is not None:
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

    # ModelGraph is fully lowered but nothing emitted yet ("one step before codegen").
    # Optionally dump it as structured JSON (per-node shapes/precisions/weights/
    # attributes, strings kept whole) for manual debug.
    if dump_graph:
        import json
        nodes = describe_graph(hls_model, print_table=False)
        dump_path = prj / "graph_dump.json"
        dump_path.write_text(json.dumps(nodes, indent=2, default=str))
        print(f"=== graph dump -> {dump_path} ({len(nodes)} nodes) ===")

    # stop_after_convert: hand back the pre-codegen graph without emitting anything
    # (no write(), gemm-ip-gen, or build) -- no EDA tool needed.
    if stop_after_convert:
        print("=== stop_after_convert: returning the pre-codegen ModelGraph ===")
        return hls_model

    hls_model.write()  # emits firmware C++ + weights + gemm_config.json + build_prj.tcl

    # codegen is the deliverable -- nothing downstream runs, no EDA tool needed
    if stop_after_write:
        print(f"=== stop_after_write: HLS code generated -> {prj} ===")
        _write_results(prj, {"stage": "codegen", "backend": backend, "clock_ns": clock_period})
        return hls_model

    # gemm_config.json exists only for Strategy: GEMM; soft-logic baselines skip it.
    gemm_config = prj / "gemm_config.json"
    if gemm_config.exists():
        # all-or-nothing enforced only once we know it's a GEMM design (soft-logic
        # designs may set Backend with no Target)
        if backend_specified != target_specified:
            given, missing = (("Backend", "Target (ATLASConfig)") if backend_specified
                              else ("Target (ATLASConfig)", "Backend"))
            raise SystemExit(
                f"ATLAS: {given} was specified but {missing} was not. For a GEMM design "
                f"both are required together — or specify neither to use the defaults "
                f"(Backend {_DEFAULT_BACKEND} + Target {_DEFAULT_TARGET}).")
        print("=== [2/3] gemm-ip-gen: generate the IP package(s) -> $sfd/gemm_pkg ===")
        _generate_gemm_packages(gemm_config, pkg, atlas_config, backend, default_target)
        if _BACKEND_TOOL.get(str(backend).lower()) == "vitis":
            _apply_package_compile_definitions(prj / "build_prj.tcl", pkg)
        if backend == "Vitis":
            _deepen_vitis_start_fifos(prj / "build_prj.tcl")
    else:
        print("=== [2/3] no gemm_config.json (soft-logic mapping) -> skip gemm-ip-gen ===")

    if synth or cosim:
        for manifest_path in (
            prj / "gemm_pkg" / "integration_manifest.json",
            prj / "gemm_pkg" / "nldpe" / "integration_manifest.json",
        ):
            if manifest_path.is_file():
                try:
                    mdata = json.loads(manifest_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if mdata.get("package_format") == "single_top_catapult_nldpe_behavioral":
                    raise SystemExit(
                        "ATLAS: target 'nldpe' KTiledActMode='digital' is csim-only "
                        "(no synthesizable RTL core); switch to KTiledActMode='acam' "
                        "or run with synth=False, cosim=False."
                    )

    print(f"=== [3/3] {backend} build (csim={csim} synth={synth} cosim={cosim}) ===")
    # clean stale project/results so [verify] can't pass on old data (Catapult's
    # reset opens a new solution dir rather than clearing the old one)
    for stale in (prj / "myproject_prj", prj / "myproject_prj.ccs", prj / "vtr",
                  prj / "catapult.log", prj / "tb_data" / "csim_results.log",
                  prj / "tb_data" / "rtl_cosim_results.log"):
        if not stale.exists():
            continue
        print(f"    removing stale {stale.relative_to(prj)} from a previous run")
        shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
    # reset=True: without it Vitis appends to logs across runs, hiding stale ERROR/II
    # lines from [verify]'s grep
    if pre_build:
        pre_build(prj)
    try:
        if between_synth_cosim and synth and cosim:
            # Synthesis, then the caller's hook (it may read the schedule and leave files for the
            # testbench), then cosim on the same synthesized project.
            hls_model.build(reset=True, csim=csim, synth=True, cosim=False)
            between_synth_cosim(prj)
            if backend == "Catapult":
                _catapult_cosim_only(prj)   # its build script always opens a new solution
            else:
                hls_model.build(reset=False, csim=False, synth=False, cosim=True)
        else:
            hls_model.build(reset=True, csim=csim, synth=synth, cosim=cosim)
    except FileNotFoundError as e:
        # Catapult build() always parses a synthesis report, which doesn't exist when
        # synth is skipped; tolerate only that case.
        if synth:
            raise
        print(f"    (csim-only: no synthesis report to parse -- {e})")

    verify_failures = []
    results = {"stage": "build", "backend": backend, "clock_ns": clock_period,
               "ran": {"csim": csim, "synth": synth, "cosim": cosim, "vtr": vtr, "impl": impl},
               "cosim": None, "qor": None, "vtr": None, "impl": None}
    if cosim:
        results["cosim"] = _report_cosim_latency(prj)
        if not _verify_cosim_verdict(prj):
            verify_failures.append("RTL cosim did not pass (tool verdict)")
        if not _verify_cosim_vs_csim(prj):
            verify_failures.append("cosim-vs-csim mismatch")
    if synth:
        if not _verify_csynth_log(prj):
            # II violation = throughput relaxation, not correctness failure (cosim
            # above covers correctness); report, don't fail.
            print("    [verify] WARNING: II violation(s) in csynth log (tool relaxed the II; "
                  "see the measured frame interval)")
        if backend == "Catapult" and not _verify_no_rom_replication(prj):
            verify_failures.append("ROM/RAM library component replicated (see rtl.rpt)")
        results["qor"] = _report_qor(prj)

    if impl:
        results["impl"] = _run_vivado_impl(prj, part, hls_config)

    if vtr:
        results["vtr"] = _run_vtr(prj, synth)

    print(f"=== DONE: {prj} ===")
    results["verify_failures"] = verify_failures
    _write_results(prj, results)
    if verify_failures:
        raise SystemExit(
            f"[verify] FAILED: {'; '.join(verify_failures)} -- see the "
            f"[verify] sections above in {prj/'atlas_run.log'}")
    return hls_model


_SIMPLE_ATTR = (int, float, str, bool, type(None))


def _write_results(prj, results):
    """<prj>/results.json: the run's measured results, for scripts that sweep or tabulate runs
    (the log only prints them). Keys: stage ('codegen' | 'build'), backend, clock_ns, and for a
    build: ran (the steps requested), cosim (latency/interval/batch cycles), qor (csynth rows),
    vtr (VPR usage + Fmax), impl (Vivado WNS/WHS/Fmax + utilization), verify_failures. A step
    that did not run or was skipped is None. Callers may add their own keys (e.g. a golden-model
    verdict) with ``update_results``."""
    (Path(prj) / "results.json").write_text(json.dumps(results, indent=1, default=str) + "\n")


def update_results(prj, **kv):
    """Merge keys into an existing <prj>/results.json."""
    f = Path(prj) / "results.json"
    _write_results(prj, {**json.loads(f.read_text()), **kv})


def describe_graph(hls_model, print_table=True, stream=None):
    """Summarize a pre-codegen ModelGraph. Returns per-node dicts (index, name, class,
    inputs, output, weights, attrs); prints a table if print_table is set."""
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

    def _fmt(v):  # truncate for table display only; full value stays in returned dict
        s = str(v).replace("\n", " ")
        return s if len(s) <= 50 else s[:47] + "..."

    def _attrs(layer):  # scalar attrs only; variable/weight/type objects handled elsewhere
        out = {}
        for k, v in layer.attributes.items():
            if isinstance(v, _SIMPLE_ATTR):
                out[k] = v
            elif isinstance(v, (list, tuple)) and all(isinstance(e, _SIMPLE_ATTR) for e in v):
                out[k] = list(v)
        return out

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
            "attrs": _attrs(layer),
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
    """Full Vivado synth+place+route on the exported RTL, reporting real Fmax and
    routed utilization (out-of-context: no pinout, just fabric timing/resources).
    Skips cleanly if vivado or a license is unavailable."""
    import shutil
    prj = Path(prj)
    rtl = prj / "myproject_prj" / "solution1" / "syn" / "verilog"
    print("=== [Vivado impl] synth + place + route (real Fmax / routed resources) ===")
    if not rtl.is_dir():
        print(f"    skipped: no synthesized RTL at {rtl} (run with synthesis)."); return None
    if shutil.which("vivado") is None:
        print("    skipped: vivado not on PATH (source the Vivado settings)."); return None
    part = part or "xcve2802-vsvh1760-2MP-e-S"
    period = 5.0
    try:  # match the HLS clock's ClockPeriod (ns)
        m = re.search(r"^ClockPeriod:\s*([\d.]+)", (prj / "hls4ml_config.yml").read_text(), re.M)
        period = float(m.group(1)) if m else float((hls_config or {}).get("ClockPeriod", 5.0))
    except (OSError, TypeError, ValueError):
        pass
    impl_dir = prj / "impl"
    impl_dir.mkdir(exist_ok=True)
    tcl = impl_dir / "impl.tcl"
    # retry with flatten_hierarchy 'none' if 'rebuilt' trips DRC DSPS-13 (broken DSP
    # cascade inference on Vitis conv2d adder chains)
    for flatten in ("rebuilt", "none"):
        tcl.write_text(_VIVADO_IMPL_TCL.format(part=part, period=period, flatten=flatten))
        r = subprocess.run(
            # -tclargs must be LAST -- everything after it is an arg to the tcl script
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
        # match the executed value, not Vivado's echo of the puts command itself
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
        return None
    util = (impl_dir / "impl_util.rpt").read_text(errors="ignore")

    def _util(row):
        m = re.search(rf"^\|\s*{row}\s*\|\s*([\d.]+)", util, re.M)
        return float(m.group(1)) if m else None
    res = {"wns_ns": float(line["IMPL_WNS"]) if "IMPL_WNS" in line else None,
           "whs_ns": float(line["IMPL_WHS"]) if "IMPL_WHS" in line else None,
           "fmax_mhz": float(line["IMPL_FMAX"]), "period_ns": period, "part": part,
           "slice": _util("SLICE"), "lut": _util("CLB LUTs"), "ff": _util("CLB Registers"),
           "dsp": _util("DSP Slices") or _util("DSPs") or 0.0, "bram": _util("Block RAM Tile") or 0.0}
    return res


# OOC synth/place/route + timing/util report. Run from syn/verilog for relative
# $readmemh (FINN memstream weight .dat use absolute paths).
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


def _catapult_cosim_only(prj):
    """SCVerify RTL simulation of an already synthesized Catapult project (reloads the saved
    project; no new solution, no resynthesis)."""
    prj = Path(prj)
    tcl = prj / "cosim_only.tcl"
    tcl.write_text("# Reload the synthesized project and run only the SCVerify RTL simulation.\n"
                   "project load myproject_prj.ccs\n"
                   "flow run /SCVerify/launch_make ./scverify/Verify_rtl_v_msim.mk {} SIMTOOL=msim sim\n")
    exe = shutil.which("catapult") or str(Path(os.environ.get("MGC_HOME", "")) / "bin" / "catapult")
    with open(prj / "cosim_only.log", "w") as log:
        subprocess.run([exe, "-product", "ultra", "-shell", "-f", tcl.name], cwd=prj,
                       stdout=log, stderr=subprocess.STDOUT)


def _verify_cosim_verdict(prj):
    """Read the RTL cosim verdict the tool wrote (not the testbench's): Catapult's
    scverify/rtl_v_msim/sim.log PASSED|FAILED line, or Vitis's `C/RTL co-simulation
    finished: PASS|FAIL` line."""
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
    # vitis-run (2024.x, -nolog): verdict also lands in the cosim report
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
    """Secondary check: csim vs cosim result logs identical line-by-line. Under
    Catapult SCVerify this is just a csim sanity check -- RTL-vs-C verdict comes
    from _verify_cosim_verdict."""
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


# csynth-log grep patterns: (label, regex, severity); "fail" exits non-zero.
_CSYNTH_LOG_PATTERNS = [
    ("Lower bound of II / HLS 200-880 (II violations)",
     re.compile(r"Lower bound of II|HLS 200-880"), "fail"),
    ("HLS 214-273 (INLINE into dataflow)", re.compile(r"HLS 214-273"), "info"),
    ("HLS 214-114/214-169 (non-canonical dataflow statements)",
     re.compile(r"HLS 214-114|HLS 214-169"), "info"),
    ("HLS 200-471 (dataflow form checks)", re.compile(r"HLS 200-471"), "info"),
    ("ERROR", re.compile(r"\bERROR\b"), "info"),
]


# rtl.rpt Bill Of Materials row: '<component>(<params>) <area/delay columns...> <Post Alloc>
# <Post Assign>' (the number of area columns depends on the library).
_BOM_ROW = re.compile(r"^\s*(\w+)\([^)]*\)(?:\s+-?[\d.]+)+\s+(\d+)\s+(\d+)\s*$")
# catapult.log MEM-4 / MEM-10 line: one array mapped to one memory component.
_MEM_MAPPED = re.compile(r"(?:Memory|ROM) Resource '([^']+)' .*mapped to '[\w-]+\.(\w+)'")


def _verify_no_rom_replication(prj):
    """Fail if Catapult instantiated a memory component more often than it mapped arrays to it,
    i.e. replicated one ROM/RAM per parallel read (e.g. 484 copies of one weight ROM) instead of
    sharing it. Instances come from the rtl.rpt Bill Of Materials, arrays from the MEM-4/MEM-10
    lines in catapult.log; only those components are checked, so constant-table lookup operators
    (mgc_rom_N under [Lib: VIRTUAL], built in logic) are not mistaken for memories.
    Returns True iff no mapped component has more instances than arrays."""
    prj = Path(prj)
    print("=== [verify] ROM/RAM replication guard ===")
    report = prj / "myproject_prj" / "myproject.v1" / "rtl.rpt"
    log = prj / "catapult.log"
    if not report.exists() or not log.exists():
        print("    skipped: no rtl.rpt / catapult.log (no Catapult synthesis in this run).")
        return True

    arrays = {}
    for m in _MEM_MAPPED.finditer(log.read_text(errors="ignore")):
        arrays.setdefault(m.group(2), set()).add(m.group(1))
    instances = {}
    for line in report.read_text(errors="ignore").splitlines():
        m = _BOM_ROW.match(line)
        if m and m.group(1) in arrays:
            instances[m.group(1)] = instances.get(m.group(1), 0) + int(m.group(3))

    ok = True
    for comp, n in sorted(instances.items()):
        n_arrays = len(arrays.get(comp, ()))
        status = "ok" if n <= n_arrays else "REPLICATED"
        print(f"    {comp}: {n} instance(s) for {n_arrays} mapped array(s) -- {status}")
        ok &= n <= n_arrays
    if not instances:
        print("    no memory components instantiated.")
    return ok


def _verify_csynth_log(prj):
    """Grep csynth log(s) for issues cosim doesn't surface, esp. II violations.
    Returns True iff no II violation found."""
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


def _qor_field(text, tag):
    m = re.search(rf"<{tag}>([^<]*)</{tag}>", text)
    return m.group(1) if m else None


def _report_qor(prj):
    """Per-IP QoR table (II, latency, LUT, FF, DSP, BRAM_18K) from csynth XML reports,
    for the top design and every GEMM/attention submodule -- catches per-submodule II
    blowups or resource surprises a clean top-level log would hide."""
    def _short_name(xml_path):  # myproject_<name>_csynth.xml -> <name>
        n = xml_path.name[:-len("_csynth.xml")]
        if n.startswith("myproject_"):
            n = n[len("myproject_"):]
        elif n == "myproject":
            n = "myproject (top)"
        for cut in ("_array", "_ap_fixed"):  # strip template-arg suffixes
            idx = n.find(cut)
            if idx != -1:
                n = n[:idx]
        return n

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
    # top-level first, then rest, deduped by short name
    ordered = ([top] if top.exists() else []) + [x for x in xmls if x != top]
    for x in ordered:
        name = _short_name(x)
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
    """Report per-frame latency/interval measured from the real RTL cosim (never
    synthesis estimates), as first input beat -> last output beat of a frame, from the
    top-level handshakes in the waveform. Catapult -> Questa wlf via wlf2vcd; Vitis ->
    the <project>.vcd the cosim dumps (hls4ml Vitis build script)."""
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


BATCH_FRAMES = None   # frames in the back-to-back batch figure; None = every frame of the run (64)


def _print_latency(clk_ns, lat, itv, source, batch=None):
    """lat/itv: per-frame cycle lists. Reports first-frame latency (nothing queued
    ahead), steady-state interval (first quarter of frames dropped as warm-up) and,
    when `batch` = (n, total_cycles) is given, the back-to-back batch figure: first
    input beat of frame 0 -> last output beat of frame n-1, and its per-inference average."""
    k = len(itv) // 4 if len(itv) >= 4 else 0
    ss_itv = itv[k:]
    print(f"    source                  : {source}")
    print(f"    clock period            : {clk_ns:.3g} ns  ({len(lat)} frames)")
    print(f"    inference latency       : {lat[0]:.0f} cycles  ({lat[0]*clk_ns:.1f} ns; one frame, "
          "first input beat -> last output beat, nothing queued ahead)")
    if ss_itv:
        print(f"    frame interval          : median {median(ss_itv):.0f} cycles/inference "
              f"(min {min(ss_itv):.0f}, max {max(ss_itv):.0f}; steady state)")
    if len(lat) > 1:
        ss_lat = lat[k:] if k else lat[1:]
        print(f"    queued-frame latency    : median {median(ss_lat):.0f} cycles "
              f"(min {min(ss_lat):.0f}, max {max(ss_lat):.0f}; frames behind others, input "
              "accepted early by the transactor)")
    res = {"clock_ns": clk_ns, "frames": len(lat), "latency_cycles": lat[0],
           "interval_cycles_median": median(ss_itv) if ss_itv else None}
    if batch:
        n, total = batch
        print(f"    {n}-frame batch          : {total:.0f} cycles total, {total / n:.1f} cycles/inference "
              f"({total * clk_ns / n:.1f} ns; first input beat of frame 0 -> last output beat of "
              f"frame {n - 1}, frames back to back)")
        res["batch_frames"] = n
        res["batch_cycles_total"] = total
        res["batch_cycles_per_inference"] = total / n
    return res


def _vitis_cosim_latency(prj, xml):
    # last row's interval is 'x' (no successor)
    rows = re.findall(r"^transaction\s+\d+:\s+(\d+)\s+(\d+|x)", xml.read_text(), re.M)
    if not rows:
        print(f"    skipped: no transactions in {xml.relative_to(prj)}.")
        return None
    clk_ns = None
    yml = prj / "hls4ml_config.yml"
    if yml.exists():
        m = re.search(r"^ClockPeriod:\s*([\d.]+)", yml.read_text(), re.M)
        if m:
            clk_ns = float(m.group(1))
    if clk_ns is None:
        print("    warning: ClockPeriod not found in hls4ml_config.yml; reporting cycles only")
        clk_ns = float("nan")
    # Vitis' transaction latency starts counting before the first input beat is accepted,
    # so measure first input beat -> last output beat from the waveform like Catapult.
    beats = _vitis_handshake_beats(xml.parent)
    if beats and len(beats) >= 2:
        ts = sorted({t for b in beats.values() for t in b})
        clk_ps = min(b - a for a, b in zip(ts, ts[1:]))
        res = _frame_latency_from_beats(
            beats, len(rows), clk_ps, "Vitis cosim waveform "
            f"({xml.parent.relative_to(prj)}/{xml.name.split('.')[0]}.vcd; latency = first input to last "
            "output beat of a frame, interval = output cadence)")
        if res:
            return res
    print("    note: no top-level AXI-stream handshakes in the cosim VCD; falling back to Vitis' "
          "transaction report, whose latency starts before the first input beat.")
    lat = [float(a) for a, _ in rows]
    itv = [float(b) for _, b in rows if b != "x"]
    return _print_latency(clk_ns, lat, itv, "Vitis cosim transaction report "
                          f"({xml.relative_to(prj)}; Vitis' transaction latency, NOT first "
                          "input to last output beat)")


def _vitis_handshake_beats(sim_dir):
    """Top-level `<name>_TVALID/_TREADY` beat times from the <project>.vcd the hls4ml
    Vitis build script dumps during the cosim (the cosim's own wdb has no reader)."""
    snap = sorted((sim_dir / "xsim.dir").glob("*/xsimk")) if (sim_dir / "xsim.dir").exists() else []
    if not snap:
        return None
    name = snap[0].parent.name
    vcd = sim_dir / f"{name}.vcd"
    if not (vcd.exists() and vcd.stat().st_size > 0):
        print(f"    skipped: cosim wrote no {vcd.name} (hls4ml Vitis build script without the VCD dump?)")
        return None
    return _vcd_handshake_beats(vcd, "AESL_inst_" + name, "ap_clk", r"(.+)_(TVALID|TREADY)$")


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
              "(needs Questa's wlf2vcd on PATH or in ATLAS_WLF2VCD).")
        return None
    return _frame_latency_from_beats(
        beats, n_frames, clk_ps, "Catapult SCVerify waveform "
        f"({simlog.parent.relative_to(prj)}/vsim.wlf; latency = first input "
        "to last output beat of a frame, interval = output cadence)")


def _catapult_handshake_beats(msim_dir):
    """DUT top-level `<name>_rsc_vld/_rsc_rdy` beat times (ps) from vsim.wlf:
    {name: [t, ...]} where a beat is a clk rising edge with vld & rdy high."""
    wlf = msim_dir / "vsim.wlf"
    wlf2vcd = os.environ.get("ATLAS_WLF2VCD") or shutil.which("wlf2vcd")
    if not wlf.exists() or not (wlf2vcd and Path(wlf2vcd).exists()):
        return None
    vcd = msim_dir / "myproject.vcd"
    r = subprocess.run([wlf2vcd, str(wlf), "-o", str(vcd)], capture_output=True, text=True)
    if r.returncode != 0 or not vcd.exists():
        return None

    return _vcd_handshake_beats(vcd, "dut_inst", "clk", r"(.+)_rsc_(vld|rdy)$")


def _vcd_handshake_beats(vcd, dut_scope, clk_name, pattern):
    """{stream: [t, ...]} from a VCD: a beat is a rising edge of `clk_name` with the
    stream's valid and ready both high. `pattern` matches the 1-bit signals directly
    under `dut_scope`; group 1 = stream name, group 2 = which side (vld/rdy or
    TVALID/TREADY)."""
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
                if not scope or scope[-1] != dut_scope:
                    continue
                if name == clk_name:
                    clk = symbol
                else:
                    m = re.match(pattern, name)
                    if m:
                        side = "vld" if m.group(2).lower() in ("vld", "tvalid") else "rdy"
                        streams.setdefault(m.group(1), {})[side] = symbol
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
                t = int(s[1:])            # timescale is 1 ps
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


def _frame_latency_from_beats(beats, n_frames, clk_ps, source):
    """First-input-beat -> last-output-beat latency and output-cadence interval from
    top-level handshake beats. Input = the stream that starts first, output = the one
    that starts last."""
    if not beats or len(beats) < 2:
        print(f"    skipped: expected an input and an output handshake, found {list(beats or [])}.")
        return None
    names = sorted(beats, key=lambda k: beats[k][0])
    tin, tout = beats[names[0]], beats[names[-1]]
    if not n_frames or len(tout) % n_frames:
        print(f"    skipped: {len(tout)} output beats do not split into {n_frames} frames.")
        return None
    bo = len(tout) // n_frames
    last_out = [tout[f * bo + bo - 1] for f in range(n_frames)]
    bi = max(1, len(tin) // n_frames)
    extra = len(tin) - n_frames * bi
    # The transactor may hand-shake a few beats beyond the data (Catapult's ccs_in_wait
    # takes one extra beat at the very end of the run; a transactor could also over-accept
    # at the start). Frames are numbered from the head unless that puts an output before
    # its own input, in which case the surplus beats were at the head and we count from the tail.
    first_in = [tin[f * bi] for f in range(n_frames)]
    if extra and any(o <= i for i, o in zip(first_in, last_out)):
        first_in = [tin[len(tin) - (n_frames - f) * bi] for f in range(n_frames)]
        where = "head"
    else:
        where = "tail"
    if extra:
        print(f"    note: {len(tin)} accepted input beats for {n_frames} frames "
              f"({n_frames * bi} expected); the {extra} surplus beat(s) are at the {where} "
              f"of the run and are ignored.")
    lat = [(o - i) / clk_ps for i, o in zip(first_in, last_out)]
    itv = [(b - a) / clk_ps for a, b in zip(last_out, last_out[1:])]
    nb = n_frames if BATCH_FRAMES is None else min(BATCH_FRAMES, n_frames)
    batch = (nb, (last_out[nb - 1] - tin[0]) / clk_ps)
    res = _print_latency(clk_ps / 1000.0, lat, itv, source, batch=batch)
    res["beats_per_frame"] = (bi, bo)
    return res


def _design_gemm_targets(prj):
    """Distinct gemm-ip-gen targets used by this design's GEMM layers.

    Reads whatever ``_generate_gemm_packages`` left behind: the single
    augmented manifest (``gemm_config.atlas.json``, one target for the whole
    design) or the per-target sub-manifests (``gemm_config.<target>.json``,
    written when layers use different targets). Returns an empty set if
    neither exists (no GEMM layers, or synthesis didn't get that far).
    """
    import json
    aug = prj / "gemm_config.atlas.json"
    if aug.is_file():
        manifest = json.loads(aug.read_text())
        return {v.get("target") for v in manifest.values()
               if isinstance(v, dict) and v.get("target")}
    subs = sorted(prj.glob("gemm_config.*.json"))
    targets = set()
    for sub in subs:
        stem = sub.stem  # "gemm_config.<target>"
        if stem.startswith("gemm_config."):
            targets.add(stem[len("gemm_config."):])
    return targets


# Hard-block gemm-ip-gen targets that each need their own VTR arch (as
# opposed to "generic", which is soft logic and needs none). A design mixing
# two of these can't pick a single arch.
# The cmvu variants (4 x 8, 8 x 8, 16 x 8 blocks) are separate fabrics.
_HARDBLOCK_TARGETS = {"tensor_slice", "cmvu", "cmvu_v2", "cmvu_v3", "sop4", "nldpe"}


def _pick_vtr_arch(prj, run_vtr):
    """Resolve the VTR arch XML for this design from its GEMM target(s).

    Multiple hard-block targets (e.g. cmvu + tensor_slice) in one design is a
    hard error -- there's no single arch that has both hard blocks. A
    hard-block target mixed with "generic" (soft logic) is fine and uses the
    hard-block's arch; no recognized hard-block target falls back to
    run_vtr's own default (today's behavior, unchanged).
    """
    targets = _design_gemm_targets(prj)
    hard = sorted(targets & _HARDBLOCK_TARGETS)
    # Fabrics with more than one hard block, keyed by the set of targets they host.
    mixed = {frozenset({"tensor_slice", "cmvu"}): "ts_cmvu"}
    if len(hard) > 1 and frozenset(hard) in mixed:
        return run_vtr.ARCH_BY_TARGET[mixed[frozenset(hard)]]
    if len(hard) > 1:
        raise SystemExit(
            f"VTR: design '{prj.name}' mixes hard-block GEMM targets {hard}; "
            f"there is no single VTR arch with more than one hard block. Use "
            f"a single hard-block target (plus 'generic' layers, if any) per "
            f"design.")
    if hard:
        if hard[0] == "nldpe":
            for mpath in sorted((prj / "gemm_pkg").glob("**/integration_manifest.json")):
                try:
                    mdata = json.loads(mpath.read_text(encoding="utf-8"))
                    layers = mdata.get("layers") or mdata.get("items") or []
                    if layers:
                        r_val = layers[0].get("R") or layers[0].get("crossbar_r")
                        c_val = layers[0].get("C") or layers[0].get("crossbar_c")
                        if r_val and c_val:
                            size_key = (int(r_val), int(c_val))
                            if size_key in run_vtr.NLDPE_ARCH_BY_SIZE:
                                return run_vtr.NLDPE_ARCH_BY_SIZE[size_key]
                except Exception:
                    pass
        arch = run_vtr.ARCH_BY_TARGET.get(hard[0])
        if arch is None:
            raise SystemExit(
                f"VTR: no arch XML for GEMM target '{hard[0]}' in "
                f"run_vtr.ARCH_BY_TARGET; add that target's fabric first.")
        if hard[0] == "nldpe":
            for mp in (prj / "gemm_pkg" / "nldpe" / "integration_manifest.json",
                       prj / "gemm_pkg" / "integration_manifest.json"):
                if mp.is_file():
                    mdata = json.loads(mp.read_text())
                    for core in mdata.get("cores", []):
                        cr = core.get("R") or 512
                        cc = core.get("C") or 128
                        if (int(cr), int(cc)) != (512, 128):
                            raise SystemExit(
                                f"VTR: nldpe core '{core.get('name')}' uses crossbar {cr}x{cc}, "
                                f"but {Path(arch).name} only supports 512x128.")
                    break
        return arch
    return None  # run_vtr's own default (tensor_slice fabric)


def _vtr_inputs(prj):
    """(Catapult RTL export, extra -include sources) for VTR, or (None, []) without RTL.

    The export is concat_rtl.v, or concat_rtl.sv for cmvu (its wrapper is SystemVerilog). cmvu's
    blackbox binding target is the generated wrapper (*_core.sv), whose module body Catapult's
    export already embeds (passing the *_core.sv files again duplicate-defines them and yosys
    rejects it). The export does not embed cmvu_mode1 (only instantiated) or cmvu_regbank (plain
    soft logic the wrapper instantiates; omitting it is an "undefined module" error), so those two
    travel in as -include sources: cmvu_mode1 as its blackbox stub, cmvu_regbank as its real body."""
    prj = Path(prj)
    hits = (sorted(prj.glob("**/myproject.v1/concat_rtl.v")) or
            sorted(prj.glob("**/myproject.v1/concat_rtl.sv")) or
            sorted(prj.glob("**/concat_rtl.v")) or
            sorted(prj.glob("**/concat_rtl.sv")))
    inc_files = []
    gemm_pkg = prj / "gemm_pkg"
    if gemm_pkg.is_dir():
        targets = _design_gemm_targets(prj)
        if not targets or any(t.startswith("cmvu") for t in targets):
            inc_files.extend(sorted(gemm_pkg.glob("**/cmvu_mode1_vtr_blackbox.sv")))
            inc_files.extend(sorted(gemm_pkg.glob("**/cmvu_regbank.sv")))
        if not targets or "sop4" in targets:
            # sop4: the int_sop_accum_4 blackbox stub (the wrapper is in the export).
            inc_files.extend(sorted(gemm_pkg.glob("**/int_sop_accum_4_vtr_blackbox.sv")))
        if not targets or "nldpe" in targets:
            # nldpe: the 7-port nldpe_block blackbox stub (the wrapper is in the export).
            inc_files.extend(sorted(gemm_pkg.glob("**/nldpe_block_vtr_blackbox.v")))
    return (hits[0] if hits else None), inc_files


def _run_vtr(prj, synth, arch=None, run_dir=None):
    """Push synthesized RTL through VTR place-and-route and report QoR. Skips with a
    note (not a failure) if prerequisites are missing.

    `arch` overrides the arch picked from the design's GEMM target and `run_dir` the
    default <prj>/vtr, so one Catapult project can be placed on several fabrics."""
    print("=== [VTR] place-and-route (VTR) ===")
    if not synth:
        print("    skipped: no synthesis run (no RTL to place-and-route).")
        return None
    vtr_root = os.environ.get("VTR_ROOT")
    if not vtr_root:
        print("    skipped: set VTR_ROOT to enable VTR.")
        return None
    rtl, inc_files = _vtr_inputs(prj)
    if rtl is None:
        print(f"    skipped: no concat_rtl.v/.sv under {prj} (synthesis produced no RTL).")
        return None

    sys.path.insert(0, str(WORKSPACE / "vtr"))
    import run_vtr

    if arch is None:
        arch = _pick_vtr_arch(prj, run_vtr)

    res = run_vtr.run_flow(rtl, Path(run_dir) if run_dir else prj / "vtr", vtr_root, arch=arch,
                           inc_files=inc_files)
    print(run_vtr.format_results(prj.name, res))
    return res


def _resolve_keras_files(config, base_dir):
    """Resolve KerasJson/KerasH5 paths from config, relative to the config file."""
    def _abs(key):
        v = config.get(key)
        return str((base_dir / v).resolve()) if v else None

    keras_json = _abs("KerasJson")
    keras_h5 = _abs("KerasH5")
    if not keras_json and not keras_h5:
        raise ValueError("config has no KerasJson / KerasH5 model reference")
    return keras_json, keras_h5


def _load_keras3_model(config, base_dir):
    """Load the live Keras-3/HGQ2 model from KerasModel (.keras). Only correct path
    for HGQ2 -- hls4ml's KerasJson/KerasH5 reader is Keras-v2, can't parse it."""
    ref = config.get("KerasModel")
    if not ref:
        raise ValueError("Keras-3 path (-k3) needs a KerasModel (.keras) reference in the config")
    import hgq  # noqa: F401  registers HGQ layers as Keras custom objects
    import keras
    return keras.models.load_model(str((base_dir / ref).resolve()))


def _load_qonnx_model(config, base_dir):
    """Load a QONNX model referenced relative to its hls4ml config.

    Cleanup is intentionally model-owned preprocessing; the runner consumes the
    referenced artifact without rewriting it.
    """
    ref = config.get("OnnxModel")
    if not ref:
        raise ValueError("QONNX path (--qonnx) needs an OnnxModel reference in the config")
    conflicting = [key for key in ("KerasModel", "KerasJson", "KerasH5") if config.get(key)]
    if conflicting:
        raise ValueError(
            "QONNX path (--qonnx) cannot be combined with " + ", ".join(conflicting))
    from qonnx.core.modelwrapper import ModelWrapper
    return ModelWrapper(str((base_dir / ref).resolve()))


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Run a model end-to-end through the ATLAS GEMM-IP flow from a "
                    "standard hls4ml config.")
    p.add_argument("--config", required=True,
                   help="standard hls4ml config (YAML/JSON): references the model "
                        "(KerasModel/KerasJson[+KerasH5]/KerasH5/OnnxModel) and carries "
                        "HLSConfig, Backend, IOType, OutputDir")
    g = p.add_mutually_exclusive_group()
    g.add_argument("-k3", "--keras3", dest="model_api", action="store_const", const="k3",
                   help="ingest the live Keras-3 / HGQ2 model from KerasModel (.keras) via "
                        "convert_from_keras_model (default; required for HGQ bit-exactness)")
    g.add_argument("-k2", "--keras2", dest="model_api", action="store_const", const="k2",
                   help="ingest KerasJson + KerasH5 via hls4ml's Keras-v2 reader (legacy models)")
    g.add_argument("--qonnx", dest="model_api", action="store_const", const="qonnx",
                   help="ingest a QONNX model from OnnxModel via convert_from_onnx_model")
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
    p.add_argument("--fifo-auto", dest="fifo_auto", action="store_true",
                   help="size every inter-layer FIFO from simulation first (paced deep-FIFO reference "
                        "cosim, per-frame occupancy; scripts/fifo_auto.py), replacing the config's "
                        "InputFifoDepth entries")
    p.set_defaults(csim=True, synth=True, cosim=True, vtr=True, impl=False, model_api="k3")
    args = p.parse_args(argv)

    import hls4ml

    config_path = Path(args.config).resolve()
    # handles .yml and .json alike (JSON is valid YAML)
    config = hls4ml.converters.parse_yaml_config(str(config_path))
    base_dir = config_path.parent

    if args.model_api == "k3":
        model = _load_keras3_model(config, base_dir)
        keras_json = keras_h5 = None
        frontend = "keras"
    elif args.model_api == "k2":
        model = None
        keras_json, keras_h5 = _resolve_keras_files(config, base_dir)
        frontend = "keras"
    else:
        model = _load_qonnx_model(config, base_dir)
        keras_json = keras_h5 = None
        frontend = "qonnx"
    hls_config = config.get("HLSConfig")
    atlas_config = config.get("ATLASConfig")  # ATLAS-only; never handed to hls4ml
    if isinstance(atlas_config, dict):
        for section in [atlas_config.get("Model"), *(atlas_config.get("LayerName") or {}).values()]:
            if isinstance(section, dict):
                af = section.get("AcamTableFile")
                if af and isinstance(af, str) and not Path(af).is_absolute():
                    section["AcamTableFile"] = str((base_dir / af).resolve())
    io_type = config.get("IOType", "io_stream")
    backend = _resolve_atlas_backend(atlas_config, config.get("Backend"))

    # OutputDir: relative -> under gitignored outputs/; absolute -> as-is; absent -> outputs/.
    out = config.get("OutputDir")
    if not out:
        output_dir = str(WORKSPACE / "outputs")
    elif Path(out).is_absolute():
        output_dir = out
    else:
        output_dir = str(WORKSPACE / "outputs" / out)

    # testbench vectors, resolved relative to the config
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
                   stop_after_write=args.codegen_only,
                   frontend=frontend, fifo_auto=args.fifo_auto)


if __name__ == "__main__":
    main()
