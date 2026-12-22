# gemm-ip-gen

Generates GEMM IP blackbox / behavioral packages for hardblock **targets**:
`tensor_slice` (an INT8 GEMM hardblock, tool: Catapult), `generic` (a
resource-only behavioral-HLS soft kernel, tool: Vitis or Catapult), `mvau`
(FINN's RTL MVU blackboxed into a Vitis dataflow top), `cmvu` / `cmvu_v2` /
`cmvu_v3` (a spatial/temporal INT8 GEMM hardblock built from the `cmvu_mode1`
block on a 4 x 8, 8 x 8 or 16 x 8 block, tool: Catapult; see below and
`src/targets/cmvu/docs/`), and `sop4` (INT8 GEMM on 4-product dot-product
hardblocks, tool: Catapult). Each package contains
the RTL core (or synthesizable C++, for `generic`), an hls4ml-native C++
wrapper, and the tool's synthesis script. A combined dispatch header is
emitted when multiple packages are generated together.

## Layout

The framework core is thin and target-agnostic; each hardblock is a
self-contained plugin package under `src/targets/`:

```text
src/
  gemm_ip/          core: cli, config, common, quant, registry, weights
  targets/
    base.py         the Target contract
    tensor_slice/   geometry, rtl, golden, package, flow, tb/, run_rtl_tests
    v_generic/      generic's Vitis implementation (tool=vitis)
    c_generic/      generic's Catapult implementation (tool=catapult)
    mvau/           FINN MVU blackbox (tool=vitis)
    cmvu/           cmvu_mode1 hardblock wrapper (tool=catapult); serves cmvu,
                    cmvu_v2 and cmvu_v3; see docs/
    sop4/           int_sop_accum_4 hardblock wrapper (tool=catapult)
```

The registered user-facing targets are `tensor_slice`, `generic`, `mvau`, `cmvu`,
`cmvu_v2`, `cmvu_v3` and `sop4` (`python -m gemm_ip --list-targets`;
`--describe <target> [--tool <tool>]` prints a target's tool and knobs as JSON).

### cmvu

A spatial/temporal INT8 GEMM hardblock built by generating a Verilog wrapper
around the vendored `cmvu_mode1` block (Catapult only; no Vitis path). The
block is 4 (K) x 8 (N); targets `cmvu_v2` and `cmvu_v3` are the same target
on an 8 x 8 and a 16 x 8 block, each with its own VTR fabric. Knobs
are `KFold`/`NFold` (both required — no `FoldAxis`/`ReuseFactor`, which cmvu
ignores): `KFold=1`/`NFold=1` means the whole K/N extent is spatial;
larger values trade spatial blocks for temporal passes. Limits: stream
interface only (no `io_parallel`/array); effective output width `W` up to
32 bits; a per-block resident-tile budget of 8 (`KFold`\*`NFold`-derived
K-passes times N-passes must fit); output rounding is `RND` or `TRN` only
(no `SAT`/`SAT_SYM`). The target only exposes the knobs; how to choose
them for a design (blocks vs. frame interval) is in
`src/targets/cmvu/README.md`. See
`src/targets/cmvu/docs/design.md` for the full set of design rules and
`src/targets/cmvu/docs/architecture.md` / `mode_1_user_guide.md` for the
vendored block itself.

### sop4

A Catapult GEMM hardblock built from `int_sop_accum_4`, a 4-product (9x9)
dot-product block with a 64-bit chain and accumulator (Agilex VP-DSP sum-of-4
mode). The generated wrapper builds output lanes of chained blocks over K and
replays each row over `KFold` K passes x `NFold` output groups. Weights come from
a ROM, or from a two-bank register store for runtime B. Knobs are `KFold`/`NFold`
(both required). Limits: stream interface only; output width up to 32 bits;
output rounding `RND` or `TRN` only. See `src/targets/sop4/README.md`.

A **target** = one hardblock + the HLS tool(s) it's welded to. A target's
`flow.py` implements the `Target` contract (`geometry`, `emit_rtl`,
`emit_behavioral`, `golden`, `package`, `verify`, `rtl_test`) by delegating to
its sibling modules (plain relative imports within the package), and
registers under a user-facing name in `gemm_ip/registry.py`. There is exactly
one user-facing `generic` target name; the registry resolves `(target, tool)`
to the concrete implementation package (`v_generic` for `("generic",
"vitis")`, `c_generic` for `("generic", "catapult")`). The CLI picks a target
with `--target` (default: `generic`) and a tool with `--tool` (default: the
target's own tool, which is `vitis` for `generic` and `mvau`, `catapult` for the
rest). Adding a hardblock is a new `src/targets/<name>/` subpackage plus an
entry in the registry — the core and other targets are untouched.

## Quick start

```bash
# Fresh machine: create a venv and install everything (Python >= 3.10)
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
source .venv/bin/activate

# Already have an environment? Editable install only
pip install -e .

# Generate a single package (default target: generic, default tool: vitis)
python -m gemm_ip --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./output

# tensor_slice (tool is always catapult for this target)
python -m gemm_ip --target tensor_slice --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./output

# cmvu (tool is always catapult for this target; KFold/NFold required)
python -m gemm_ip --target cmvu --m 8 --k 8 --n 8 --kfold 1 --nfold 1 --name gemm_8x8x8 --output_dir ./output
# the 8 x 8 / 16 x 8 blocks: --target cmvu_v2 / cmvu_v3 (KFold counts K tiles of 8 / 16)
python -m gemm_ip --target cmvu_v2 --m 8 --k 16 --n 8 --kfold 2 --nfold 1 --name gemm_8x16x8 --output_dir ./output

# sop4 (tool is always catapult; KFold counts 4-element K chunks, NFold output lanes)
python -m gemm_ip --target sop4 --m 8 --k 16 --n 8 --kfold 2 --nfold 1 --name gemm_8x16x8 --output_dir ./output

# generic under Catapult
python -m gemm_ip --target generic --tool catapult --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./output

# From config file
python -m gemm_ip --config gemm_config.json --output_dir ./output
```

### Catapult package script

`generate_catapult_pkg.py` is a thin wrapper over the same generator (default
target: `generic`):

```bash
python generate_catapult_pkg.py --m 8 --k 8 --n 8 --name gemm_8x8x8
```

The config file is written automatically by hls4ml when `Strategy: GEMM` is
set for a layer. Each entry carries `gemm_m`, `gemm_k`, `gemm_n`,
`interface`, and `protocol` metadata.

## Package properties

Shown for `tensor_slice`, the reference package. `cmvu*` and `sop4` packages are Catapult
packages of the same shape but stream-interface only, with a SystemVerilog wrapper (and
vendored block sources) in place of the single `_core.v`; `generic` has no RTL core, and
`mvau` is a Vitis package.

| Feature | Value |
|---|---|
| Stream type | `ac_channel<ac_int<W>>` |
| Blackbox mechanism | `ac_blackbox` + ccore |
| C model | `{name}_gemm_ip.h` (templated) |
| RTL wrapper | `{name}_core.v` |
| Build script | `run_catapult.tcl` |
| Interface support | `stream`, `array` |
| Bias handling | Baked into the core as a compile-time constant, added before the final round |
| Core output lane | `out_width` (from `output_precision`; 8 by default) |
| Result type | `output_precision` (two-stage round-half-up + wrap in the core; the wrapper is a pure unpack) |

## Generated outputs

For a package named `<name>`:

| File | Description |
|---|---|
| `<name>/<name>_core.v` | Tensor-slice RTL core |
| `<name>/<name>_gemm_ip.h` | hls4ml-native C++ wrapper and blackbox binding |
| `<name>/<name>_inst.cpp` | Standalone Catapult synthesis top |
| `<name>/<name>_tb.cpp` | Standalone C-simulation testbench |
| `<name>/run_catapult.tcl` | Catapult synthesis script |
| `gemm_ip_combined.h` | Shape/id dispatch header for multi-package builds |
| `catapult_gemm_blackboxes.tcl` | Catapult file-add helper |
| `integration_manifest.json` | Package metadata for multi-layer models |

## Interfaces

Typed hls4ml adapters are emitted for both integration styles:

- `nnet::<name>_gemm_ip_stream(...)` for stream-fed layers
- `nnet::<name>_gemm_ip_array(...)` for array-fed layers

Each package also emits `_const_weights` variants for weight-stationary layers.
`gemm_ip_combined.h` adds shape-dispatching `nnet::` versions (`gemm_stream`,
`gemm_array`, `gemm_stream_const_weights`, `gemm_array_const_weights`) that route
each call to the matching per-package adapter. The selected `interface` value is
preserved in `integration_manifest.json`.

## Testing

The RTL-level regression generates the structural combined core + a self-checking
testbench for a spread of shapes and runs them under Icarus Verilog:

```bash
# 10 shapes x 3 seeds (structural combined core, linked with the slice model)
src/targets/tensor_slice/run_rtl_tests.sh

# a subset
src/targets/tensor_slice/run_rtl_tests.sh --cases 8x8x8 16x16x16 --seeds 1 7
```

The regression simulates the structural combined core (a grid of
`tensor_slice_int8_atlas` tiles) under Icarus Verilog, compiling with
`-DSYNTHESIS` and linking the slice model. The same
regression is reachable through the target contract as `Target.rtl_test(...)`.
The tool-level bar — a real Catapult C-synth + QuestaSim C-vs-RTL cosim — is
covered under **Catapult SCVerify** below.

## Catapult SCVerify

For Catapult 2026.1+ with QuestaSIM:

```bash
python -m gemm_ip --target tensor_slice --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./pkg
cd pkg/gemm_8x8x8
catapult -shell -f run_catapult.tcl   # synthesis
cd gemm_8x8x8_proj/gemm_8x8x8_sol.v1
echo 'QuestaSIM_Path := /path/to/questasim' > scverify/ccs_env.mk
make -f scverify/Verify_concat_sim_rtl_v_msim.mk sim
```

The structural core is used for both simulation and synthesis. SCVerify compares
the C++ model against the RTL.

## Reference (tensor_slice)

- `docs/rtl_contract.md` — tensor_slice RTL port interfaces, data layout, synth protocol
- `docs/gemm-ip-integration.md` — tensor_slice hls4ml contract, wrapper phases, verification
- `docs/wrapper_timing_model.md` — tensor_slice latency formulas, blackbox binding
- `docs/wrapper_run_loop.md` — tensor_slice wrapper run loop
- `src/gemm_ip/` — thin, target-agnostic core (cli, config, quant, registry, …)
- `src/targets/base.py` — the Target contract
- `src/targets/tensor_slice/` — the tensor_slice target: geometry, RTL/testbench generators, package
