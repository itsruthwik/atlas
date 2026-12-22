# gemm-ip-gen

The ATLAS backend: generates a GEMM IP package for a hardblock **target** from a GEMM specification
(`M`, `K`, `N`, precisions, interface). Each package contains the RTL core (or synthesizable C++, for
`generic`), an hls4ml-native C++ wrapper, and the HLS tool's synthesis script. A combined dispatch
header is emitted when several packages are generated together.

## Targets

| Target | Hardblock | Tool | Details |
|---|---|---|---|
| `tensor_slice` | INT8 tensor-slice systolic block | Catapult | [`src/targets/tensor_slice/README.md`](src/targets/tensor_slice/README.md) |
| `cmvu` | `cmvu_mode1` block, 4 (K) x 8 (N) | Catapult | [`src/targets/cmvu/README.md`](src/targets/cmvu/README.md), [`docs/`](src/targets/cmvu/docs/) |
| `cmvu_v2`, `cmvu_v3` | the same block at 8 x 8 and 16 x 8 | Catapult | as `cmvu` |
| `sop4` | `int_sop_accum_4`, a 4-product (9x9) dot-product block with a 64-bit chain and accumulator | Catapult | [`src/targets/sop4/README.md`](src/targets/sop4/README.md) |
| `mvau` | FINN's RTL MVU, blackboxed into a Vitis dataflow top | Vitis | [`src/targets/mvau/README.md`](src/targets/mvau/README.md) |
| `generic` | none: resource-only behavioral-HLS soft kernel | Vitis or Catapult | |

`python -m gemm_ip --list-targets` lists them; `--describe <target> [--tool <tool>]` prints a target's
tool and knobs as JSON.

`cmvu*` and `sop4` take two required knobs, `KFold` and `NFold` (`1` = the whole K / N extent is
spatial; larger values trade blocks for temporal passes), in place of `ReuseFactor` / `FoldAxis`. Both
are stream-interface only, with output width up to 32 bits and output rounding `RND` or `TRN`. How to
choose the knobs for a design is in each target's README.

## Layout

The core is thin and target-agnostic; each hardblock is a self-contained package under `src/targets/`:

```text
src/
  gemm_ip/          core: cli, config, common, quant, registry, weights
  targets/
    base.py         the Target contract
    tensor_slice/   geometry, rtl, golden, package, flow, tb/, run_rtl_tests
    cmvu/           cmvu_mode1 hardblock wrapper; serves cmvu, cmvu_v2 and cmvu_v3
    sop4/           int_sop_accum_4 hardblock wrapper
    mvau/           FINN MVU blackbox
    v_generic/      generic's Vitis implementation
    c_generic/      generic's Catapult implementation
tests/              unit and RTL tests (pytest)
docs/               tensor_slice contracts and timing model
```

A target is one hardblock plus the HLS tool it is tied to. Its `flow.py` implements the `Target`
contract (`geometry`, `emit_rtl`, `emit_behavioral`, `golden`, `package`, `verify`, `rtl_test`) and
registers under a user-facing name in `gemm_ip/registry.py`. `generic` is one name with two
implementations, chosen by tool. Adding a hardblock is a new `src/targets/<name>/` package plus a
registry entry; the core and the other targets are untouched.

## Usage

In the ATLAS flow the frontend writes the GEMM configuration (one entry per `Strategy: GEMM` layer, with
`gemm_m`, `gemm_k`, `gemm_n`, `interface` and `protocol`) and the flow calls the generator; nothing here
has to be run by hand. The generator is installed in the repo `.venv` by `make setup` (repo root) and can
also be run on its own:

```bash
# default target: generic, default tool: vitis
python -m gemm_ip --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./output

# tensor_slice
python -m gemm_ip --target tensor_slice --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./output

# cmvu (KFold / NFold required); cmvu_v2 / cmvu_v3 count K tiles of 8 / 16
python -m gemm_ip --target cmvu --m 8 --k 8 --n 8 --kfold 1 --nfold 1 --name gemm_8x8x8 --output_dir ./output
python -m gemm_ip --target cmvu_v2 --m 8 --k 16 --n 8 --kfold 2 --nfold 1 --name gemm_8x16x8 --output_dir ./output

# sop4 (KFold counts 4-element K chunks, NFold output lanes)
python -m gemm_ip --target sop4 --m 8 --k 16 --n 8 --kfold 2 --nfold 1 --name gemm_8x16x8 --output_dir ./output

# generic under Catapult
python -m gemm_ip --target generic --tool catapult --m 8 --k 8 --n 8 --name gemm_8x8x8 --output_dir ./output

# from a configuration file
python -m gemm_ip --config gemm_config.json --output_dir ./output
```

`--tool` defaults to the target's own tool (`vitis` for `generic` and `mvau`, `catapult` for the rest).

## Generated package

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

### Files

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

### Interfaces

Typed hls4ml adapters are emitted for both integration styles:

- `nnet::<name>_gemm_ip_stream(...)` for stream-fed layers
- `nnet::<name>_gemm_ip_array(...)` for array-fed layers

Each package also emits `_const_weights` variants for weight-stationary layers.
`gemm_ip_combined.h` adds shape-dispatching `nnet::` versions (`gemm_stream`,
`gemm_array`, `gemm_stream_const_weights`, `gemm_array_const_weights`) that route
each call to the matching per-package adapter. The selected `interface` value is
preserved in `integration_manifest.json`.

## Testing

From the repo root, `make test` runs the unit and RTL tests in `tests/` with pytest. Tests that need
Catapult, Vivado `xsim` or Icarus Verilog skip when the tool is absent; the cmvu and sop4 RTL tests need
Icarus Verilog 12.0 or later.

The tensor_slice RTL regression generates the structural combined core (a grid of
`tensor_slice_int8_atlas` tiles) and a self-checking testbench for a spread of shapes, and runs them
under Icarus Verilog:

```bash
src/targets/tensor_slice/run_rtl_tests.sh                                   # 10 shapes x 3 seeds
src/targets/tensor_slice/run_rtl_tests.sh --cases 8x8x8 16x16x16 --seeds 1 7
```

### Catapult SCVerify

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

## Reference

- `docs/rtl_contract.md` — tensor_slice RTL port interfaces, data layout, synth protocol
- `docs/gemm-ip-integration.md` — tensor_slice hls4ml contract, wrapper phases, verification
- `docs/wrapper_timing_model.md` — tensor_slice latency formulas, blackbox binding
- `docs/wrapper_run_loop.md` — tensor_slice wrapper run loop
- `src/gemm_ip/` — thin, target-agnostic core (cli, config, quant, registry, …)
- `src/targets/base.py` — the Target contract
- `src/targets/tensor_slice/` — the tensor_slice target: geometry, RTL/testbench generators, package
