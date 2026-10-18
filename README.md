# Hardblocks Without the Hard Work: A Retargetable Compilation Framework for DL-Optimized FPGAs

ATLAS compiles a Keras / HGQ2 model into an FPGA design that uses in-fabric GEMM
hardblocks — no hand-written RTL, no manual hardblock instantiation.

<p align="center">
  <img src="docs/img/atlas-flow.png" alt="ATLAS flow: Keras model to hls4ml-GEMM frontend and GEMM IP generator backend, feeding an HLS tool and implementation" width="420"/>
</p>

The frontend emits HLS C with GEMM IP calls plus a specification for every GEMM; the
backend turns those specifications into hardblock IP and scheduling metadata. Both feed
a standard HLS tool (Catapult/Vitis) and then implementation (VTR/Vivado).

The frontend and backend meet at a GEMM specification — `(M, N, K)`, precisions, interface
(`io_stream` | `io_parallel`) and input mode (weight-stationary | dual-dynamic).
The frontend is independent of the hardblock; the backend is independent of the model.
[`docs/gemm-contract.md`](docs/gemm-contract.md) documents that seam: what crosses it, which
side owns each decision, and where the two currently disagree.

## Layout

| Path | Contents |
|---|---|
| [`hls4ml-gemm/`](hls4ml-gemm/) | hls4ml with the GEMM-IP passes, templates and writers (Catapult and Vitis backends) |
| [`gemm-ip-gen/`](gemm-ip-gen/) | GEMM core generator — Verilog cores, wrappers, C++ behavioural model, integration manifest |
| `hls4ml-gemm/test/pytest/test_catapult_gemm.py` | smoke test: Dense / Conv1D / Conv2D codegen through the Catapult GEMM-IP path |
| [`run_atlas_flow.py`](run_atlas_flow.py) | end-to-end driver: hls4ml config in, hls4ml + gemm-ip-gen + backend build + VTR out ([`docs/run_atlas_flow.md`](docs/run_atlas_flow.md)) |
| [`vtr/`](vtr/) | VTR architecture XMLs (one fabric per hard-block target), cached router lookaheads, `run_vtr.py` and the batch runner `run_vtr_remote.py` |
| `configs/` | ready-to-run hls4ml configs, `hgq2/` (Keras-3) and `qkeras/` (Keras-2 legacy) |
| `example/` | live-model scripts (`mlp3.py`, `cnn.py`, `mha.py`, `transformer.py`, ...) |
| `scripts/` | helpers used by the runner (`fifo_auto.py`, `dataflow_trace.py`, `map_fifo_depths.py`) |

## Quickstart

```bash
git clone https://github.com/itsruthwik/atlas.git && cd atlas
make setup              # submodules + .venv (Keras-3 / HGQ2)
make setup KERAS2=1     # also build .venv-keras2 (legacy Keras-2 / QKeras)
```

`.venv` and `.venv-keras2` are mutually exclusive frontends: HGQ2 models go through `.venv`,
QKeras models through `.venv-keras2`. Each carries gemm-ip-gen; the EDA tools (Catapult, Vitis,
Vivado, VTR) come from your shell, not from the venvs.

# Examples:

## Running live models

Models in [`example/`](example/) can be directly run
each dumps the pre-codegen graph by default and runs the full flow with `--flow`:

```bash
.venv/bin/python example/mlp3.py           # graph only, no EDA tool
.venv/bin/python example/mlp3.py --flow    # full GEMM flow
```

## Running a config through the flow

`run_atlas_flow.py` drives a design from a standard hls4ml config (YAML/JSON). The
`configs/` tree carries ready-to-run MLP configs for both frontends — pick the frontend's
venv, and select the frontend with `-k3` (HGQ2, default) or `-k2` (QKeras legacy):

HGQ2 (Keras-3) — `.venv`, `-k3`:

```bash
# Vitis baseline (native hls4ml io_stream, no GEMM IP)
.venv/bin/python run_atlas_flow.py --config configs/hgq2/mlp/config-files/mlp_tiny_baseline_vitis_config.yml
# GEMM via the mvau target, Vitis
.venv/bin/python run_atlas_flow.py --config configs/hgq2/mlp/config-files/mlp_tiny_mvau_vitis_config.yml
```

QKeras (Keras-2 legacy) — `.venv-keras2`, `-k2`:

```bash
# Vitis baseline (native hls4ml io_stream, no GEMM IP)
.venv-keras2/bin/python run_atlas_flow.py -k2 --config configs/qkeras/mlp/config-files/mlp_baseline_vitis_config.yml
# GEMM via the mvau target, Vitis
.venv-keras2/bin/python run_atlas_flow.py -k2 --config configs/qkeras/mlp/config-files/mlp_mvau_vitis_config.yml
```

The runner takes a config and a handful of flags (all but `--config` optional):

| Flag | Effect |
|---|---|
| `--config PATH` | required; hls4ml config (YAML/JSON) naming the model, `HLSConfig`, `Backend`, `IOType`, `OutputDir`, `ATLASConfig` |
| `-k3` / `--keras3` (default), `-k2` / `--keras2`, `--qonnx` | model ingest, mutually exclusive: live Keras-3 / HGQ2 model (`KerasModel`), legacy `KerasJson` + `KerasH5`, or a QONNX model (`OnnxModel`) |
| `--no-csim` | skip C simulation |
| `--no-synth` | skip synthesis (this also skips VTR, which needs the synthesized RTL) |
| `--skip-cosim` (alias `--no-cosim`) | skip RTL cosim, which runs by default |
| `--impl` | after csynth, run the full Vivado synth + place + route on the exported RTL (needs `vivado` and a licensed part; off by default) |
| `--skip-vtr` (alias `--no-vtr`) | skip VTR place-and-route, which runs by default after synthesis and needs `VTR_ROOT` (otherwise it is skipped with a note) |
| `--dump-graph` | write the pre-codegen graph to `<output_dir>/graph_dump.json`, then continue |
| `--graph-only` | stop after convert (no write, gemm-ip-gen or build, so no EDA tool); implies `--dump-graph` |
| `--codegen-only` (alias `--write-only`) | stop after hls4ml codegen (convert + write); no gemm-ip-gen, no csim / synthesis / cosim, so no EDA tool |
| `--fifo-auto` | size every inter-layer FIFO from a paced deep-FIFO reference cosim first, then run with those depths in place of the config's `InputFifoDepth` entries |

See [`docs/run_atlas_flow.md`](docs/run_atlas_flow.md) for the semantics of each.

## Enabling the GEMM path for a layer in an hls4ml config:

```python
config['LayerName'][layer]['Strategy'] = 'GEMM'
```

`Strategy: 'GEMM'` is the single opt-in, and resolves at `Model`, `LayerType` or `LayerName`
level — so a model-wide default is just `config['Model']['Strategy'] = 'GEMM'`. Supported for
Dense, Conv1D, Conv2D and EinsumDense; conv layers require `channels_last`, valid padding and
no dilation (any stride: strided convs go through an im2col stage), and anything outside that
is rejected with an error. See [`hls4ml-gemm/GEMM_IP_PATH.md`](hls4ml-gemm/GEMM_IP_PATH.md) for
the lowering.

Selecting the gemm-ip-gen target (`ATLASConfig`) — when driving a design through
`run_atlas_flow.py`, the config file carries a top-level `ATLASConfig` section (a
sibling of `HLSConfig`, consumed only by the runner and never passed to hls4ml) that
names which gemm-ip-gen target generates the IP:

```yaml
ATLASConfig:
  Model:
    Target: tensor_slice        # tensor_slice | generic | mvau | cmvu | cmvu_v2 | cmvu_v3 | sop4 — model-wide default
    Backend: catapult         # model-level; the run backend / tool source of truth
  LayerName:
    attn_qk:
      Target: generic         # per-layer override (LayerName > Model)
```

`Backend` and `Target` follow an all-or-nothing rule: specify both, or neither. If
neither is given, the flow defaults to `Backend: Vitis` + `Target: generic` (a
weld-consistent pair), so a GEMM design runs with no `ATLASConfig` at all.

`Target` resolves per layer (`LayerName > Model`); a bare
`ATLASConfig: { Target: … }` is shorthand for `Model.Target`.
`Backend` is model-level (`ATLASConfig.Model.Backend`, else the legacy top-level `Backend`);
every resolved `Target` must be welded to that backend's tool (checked against gemm-ip-gen, not a
hardcoded table), so an incompatible target errors and mixed-tool builds cannot arise.
Baseline/soft-logic designs emit no GEMM IP and need no `Target`.

The registered gemm-ip-gen targets (`python -m gemm_ip --list-targets`):

| Target | Hardblock | Tool | VTR fabric (`vtr/`) |
|---|---|---|---|
| `generic` | resource-only soft-logic kernel (no hardblock) | Vitis or Catapult | none |
| `tensor_slice` | INT8 tensor-slice systolic block | Catapult | tensor_slice (default fabric) |
| `mvau` | FINN RTL MVU blackboxed into a Vitis dataflow top | Vitis | n/a (Vitis) |
| `cmvu` | `cmvu_mode1` block, 4 (K) x 8 (N) | Catapult | `cmvu` |
| `cmvu_v2` | same block, 8 x 8 | Catapult | `cmvu_v2` |
| `cmvu_v3` | same block, 16 x 8 | Catapult | `cmvu_v3` |
| `sop4` | `int_sop_accum_4` 4-product (9x9) dot-product block | Catapult | base complex-DSP fabric (sum-of-4 accum mode) |

`cmvu*` and `sop4` take required `KFold` / `NFold` per-layer knobs (K / N temporal pass counts;
`1` = fully spatial) instead of `ReuseFactor` / `FoldAxis`; they are stream-interface only. See
[`gemm-ip-gen/src/targets/cmvu/README.md`](gemm-ip-gen/src/targets/cmvu/README.md) and
[`gemm-ip-gen/src/targets/sop4/README.md`](gemm-ip-gen/src/targets/sop4/README.md).
A design may use one hard-block target (plus `generic` layers), except `tensor_slice` + `cmvu`,
which share a mixed fabric; any other mix of hard-block targets is rejected at the VTR step.

## License

hls4ml is Apache-2.0 (see [`hls4ml-gemm/LICENSE`](hls4ml-gemm/LICENSE)).
