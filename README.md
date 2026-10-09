# Hardblocks Without the Hard Work:
## A Retargetable Compilation Framework for DL-Optimized FPGAs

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

## Quickstart

```bash
git clone https://github.com/itsruthwik/atlas.git && cd atlas
make setup
```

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

Add `--graph-only` to stop before codegen;
`--no-csim` / `--no-synth` / `--skip-cosim` trim the flow stages.

## Enabling the GEMM path for a layer in an hls4ml config:

```python
config['LayerName'][layer]['Strategy'] = 'GEMM'
```

`Strategy: 'GEMM'` is the single opt-in, and resolves at `Model`, `LayerType` or `LayerName`
level — so a model-wide default is just `config['Model']['Strategy'] = 'GEMM'`. Supported for
Dense, Conv1D, Conv2D and EinsumDense; conv layers require `io_stream`, `channels_last`,
stride 1, valid padding and no dilation, and anything outside that is rejected with an error.

Selecting the gemm-ip-gen target (`ATLASConfig`) — when driving a design through
`run_atlas_flow.py`, the config file carries a top-level `ATLASConfig` section (a
sibling of `HLSConfig`, consumed only by the runner and never passed to hls4ml) that
names which gemm-ip-gen target generates the IP:

```yaml
ATLASConfig:
  Model:
    Target: tensor_slice        # tensor_slice | generic | mvau — model-wide default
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

## License

hls4ml is Apache-2.0 (see [`hls4ml-gemm/LICENSE`](hls4ml-gemm/LICENSE)).
