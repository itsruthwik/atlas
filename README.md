# ATLAS — Automated HLS for DL-Optimized FPGAs

ATLAS compiles a Keras / HGQ2 model into an FPGA design that uses in-fabric GEMM
hardblocks — no hand-written RTL, no manual hardblock instantiation.

HLS tools have no native support for custom hardblocks, so using them normally means
writing RTL by hand for every layer of a network. ATLAS uses GEMM as the abstraction
layer between the model and the hardware.


## Components

| Component | Role |
|---|---|
| [`hls4ml-gemm/`](hls4ml-gemm/) | Frontend. Lowers Dense, Conv and Attention layers to HLS C with architecture-agnostic GEMM calls. |
| [`gemm-ip-gen/`](gemm-ip-gen/) | Backend. Emits hardblock RTL wrappers with tiling logic, control FSMs and scheduling metadata. |

Both are git submodules tracking their `atlas` branches; HGQ2 (the Keras-3 quantization
frontend) is a submodule too.

They meet at a GEMM specification — `(M, N, K)`, precisions, interface
(`io_stream` | `io_parallel`) and input mode (weight-stationary | dual-dynamic).
The frontend is independent of the hardblock; the backend is independent of the model.
[`docs/gemm-contract.md`](docs/gemm-contract.md) documents that seam: what crosses it, which
side owns each decision, and where the two currently disagree.

<p align="center">
  <img src="docs/img/atlas-flow.png" alt="ATLAS flow: Keras model to hls4ml-GEMM frontend and GEMM IP generator backend, feeding an HLS tool and implementation" width="420"/>
</p>

The frontend emits HLS C with GEMM IP calls plus a specification for every GEMM; the
backend turns those specifications into hardblock IP and scheduling metadata. Both feed
a standard HLS tool (Catapult) and then implementation (VTR).

The current target is Tensor Slices, an academic DL hardblock. Retargeting a different
GEMM-like hardblock means replacing the backend emitter, not the compiler.

## Layout

| Path | Contents |
|---|---|
| [`hls4ml-gemm/`](hls4ml-gemm/) | hls4ml with the GEMM-IP passes, templates and writers (Catapult and Vitis backends) |
| [`gemm-ip-gen/`](gemm-ip-gen/) | GEMM core generator — Verilog cores, wrappers, C++ behavioural model, integration manifest |
| `hls4ml-gemm/test/pytest/test_catapult_gemm.py` | smoke test: Dense / Conv1D / Conv2D codegen through the Catapult GEMM-IP path |

## Quickstart

Clone recursively — the components are submodules, and a plain clone leaves them empty:

```bash
git clone --recursive https://github.com/itsruthwik/atlas.git && cd atlas
```

If you already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

The two HGQ frontends cannot coexist (one downgrades Keras/TensorFlow for the other), so there
are two frontend environments — a Keras-3 / HGQ2 env and a legacy Keras-2 env — and each also
carries the gemm-ip-gen backend, so no separate generator env is needed. Create them with the
Makefile:

```bash
make venv         # Keras-3 / HGQ2 frontend  -> .venv
make venv-keras2  # legacy Keras-2 frontend  -> .venv-keras2
```

HGQ2 (the Keras-3 quantization frontend; ships as the `hgq2` distribution, imports as `hgq`) is a
submodule, installed editable into `.venv`. The EDA toolchain (Catapult / Vitis / VTR) is provided
by your shell, not by the venvs.

Generating cores needs no EDA tools — it is pure Python emitting Verilog, so this
step alone is enough to check the backend works:

```bash
.venv/bin/python -m gemm_ip \
    --target tensor_slice --config gemm-ip-gen/configs/batch_config.json --output_dir ./pkg-check
```

Enabling the GEMM path for a layer in an hls4ml config:

```python
config['LayerName'][layer]['Strategy'] = 'GEMM'
```

`Strategy: 'GEMM'` is the single opt-in, and resolves at `Model`, `LayerType` or `LayerName`
level — so a model-wide default is just `config['Model']['Strategy'] = 'GEMM'`. Supported for
Dense, Conv1D, Conv2D and EinsumDense; conv layers require `io_stream`, `channels_last`,
stride 1, valid padding and no dilation, and anything outside that is rejected with an error
rather than silently downgraded.

Selecting the gemm-ip-gen target (`ATLASConfig`) — when driving a design through
`run_atlas_flow.py`, the config file carries a top-level `ATLASConfig` section (a
sibling of `HLSConfig`, consumed only by the runner and never passed to hls4ml) that
names which gemm-ip-gen target generates the IP:

```yaml
ATLASConfig:
  Model:
    Backend: vitis         # model-level; the run backend / tool source of truth
    Target: generic        # tensor_slice | generic | mvau — model-wide default
  LayerName:
    attn_qk:
      Target: mvau         # per-layer override (LayerName > Model)
```

`Target` is required for any design that uses the GEMM IP — there is no backend-derived
default and no `ATLAS_GEMM_TARGET` env fallback; a GEMM design without a resolvable
`Target` is a hard error. It resolves per layer (`LayerName > Model`). A bare
`ATLASConfig: { Target: … }` is shorthand for `Model.Target`. `Backend` is model-level
(`ATLASConfig.Model.Backend`, else the legacy top-level `Backend`); every resolved
`Target` must be welded to that backend's tool (checked against gemm-ip-gen, not a
hardcoded table), so an incompatible target errors and mixed-tool builds cannot arise.
Baseline/soft-logic designs emit no GEMM IP and need no `Target`.

Synthesis and implementation need the licensed tools the components target
(Catapult HLS for synthesis, VTR for implementation).

## Updating the components

Each submodule follows its own `atlas` branch, so the pair can advance together:

```bash
git submodule update --remote
git commit -am "Advance the ATLAS components"
```

## License

hls4ml is Apache-2.0 (see [`hls4ml-gemm/LICENSE`](hls4ml-gemm/LICENSE)).
