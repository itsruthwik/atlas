# ATLAS — Automated HLS for DL-Optimized FPGAs

ATLAS compiles a Keras / HGQ2 model into an FPGA design that uses in-fabric GEMM
hardblocks — no hand-written RTL, no manual hardblock instantiation.

HLS tools have no native support for custom hardblocks, so using them normally means
writing RTL by hand for every layer of a network. ATLAS uses GEMM as the abstraction
layer between the model and the hardware.

This repository is the front door: it pins the two components together at revisions
that are known to work as a pair.

## Components

| Component | Role |
|---|---|
| [`hls4ml/`](hls4ml/) | Frontend. Lowers Dense, Conv and Attention layers to HLS C with architecture-agnostic GEMM calls. |
| [`gemm-ip-gen/`](gemm-ip-gen/) | Backend. Emits hardblock RTL wrappers with tiling logic, control FSMs and scheduling metadata. |

Both are git submodules tracking their `atlas` branches.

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
| [`hls4ml/`](hls4ml/) | hls4ml with the GEMM-IP passes, templates and writers (Catapult and Vitis backends) |
| [`gemm-ip-gen/`](gemm-ip-gen/) | GEMM core generator — Verilog cores, wrappers, C++ behavioural model, integration manifest |
| `hls4ml/test/pytest/test_catapult_gemm.py` | smoke test: Dense / Conv1D / Conv2D codegen through the Catapult GEMM-IP path |

## Quickstart

Clone recursively — the components are submodules, and a plain clone leaves them empty:

```bash
git clone --recursive https://github.com/itsruthwik/atlas.git && cd atlas
```

If you already cloned without `--recursive`:

```bash
git submodule update --init --recursive
```

Two environments are needed: one for the compiler, one for the generator.

```bash
python3 -m venv .venv              && .venv/bin/pip install -e hls4ml
python3 -m venv gemm-ip-gen/.venv  && gemm-ip-gen/.venv/bin/pip install -r gemm-ip-gen/requirements.txt
```

A Keras frontend is needed to convert models — `tensorflow-cpu` is enough. For quantization-aware
models, add HGQ2, which ships as the `hgq2` distribution and imports as `hgq`:

```bash
.venv/bin/pip install tensorflow-cpu "hgq2>=0.1.7"
```

Do not install the similarly named `hgq` distribution alongside it: that is the deprecated
Keras 2 HGQ frontend, and it downgrades Keras and TensorFlow. The two HGQ frontends need separate
environments (upstream's `testing-keras2` and `testing-keras3` extras).

Generating cores needs no EDA tools — it is pure Python emitting Verilog, so this
step alone is enough to check the backend works:

```bash
cd gemm-ip-gen
PYTHONPATH=src .venv/bin/python -m gemm_ip \
    --backend catapult --config configs/batch_config.json --output_dir ./pkg-check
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

Synthesis and implementation need the licensed tools the components target
(Catapult HLS for synthesis, VTR for implementation).

## Updating the components

Each submodule follows its own `atlas` branch, so the pair can advance together:

```bash
git submodule update --remote
git commit -am "Advance the ATLAS components"
```

## License

hls4ml is Apache-2.0 (see [`hls4ml/LICENSE`](hls4ml/LICENSE)).
