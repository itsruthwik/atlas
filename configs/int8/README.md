# INT8 designs (QKeras / Keras 2) for ATLAS

Clean-room transition of the benchmark designs out of the older HGQ2
`fpt-experiments/hls` set onto the validated QKeras / Keras 2 frontend. Only the
*config* (shape, layer, size) is carried over; each design is re-authored as a
**standard hls4ml example-models directory** — nothing ATLAS-specific.

Covers fully-connected (`fc`), 1-D/2-D convolution (`conv1d`, `conv2d`), and
full multi-head attention (`attn`), each in a `small` and `large` size.

## Layout

Each design is a self-contained, design-first directory:

```
<design>/
  keras/<design>.json           # QKeras architecture (quantizers serialized inline)
  keras/<design>_weights.h5      # 8-bit full-grid seeded weights
  config-files/
    <design>_baseline_config.yml            # soft-logic (GemmIP=false), io_stream
    <design>_gemm_config.yml                # GEMM IP (GemmIP=true),   io_stream
    <design>_baseline_ioparallel_config.yml # soft-logic, io_parallel
    <design>_gemm_ioparallel_config.yml     # GEMM IP,    io_parallel
  data/<design>_input.dat         # test vectors (seed 1234, 64 samples)
  data/<design>_output.dat        # float reference outputs
```

`baseline` and `gemm` are two **standard hls4ml configs** over the *same* source
model, both `Strategy: Latency`, differing only by `HLSConfig` `GemmIP` (false vs
true). `GemmIP` is the **orthogonal** key that routes the matmul through the GEMM IP;
it stacks with `Strategy` (which keeps its normal Latency/Resource meaning). The
configs are the exact artifact hls4ml itself consumes — ATLAS adds nothing to the
input surface, and `run_atlas_flow` reads the KerasJson directly (no live-model
reconstruction), so even custom layers (attention) need no Keras registration.

## Quantization (INT8)

Weights and activations are 8-bit everywhere; accumulators/intermediates are
intentionally wider (an 8-bit accumulator would overflow the dot products).

| Tensor | Precision |
|---|---|
| Weights | `quantized_bits(8, 0, alpha=1)` — signed 8-bit, uniform per-tensor grid |
| Input / activations | 8-bit (`quantized_bits(8,0,alpha=1)`; attention projection outputs `ap_fixed<8,4>`) |
| Bias | **off** (`use_bias=False`) for the fc/conv micro-benchmarks |
| Accumulator / result | `ap_fixed<16,6>` — set in the hls4ml config, not the model |

Weights are seeded across the full signed 8-bit grid (deterministic per design) so
the bit-exact pass cannot shrink the weight type and understate multiplier area.

**Attention** additionally: two inputs (query, value); the QK^T / softmax / A·V
matmuls also use `ap_fixed<16,6>` result+accum; the softmax LUT is `TableSize: 64`
(the hls4ml default 1024 blows up Catapult's dpfsm synthesis).

## Designs

| Design | Layer | Shape → GEMM (M×K×N) |
|---|---|---|
| `fc_small` | Dense | in [8,8], units 16 → 8×8×16 |
| `fc_large` | Dense | in [24,16], units 16 → 24×16×16 |
| `conv1d_small` | Conv1D (k2, valid) | in [33,4], f16 → 32×8×16 |
| `conv1d_large` | Conv1D (k2, valid) | in [25,8], f24 → 24×16×24 |
| `conv2d_small` | Conv2D (2×2, valid) | in [4,6,4], f7 → 15×16×7 |
| `conv2d_large` | Conv2D (2×2, valid) | in [4,6,6], f14 → 15×24×14 |
| `attn_small` | QMultiHeadAttention | seq 8, d 8, 2 heads, key_dim 4 |
| `attn_large` | QMultiHeadAttention | seq 16, d 16, 2 heads, key_dim 8 |

The model/config/data artifacts are checked in and self-contained — the flow runs
off them directly, with no build step.

## IOType and the attention baseline

`io_stream` throughout for fc/conv (both mappings) and the attention **gemm**
mapping. The attention **baseline** is currently `io_parallel` (soft-logic
EinsumDense is io_parallel-only) and is **on hold** — it is not a clean
io_stream apples-to-apples pair yet, so only the attention gemm mapping is used
until io_stream is unlocked on the baseline path.

## Run through the ATLAS flow

Feed a config straight to the runner (standard hls4ml config in, nothing else):

```bash
# GEMM mapping (needs the Catapult gcc runtime on LD_LIBRARY_PATH — see CLAUDE.md;
# set ATLAS_VTR_ROOT in atlas.env for the VTR step)
PYTHONPATH=. .venv-qkeras/bin/python run_atlas_flow.py \
    --config configs/int8/fc_small/config-files/fc_small_gemm_config.yml

# soft-logic baseline mapping
PYTHONPATH=. .venv-qkeras/bin/python run_atlas_flow.py \
    --config configs/int8/fc_small/config-files/fc_small_baseline_config.yml
```

The default flow is: hls4ml convert → gemm-ip-gen (gemm mapping only) → Catapult
csim + synth + cosim → VTR place-and-route. It reports, in
`outputs/<OutputDir>/atlas_run.log`:

- **cosim latency** (measured from the RTL sim): single-inference, pipeline fill,
  and steady-state II (cycles/output-beat);
- **VTR QoR**: IO / CLB / TS (tensor slices) / MEM / Fmax.

Skip stages with `--no-synth`, `--skip-cosim`, `--skip-vtr`. Projects are written
under the repo's gitignored `outputs/<OutputDir>/`; the GEMM mapping generates the IP
package into `<project>/gemm_pkg`, the baseline skips gemm-ip-gen.

All designs pass Catapult csim and (where run) cosim with csim ≡ cosim (RTL matches
the C model bit-exactly); the GEMM mappings stream at II = 1 cycle/output-beat.
`build_designs.py` / `build_attn.py` (in `temp_space/`) are the one-time generators.

## Current results (io_stream, gemm-ip-gen flow)

Measured end-to-end (Catapult csim+synth+cosim, VTR PnR). All designs **cosim PASS**
(csim ≡ cosim, RTL matches C model bit-exactly). Latency is from the RTL cosim;
QoR from VTR on the tensor-slice fabric. `single-inf` = one inference (cycles),
`II` = steady-state cycles/output-beat.

| Design | Mapping | single-inf | II | IO | CLB | TS | MEM | Fmax (MHz) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| fc_small     | baseline |   8 | 1.0 | 390 | 253 |  0 |  0 |  94.6 |
| fc_small     | gemm     |  38 | 1.0 | 326 |  78 |  2 |  4 | 127.9 |
| fc_large     | baseline |  24 | 1.0 | 518 | 519 |  0 |  0 |  76.9 |
| fc_large     | gemm     |  62 | 1.0 | 390 | 188 | 12 |  4 | 150.3 |
| conv1d_small | baseline |  33 | 1.0 | 326 | 265 |  0 |  0 |  98.2 |
| conv1d_small | gemm     |  70 | 1.0 | 294 | 171 |  8 |  4 | 141.9 |
| conv1d_large | baseline |  25 | 1.0 | 518 | 735 |  0 |  0 |  98.4 |
| conv1d_large | gemm     |  70 | 1.0 | 454 | 328 | 18 |  4 | 178.7 |
| conv2d_small | baseline | 120 | 5.0 | 182 | 320 |  0 |  0 |  91.4 |
| conv2d_small | gemm     |  49 | 1.0 | 150 | 168 |  4 |  4 | 213.1 |
| conv2d_large | baseline | 120 | 5.0 | 326 | 824 |  0 |  0 |  87.3 |
| conv2d_large | gemm     |  64 | 1.0 | 278 | 324 | 12 |  5 | 159.4 |
| attn_small   | gemm     |  34 | 1.0 | 200 | 2336 |  8 |  8 |  82.4 |
| attn_large   | gemm     |  81 | 1.0 | 392 | 4867 | 48 | 16 |  55.3 |

Notes:
- **TS** = tensor slices (the GEMM IP hard blocks). Baseline (soft logic) uses 0.
- GEMM mappings all stream at **II = 1** cycle/output-beat; the conv2d *baseline*
  soft-logic runs at II = 5 (GEMM wins on latency, II, area and Fmax there).
- Attention has no io_stream baseline yet (soft-logic EinsumDense is io_parallel-only),
  so only the gemm mapping is listed.

### io_parallel variants (secondary)

io_parallel configs exist for every design. They fully unroll, so latency is much
higher and IO-pin count explodes: `attn_small` io_parallel fits and passes (gemm:
IO 1541, CLB 2677, Fmax 59.4; single-inf 676 cyc), but `attn_large` io_parallel
**fails VTR** — VPR needs io=10245 pins vs 3984 on the fabric (synthesis is clean).
fc/conv io_parallel runs are in progress.
